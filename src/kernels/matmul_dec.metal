// Quantized decode matmul: Y = X * W^T for 1 row (r1), 8 rows (r8), or 16 rows (r16) of X.
//
// Supports ALL 15 GGML weight formats used by Muse Glimmer 1.5 (UD-Q2_K_XL, UD-Q4_K_XL, mmproj)
// and arbitrary n_in divisible by block size (e.g. 512, 1536, 4096, 6656, 19968).
//
// - r1: 4 simdgroups x 4 output cols = 16 outputs/TG (128 threads). Each simdgroup covers 256
//   inputs per pass (8 blocks of 32), reading X once and accumulating 4 output rows in registers.
// - r8: 8 simdgroups x 2 output tiles (16 outputs/TG, 256 threads). Each simdgroup handles a
//   block-aligned slice of n_in, decoding 8x32 weight tiles into per-simdgroup SMEM (9 KB total)
//   and multiplying with FP32 simdgroup_matrix (reads each weight block ONCE for all 8 agents).
// - r16: 8 simdgroups x 4 output tiles (32 outputs/TG, 256 threads). Same single weight read
//   amortized across all 16 agents (2 batches of 8 rows).

constant uint MM_OUT = 16;
constant uint MM_R1_OUT = 4;
constant uint MM_WS_STRIDE = 36; // 32 + 4 padding to avoid bank conflicts

template <typename Q>
[[max_total_threads_per_threadgroup(MM_OUT / MM_R1_OUT * 32)]]
kernel void mul_mm_dec_r1(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint first = tg * MM_OUT + sg * MM_R1_OUT;
    if (first >= p.n_out) return;
    const uint part = lane & 3u;
    const uint blk32 = lane >> 2; // 0..7 -> covers 256 inputs per pass
    float acc[MM_R1_OUT] = {};
    const uint n32 = p.n_in / 32;

    for (uint b = blk32; b < n32; b += 8) {
        const uint k = b * 32;
        const float4 x0 = float4(*(const device packed_float4 *)(x + k + 8 * part));
        const float4 x1 = float4(*(const device packed_float4 *)(x + k + 8 * part + 4));
        for (uint f = 0; f < MM_R1_OUT; f++) {
            const uint row_idx = first + f;
            if (row_idx < p.n_out) {
                float wv[8];
                Q::decode_8(w + ulong(row_idx) * p.row_bytes, k, part, wv);
                acc[f] += dot(float4(wv[0], wv[1], wv[2], wv[3]), x0)
                        + dot(float4(wv[4], wv[5], wv[6], wv[7]), x1);
            }
        }
    }
    for (uint f = 0; f < MM_R1_OUT; f++) {
        const float s = simd_sum(acc[f]);
        if (lane == 0 && first + f < p.n_out) y[first + f] = s;
    }
}

template <typename Q>
[[max_total_threads_per_threadgroup(8 * 32)]]
kernel void mul_mm_dec_r8(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint S = 8;
    constexpr uint TILES = 4; // 32 output cols per TG (256 outputs = 1 per thread)
    threadgroup union {
        float ws[S][8 * MM_WS_STRIDE]; // 9,216 bytes
        float out[S][TILES][64];       // 8,192 bytes
    } smem;

    const uint o0 = tg * 32;
    const uint n_blk = p.n_in / 32;
    const uint k0 = ((n_blk * sg) / S) * 32;
    const uint k1 = ((n_blk * (sg + 1)) / S) * 32;
    const uint lo_row = lane >> 2; // 0..7 output row within tile
    const uint part = lane & 3u;   // 0..3 -> 8 weights

    simdgroup_float8x8 acc[TILES];
    for (uint f = 0; f < TILES; f++) acc[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float *ws_sg = smem.ws[sg];
    for (uint k = k0; k < k1; k += 32) {
        simdgroup_float8x8 xt[4];
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_load(xt[kk], x + k + kk * 8, p.n_in, ulong2(0), true);
        }
        for (uint f = 0; f < TILES; f++) {
            const uint oi = o0 + f * 8 + lo_row;
            float wv[8];
            if (oi < p.n_out) {
                Q::decode_8(w + ulong(oi) * p.row_bytes, k, part, wv);
            } else {
                for (uint i = 0; i < 8; i++) wv[i] = 0.0f;
            }
            threadgroup float *dst = ws_sg + lo_row * MM_WS_STRIDE + 8 * part;
            for (uint i = 0; i < 8; i++) dst[i] = wv[i];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 4; kk++) {
                simdgroup_float8x8 wt;
                simdgroup_load(wt, ws_sg + kk * 8, MM_WS_STRIDE);
                simdgroup_multiply_accumulate(acc[f], wt, xt[kk], acc[f]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint f = 0; f < TILES; f++) {
        simdgroup_store(acc[f], smem.out[sg][f], 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 x 8 = 256 output elements reduced by all 256 threads (1 per thread).
    const uint f = tid / 64;
    const uint idx = tid & 63u;
    const uint lo = idx / 8; // output offset 0..7
    const uint r = idx & 7u; // batch row 0..7
    const uint oi = o0 + f * 8 + lo;
    if (oi < p.n_out) {
        float sum = 0.0f;
        for (uint s = 0; s < S; s++) sum += smem.out[s][f][idx];
        y[ulong(r) * p.n_out + oi] = sum;
    }
}

template <typename Q>
[[max_total_threads_per_threadgroup(8 * 32)]]
kernel void mul_mm_dec_r16(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint S = 8;
    constexpr uint TILES = 4; // 32 output cols per TG
    threadgroup union {
        float ws[S][8 * MM_WS_STRIDE]; // 9,216 bytes
        float out[S][2][TILES][64];    // 16,384 bytes
    } smem;

    const uint o0 = tg * 32;
    const uint n_blk = p.n_in / 32;
    const uint k0 = ((n_blk * sg) / S) * 32;
    const uint k1 = ((n_blk * (sg + 1)) / S) * 32;
    const uint lo_row = lane >> 2;
    const uint part = lane & 3u;

    simdgroup_float8x8 acc0[TILES], acc1[TILES];
    for (uint f = 0; f < TILES; f++) {
        acc0[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup float *ws_sg = smem.ws[sg];
    for (uint k = k0; k < k1; k += 32) {
        simdgroup_float8x8 xt0[4], xt1[4];
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_load(xt0[kk], x + k + kk * 8, p.n_in, ulong2(0), true);
            simdgroup_load(xt1[kk], x + ulong(8) * p.n_in + k + kk * 8, p.n_in, ulong2(0), true);
        }
        for (uint f = 0; f < TILES; f++) {
            const uint oi = o0 + f * 8 + lo_row;
            float wv[8];
            if (oi < p.n_out) {
                Q::decode_8(w + ulong(oi) * p.row_bytes, k, part, wv);
            } else {
                for (uint i = 0; i < 8; i++) wv[i] = 0.0f;
            }
            threadgroup float *dst = ws_sg + lo_row * MM_WS_STRIDE + 8 * part;
            for (uint i = 0; i < 8; i++) dst[i] = wv[i];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 4; kk++) {
                simdgroup_float8x8 wt;
                simdgroup_load(wt, ws_sg + kk * 8, MM_WS_STRIDE);
                simdgroup_multiply_accumulate(acc0[f], wt, xt0[kk], acc0[f]);
                simdgroup_multiply_accumulate(acc1[f], wt, xt1[kk], acc1[f]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint f = 0; f < TILES; f++) {
        simdgroup_store(acc0[f], smem.out[sg][0][f], 8);
        simdgroup_store(acc1[f], smem.out[sg][1][f], 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 x 16 = 512 outputs reduced across 256 threads (2 each).
    for (uint e = tid; e < 512; e += 256) {
        const uint b = e / 256;
        const uint rem = e & 255u;
        const uint f = rem / 64;
        const uint idx = rem & 63u;
        const uint lo = idx / 8;
        const uint r = b * 8 + (idx & 7u);
        const uint oi = o0 + f * 8 + lo;
        if (oi < p.n_out) {
            float sum = 0.0f;
            for (uint s = 0; s < S; s++) sum += smem.out[s][b][f][idx];
            y[ulong(r) * p.n_out + oi] = sum;
        }
    }
}

#define MM_DEC(NAME, Q)                                                                         \
    template [[host_name("mul_mm_dec_" NAME "_r16")]] kernel void mul_mm_dec_r16<Q>(            \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint, uint, uint, uint);                                                                \
    template [[host_name("mul_mm_dec_" NAME "_r8")]] kernel void mul_mm_dec_r8<Q>(              \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint, uint, uint, uint);                                                                \
    template [[host_name("mul_mm_dec_" NAME "_r1")]] kernel void mul_mm_dec_r1<Q>(              \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint, uint, uint);
MM_DEC("f32", PreF32)
MM_DEC("f16", PreF16)
MM_DEC("bf16", PreBF16)
MM_DEC("q4_0", PreQ4_0)
MM_DEC("q4_1", PreQ4_1)
MM_DEC("q8_0", PreQ8_0)
MM_DEC("iq4_nl", PreIQ4_NL)
MM_DEC("q2_K", PreQ2_K)
MM_DEC("q3_K", PreQ3_K)
MM_DEC("q4_K", PreQ4_K)
MM_DEC("q5_K", PreQ5_K)
MM_DEC("q6_K", PreQ6_K)
MM_DEC("iq3_xxs", PreIQ3_XXS)
MM_DEC("iq3_s", PreIQ3_S)
MM_DEC("iq2_s", PreIQ2_S)
#undef MM_DEC
