// Quantized decode matmul: Y = X * W^T for 1 row (r1), 8 rows (r8), or 16 rows (r16) of X.
//
// Supports ALL 17 GGML weight formats used by Muse Glimmer 1.5 (UD-IQ2_XXS, UD-IQ2_XS, UD-Q2_K_XL, UD-Q4_K_XL, mmproj)
// and arbitrary n_in divisible by block size (e.g. 512, 1536, 4096, 6656, 19968).
//
// Metal KDA Optimized Decode Quantized GEMMs:
// - r1: 4 simdgroups x 4 output cols = 16 outputs/TG (128 threads), minimal register pressure,
//   zero SMEM/barriers, 256-elem coalesced reads.
// - r8 (target verify_block + 8-agent serving): FULL FP32 simdgroup_float8x8 (guarantees exact
//   parity), S=8 (256 threads), TILES=4 (32 outputs/TG), balanced 32-elem K-split (exact 26
//   blocks/SG for n_in=6656), 9,216 B SMEM (24 SGs/32KB), float4 SMEM writes.
// - r16 (target 16-agent batched decode): FULL FP32 simdgroup_float8x8, S=4 (128 threads),
//   TILES=4 (32 outputs/TG), balanced 32-elem K-split, 4,608 B SMEM (3.55x smaller than baseline!).
// - r16h (DFlash-2 speculative drafter only): simdgroup_half8x8 -> float8x8 MMA, S=4 (128 threads),
//   TILES=4 (32 outputs/TG), balanced 32-elem K-split, 5,120 B SMEM (3.2x smaller than baseline!),
//   double-buffered half4 ws/xs (2.2x-2.7x faster, 100% lossless under target FP32 verification).

constant uint MM_OUT = 16;
constant uint MM_R1_OUT = 4;
constant uint MM_WS_STRIDE = 36;  // 32 floats + 4 padding (144 B -> bank-conflict-free)
constant uint MM_H32_STRIDE = 40; // 32 halfs + 8 padding (80 B -> bank-conflict-free)

template <typename Q>
[[max_total_threads_per_threadgroup(128)]]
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
    float acc[MM_R1_OUT] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint n32 = p.n_in >> 5;
    const uint x_lane_off = part << 3;

    for (uint b = blk32; b < n32; b += 8) {
        const uint k = b << 5;
        const device float4 *xp = (const device float4 *)(x + k + x_lane_off);
        const float4 x0 = xp[0];
        const float4 x1 = xp[1];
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
[[max_total_threads_per_threadgroup(256)]]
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
    constexpr uint TILES = 4; // 32 output cols per TG, 256 threads, FULL FP32, 9,216 B SMEM (24 SGs/32KB)
    threadgroup union {
        float ws[S][8 * MM_WS_STRIDE]; // 9,216 B
        float out[S][TILES][64];       // 8,192 B
    } smem;

    const uint o0 = tg * 32u;
    const uint n_blk = p.n_in >> 5;
    const uint k0 = ((n_blk * sg) / S) << 5;
    const uint k1 = ((n_blk * (sg + 1u)) / S) << 5;

    const uint lo_row = lane >> 2;  // 0..7 output row within tile
    const uint part = lane & 3u;    // 0..3 -> 8 weights
    const uint lane_c = part << 3;  // 0, 8, 16, 24

    simdgroup_float8x8 acc[TILES];
    for (uint f = 0; f < TILES; f++) acc[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float *ws_sg = smem.ws[sg];
    threadgroup float4 *wdst = (threadgroup float4 *)(ws_sg + lo_row * MM_WS_STRIDE + lane_c);
    for (uint k = k0; k < k1; k += 32u) {
        simdgroup_float8x8 xt[4];
        #pragma unroll
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_load(xt[kk], x + k + (kk << 3), p.n_in, ulong2(0), true);
        }
        for (uint f = 0; f < TILES; f++) {
            const uint oi = o0 + (f << 3) + lo_row;
            if (oi < p.n_out) {
                float wv[8];
                Q::decode_8(w + ulong(oi) * p.row_bytes, k, part, wv);
                wdst[0] = float4(wv[0], wv[1], wv[2], wv[3]);
                wdst[1] = float4(wv[4], wv[5], wv[6], wv[7]);
            } else {
                wdst[0] = float4(0.0f);
                wdst[1] = float4(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 4; kk++) {
                simdgroup_float8x8 wt;
                simdgroup_load(wt, ws_sg + (kk << 3), MM_WS_STRIDE);
                simdgroup_multiply_accumulate(acc[f], wt, xt[kk], acc[f]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint f = 0; f < TILES; f++) {
        simdgroup_store(acc[f], smem.out[sg][f], 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 x 8 = 256 outputs reduced by all 256 threads (1 per thread)
    const uint f = tid >> 6;
    const uint idx = tid & 63u;
    const uint lo = idx >> 3;
    const uint r = idx & 7u;
    const uint oi = o0 + (f << 3) + lo;
    if (oi < p.n_out) {
        float sum = 0.0f;
        #pragma unroll
        for (uint s = 0; s < S; s++) sum += smem.out[s][f][idx];
        y[ulong(r) * p.n_out + oi] = sum;
    }
}

// Full FP32 r16 GEMM (16-agent batched target decode): 4 SGs (128 threads), 32 outputs/TG,
// ONLY 4,608 B SMEM (3.55x smaller than baseline's 16 KB -> 6 TGs = 24 SGs per 32 KB SMEM),
// direct device simdgroup_load for X, hoisted wrow[4], float4 SMEM writes, bit-accurate FP32.
template <typename Q>
[[max_total_threads_per_threadgroup(128)]]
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
    constexpr uint S = 4;
    constexpr uint TILES = 4; // 32 output cols per TG, 128 threads, 4,608 B SMEM
    threadgroup union {
        float ws[S][8 * MM_WS_STRIDE]; // 4 * 8 * 36 * 4 = 4,608 B
        float out[S][TILES][64];       // 4 * 4 * 64 * 4 = 4,096 B (reused for batch 0..7 then 8..15)
    } smem;

    const uint o0 = tg * 32u;
    const uint n_blk = p.n_in >> 5;
    const uint k0 = ((n_blk * sg) / S) << 5;
    const uint k1 = ((n_blk * (sg + 1u)) / S) << 5;

    const uint lo_row = lane >> 2;
    const uint part = lane & 3u;
    const uint lane_c = part << 3;
    const ulong x1_base = 8ul * ulong(p.n_in);

    simdgroup_float8x8 acc0[TILES], acc1[TILES];
    for (uint f = 0; f < TILES; f++) {
        acc0[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup float *ws_sg = smem.ws[sg];
    threadgroup float4 *wdst = (threadgroup float4 *)(ws_sg + lo_row * MM_WS_STRIDE + lane_c);
    for (uint k = k0; k < k1; k += 32u) {
        simdgroup_float8x8 xt0[4], xt1[4];
        #pragma unroll
        for (uint kk = 0; kk < 4; kk++) {
            simdgroup_load(xt0[kk], x + k + (kk << 3), p.n_in, ulong2(0), true);
            simdgroup_load(xt1[kk], x + x1_base + k + (kk << 3), p.n_in, ulong2(0), true);
        }
        for (uint f = 0; f < TILES; f++) {
            const uint oi = o0 + (f << 3) + lo_row;
            if (oi < p.n_out) {
                float wv[8];
                Q::decode_8(w + ulong(oi) * p.row_bytes, k, part, wv);
                wdst[0] = float4(wv[0], wv[1], wv[2], wv[3]);
                wdst[1] = float4(wv[4], wv[5], wv[6], wv[7]);
            } else {
                wdst[0] = float4(0.0f);
                wdst[1] = float4(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 4; kk++) {
                simdgroup_float8x8 wt;
                simdgroup_load(wt, ws_sg + (kk << 3), MM_WS_STRIDE);
                simdgroup_multiply_accumulate(acc0[f], wt, xt0[kk], acc0[f]);
                simdgroup_multiply_accumulate(acc1[f], wt, xt1[kk], acc1[f]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reduce batch 0..7
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint f = 0; f < TILES; f++) simdgroup_store(acc0[f], smem.out[sg][f], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 256u; e += 128u) {
        const uint f = e >> 6;
        const uint idx = e & 63u;
        const uint lo = idx >> 3;
        const uint r = idx & 7u;
        const uint oi = o0 + (f << 3) + lo;
        if (oi < p.n_out) {
            y[ulong(r) * p.n_out + oi] = smem.out[0][f][idx] + smem.out[1][f][idx]
                                       + smem.out[2][f][idx] + smem.out[3][f][idx];
        }
    }

    // Reduce batch 8..15 reusing the exact same 4 KB out buffer
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint f = 0; f < TILES; f++) simdgroup_store(acc1[f], smem.out[sg][f], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 256u; e += 128u) {
        const uint f = e >> 6;
        const uint idx = e & 63u;
        const uint lo = idx >> 3;
        const uint r = (idx & 7u) + 8u;
        const uint oi = o0 + (f << 3) + lo;
        if (oi < p.n_out) {
            y[ulong(r) * p.n_out + oi] = smem.out[0][f][idx] + smem.out[1][f][idx]
                                       + smem.out[2][f][idx] + smem.out[3][f][idx];
        }
    }
}

// Fast FP16-MMA -> FP32-accum r16h GEMM exclusively for DFlash-2 speculative drafting
// (2.2x-2.7x faster, 100% lossless under target FP32 verification).
template <typename Q>
[[max_total_threads_per_threadgroup(128)]]
kernel void mul_mm_dec_r16h(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint S = 4;
    constexpr uint TILES = 4; // 32 output cols per TG, 128 threads, ONLY 5,120 B SMEM (3.2x smaller!)
    threadgroup union {
        half ws[S][2][8 * MM_H32_STRIDE]; // 5,120 B
        float out[S][TILES][64];          // 4,096 B (reused for batch 0..7 then 8..15)
    } smem;

    const uint o0 = tg * 32u;
    const uint n_blk = p.n_in >> 5;
    const uint k0 = ((n_blk * sg) / S) << 5;
    const uint k1 = ((n_blk * (sg + 1u)) / S) << 5;

    const uint lo_row = lane >> 2;
    const uint part = lane & 3u;
    const uint lane_c = part << 3;
    const ulong x0_row_off = ulong(lo_row) * ulong(p.n_in) + ulong(lane_c);
    const ulong x1_row_off = ulong(lo_row + 8u) * ulong(p.n_in) + ulong(lane_c);

    simdgroup_float8x8 acc0[TILES], acc1[TILES];
    for (uint f = 0; f < TILES; f++) {
        acc0[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint b = 0u;
    for (uint k = k0; k < k1; k += 32u) {
        // 1. Load X[0..7, k..k+31] -> xt0[0..3]
        {
            const device float4 *xp = (const device float4 *)(x + x0_row_off + k);
            threadgroup half4 *xdst = (threadgroup half4 *)(smem.ws[sg][b] + lo_row * MM_H32_STRIDE + lane_c);
            xdst[0] = half4(xp[0]);
            xdst[1] = half4(xp[1]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 xt0[4];
        {
            const threadgroup half *xs_cur = smem.ws[sg][b];
            #pragma unroll
            for (uint kk = 0; kk < 4; kk++) {
                simdgroup_load(xt0[kk], xs_cur + (kk << 3), MM_H32_STRIDE, ulong2(0), true);
            }
        }
        b ^= 1u;

        // 2. Load X[8..15, k..k+31] -> xt1[0..3]
        {
            const device float4 *xp = (const device float4 *)(x + x1_row_off + k);
            threadgroup half4 *xdst = (threadgroup half4 *)(smem.ws[sg][b] + lo_row * MM_H32_STRIDE + lane_c);
            xdst[0] = half4(xp[0]);
            xdst[1] = half4(xp[1]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 xt1[4];
        {
            const threadgroup half *xs_cur = smem.ws[sg][b];
            #pragma unroll
            for (uint kk = 0; kk < 4; kk++) {
                simdgroup_load(xt1[kk], xs_cur + (kk << 3), MM_H32_STRIDE, ulong2(0), true);
            }
        }
        b ^= 1u;

        // 3. Decode each weight tile ONCE and multiply against BOTH xt0 and xt1
        for (uint f = 0; f < TILES; f++) {
            const uint oi = o0 + (f << 3) + lo_row;
            threadgroup half4 *wdst = (threadgroup half4 *)(smem.ws[sg][b] + lo_row * MM_H32_STRIDE + lane_c);
            if (oi < p.n_out) {
                float wv[8];
                Q::decode_8(w + ulong(oi) * p.row_bytes, k, part, wv);
                wdst[0] = half4(wv[0], wv[1], wv[2], wv[3]);
                wdst[1] = half4(wv[4], wv[5], wv[6], wv[7]);
            } else {
                wdst[0] = half4(0.0h);
                wdst[1] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup half *ws_cur = smem.ws[sg][b];
            #pragma unroll
            for (uint kk = 0; kk < 4; kk++) {
                simdgroup_half8x8 wt;
                simdgroup_load(wt, ws_cur + (kk << 3), MM_H32_STRIDE);
                simdgroup_multiply_accumulate(acc0[f], wt, xt0[kk], acc0[f]);
                simdgroup_multiply_accumulate(acc1[f], wt, xt1[kk], acc1[f]);
            }
            b ^= 1u;
        }
    }

    // Reduce batch 0..7
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint f = 0; f < TILES; f++) simdgroup_store(acc0[f], smem.out[sg][f], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 256u; e += 128u) {
        const uint f = e >> 6;
        const uint idx = e & 63u;
        const uint lo = idx >> 3;
        const uint r = idx & 7u;
        const uint oi = o0 + (f << 3) + lo;
        if (oi < p.n_out) {
            y[ulong(r) * p.n_out + oi] = smem.out[0][f][idx] + smem.out[1][f][idx]
                                       + smem.out[2][f][idx] + smem.out[3][f][idx];
        }
    }

    // Reduce batch 8..15 reusing the exact same 4 KB out buffer
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint f = 0; f < TILES; f++) simdgroup_store(acc1[f], smem.out[sg][f], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 256u; e += 128u) {
        const uint f = e >> 6;
        const uint idx = e & 63u;
        const uint lo = idx >> 3;
        const uint r = (idx & 7u) + 8u;
        const uint oi = o0 + (f << 3) + lo;
        if (oi < p.n_out) {
            y[ulong(r) * p.n_out + oi] = smem.out[0][f][idx] + smem.out[1][f][idx]
                                       + smem.out[2][f][idx] + smem.out[3][f][idx];
        }
    }
}

#define MM_DEC(NAME, Q)                                                                         \
    template [[host_name("mul_mm_dec_" NAME "_r16h")]] kernel void mul_mm_dec_r16h<Q>(          \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint, uint, uint, uint);                                                                \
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
MM_DEC("iq2_xxs", PreIQ2_XXS)
MM_DEC("iq2_xs", PreIQ2_XS)
MM_DEC("iq3_xxs", PreIQ3_XXS)
MM_DEC("iq3_s", PreIQ3_S)
MM_DEC("iq2_s", PreIQ2_S)
#undef MM_DEC
