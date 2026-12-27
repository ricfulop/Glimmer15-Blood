// Private-tail attention (SWA FP16 ring & Global INT4 q4_gs32_zpf16) and
// FlashAttention causal prefill (SWA FP16 ring & Global INT4 q4_gs32_zpf16).
//
// All kernels tile RQ=4 query heads per threadgroup so 16:1 GQA (32 query / 2 KV)
// runs with <= 26 KB SMEM and high occupancy on Apple Silicon.

constant uint ATTN_TAIL_SG = 4;
constant uint ATTN_TAIL_LANES = 32;

// Streaming single-row attention over FP16 ring buffer for tokens t_start..t_end-1 (ring slot = t % ring_cap).
template <uint RQ, uint D, uint SG>
static inline void attn_stream_fp16_ring(const device float *q, const device half *k, const device half *v,
                                         uint t_start, uint t_end, uint ring_cap, float scale,
                                         threadgroup float *o, threadgroup float2 *mz,
                                         uint tid, uint sg, uint lane)
{
    constexpr uint W = D / ATTN_TAIL_LANES;
    float qr[RQ][W], acc[RQ][W], m[RQ], z[RQ];
    for (uint r = 0; r < RQ; r++) {
        m[r] = -FLT_MAX;
        z[r] = 0.0f;
        for (uint j = 0; j < W; j++) {
            qr[r][j] = q[r * D + lane + j * ATTN_TAIL_LANES] * scale;
            acc[r][j] = 0.0f;
        }
    }
    for (uint t = t_start + sg; t < t_end; t += SG) {
        const uint slot = t % ring_cap;
        float kk[W], vv[W];
        for (uint j = 0; j < W; j++) {
            kk[j] = float(k[ulong(slot) * D + lane + j * ATTN_TAIL_LANES]);
            vv[j] = float(v[ulong(slot) * D + lane + j * ATTN_TAIL_LANES]);
        }
        for (uint r = 0; r < RQ; r++) {
            float s = 0.0f;
            for (uint j = 0; j < W; j++) s += qr[r][j] * kk[j];
            s = simd_sum(s);
            if (s > m[r]) {
                const float f = z[r] > 0.0f ? precise::exp(m[r] - s) : 0.0f;
                z[r] *= f;
                for (uint j = 0; j < W; j++) acc[r][j] *= f;
                m[r] = s;
            }
            const float w = precise::exp(s - m[r]);
            z[r] += w;
            for (uint j = 0; j < W; j++) acc[r][j] += w * vv[j];
        }
    }
    for (uint r = 0; r < RQ; r++) {
        for (uint j = 0; j < W; j++) o[(sg * RQ + r) * D + lane + j * ATTN_TAIL_LANES] = acc[r][j];
        if (lane == 0) mz[sg * RQ + r] = float2(m[r], z[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint STEP = SG * ATTN_TAIL_LANES;
    float2 res[(RQ * D + STEP - 1) / STEP];
    for (uint i = tid, n = 0; i < RQ * D; i += STEP, n++) {
        const uint r = i / D;
        float top = -FLT_MAX;
        for (uint s = 0; s < SG; s++) {
            const float2 x = mz[s * RQ + r];
            if (x.y > 0.0f) top = max(top, x.x);
        }
        float x = 0.0f, zz = 0.0f;
        for (uint s = 0; s < SG; s++) {
            const float2 y = mz[s * RQ + r];
            if (y.y > 0.0f) {
                const float f = precise::exp(y.x - top);
                x += f * o[s * RQ * D + i];
                zz += f * y.y;
            }
        }
        o[i] = x;
        res[n] = float2(top, zz);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid, n = 0; i < RQ * D; i += STEP, n++)
        if (i % D == 0) mz[i / D] = res[n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Streaming single-row attention over asymmetric INT4 (q4_gs32_zpf16) KV cache for tokens 0..len-1.
template <uint RQ, uint D, uint SG>
static inline void attn_stream_q4(const device float *q, const device uchar *k, const device uchar *v,
                                  uint len, float scale, threadgroup float *o, threadgroup float2 *mz,
                                  uint tid, uint sg, uint lane)
{
    constexpr uint W = D / ATTN_TAIL_LANES;
    constexpr uint TOK_BYTES = (D / 32) * KV_Q4_BLK_BYTES;
    float qr[RQ][W], acc[RQ][W], m[RQ], z[RQ];
    for (uint r = 0; r < RQ; r++) {
        m[r] = -FLT_MAX;
        z[r] = 0.0f;
        for (uint j = 0; j < W; j++) {
            qr[r][j] = q[r * D + lane + j * ATTN_TAIL_LANES] * scale;
            acc[r][j] = 0.0f;
        }
    }
    for (uint t = sg; t < len; t += SG) {
        const device uchar *kt = k + ulong(t) * TOK_BYTES;
        const device uchar *vt = v + ulong(t) * TOK_BYTES;
        float kk[W], vv[W];
        for (uint j = 0; j < W; j++) {
            const device uchar *kb = kt + j * KV_Q4_BLK_BYTES;
            const float kd = float(*(const device half *)(kb + 0));
            const float km = float(*(const device half *)(kb + 2));
            const uchar kqb = kb[4 + (lane & 15u)];
            const uint kq = (lane < 16u) ? (kqb & 0xFu) : (kqb >> 4);
            kk[j] = kd * float(kq) + km;

            const device uchar *vb = vt + j * KV_Q4_BLK_BYTES;
            const float vd = float(*(const device half *)(vb + 0));
            const float vm = float(*(const device half *)(vb + 2));
            const uchar vqb = vb[4 + (lane & 15u)];
            const uint vq = (lane < 16u) ? (vqb & 0xFu) : (vqb >> 4);
            vv[j] = vd * float(vq) + vm;
        }
        for (uint r = 0; r < RQ; r++) {
            float s = 0.0f;
            for (uint j = 0; j < W; j++) s += qr[r][j] * kk[j];
            s = simd_sum(s);
            if (s > m[r]) {
                const float f = z[r] > 0.0f ? precise::exp(m[r] - s) : 0.0f;
                z[r] *= f;
                for (uint j = 0; j < W; j++) acc[r][j] *= f;
                m[r] = s;
            }
            const float w = precise::exp(s - m[r]);
            z[r] += w;
            for (uint j = 0; j < W; j++) acc[r][j] += w * vv[j];
        }
    }
    for (uint r = 0; r < RQ; r++) {
        for (uint j = 0; j < W; j++) o[(sg * RQ + r) * D + lane + j * ATTN_TAIL_LANES] = acc[r][j];
        if (lane == 0) mz[sg * RQ + r] = float2(m[r], z[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint STEP = SG * ATTN_TAIL_LANES;
    float2 res[(RQ * D + STEP - 1) / STEP];
    for (uint i = tid, n = 0; i < RQ * D; i += STEP, n++) {
        const uint r = i / D;
        float top = -FLT_MAX;
        for (uint s = 0; s < SG; s++) {
            const float2 x = mz[s * RQ + r];
            if (x.y > 0.0f) top = max(top, x.x);
        }
        float x = 0.0f, zz = 0.0f;
        for (uint s = 0; s < SG; s++) {
            const float2 y = mz[s * RQ + r];
            if (y.y > 0.0f) {
                const float f = precise::exp(y.x - top);
                x += f * o[s * RQ * D + i];
                zz += f * y.y;
            }
        }
        o[i] = x;
        res[n] = float2(top, zz);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid, n = 0; i < RQ * D; i += STEP, n++)
        if (i % D == 0) mz[i / D] = res[n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Private-tail SWA FP16 ring attention. Grid: (kv_heads * (R / RQ), B, 1).
template <uint B, uint RQ, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_tail_swa_fp16(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    const device uint *tail_len [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint R = FC_HEADS / FC_KV_HEADS;
    const uint chunks_per_kv = R / RQ;
    const uint g = tg.x / chunks_per_kv;
    const uint h_sub = (tg.x % chunks_per_kv) * RQ;
    const uint a = tg.y;
    const uint raw_tl = tail_len[a];
    const uint agent = (raw_tl & 0x80000000u) ? ((raw_tl >> 24) & 0x7Fu) : a;
    const uint len = raw_tl & 0x00FFFFFFu;
    const uint row = a * FC_HEADS + g * R + h_sub;
    const ulong out_row = ulong(p.n_prefix_parts) * B * FC_HEADS + row;
    if (len == 0) {
        for (uint i = tid; i < RQ * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = 0.0f;
        if (tid < RQ) part_ms[out_row + tid] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }
    const uint t_start = (p.swa_win > 0 && len > p.swa_win) ? (len - p.swa_win) : 0u;
    threadgroup float o[ATTN_TAIL_SG * RQ * D];
    threadgroup float2 mz[ATTN_TAIL_SG * RQ];
    const ulong base = ulong(agent) * p.agent_stride + ulong(g) * p.tail_cap * D;
    attn_stream_fp16_ring<RQ, D, ATTN_TAIL_SG>(q + ulong(row) * D, k + base, v + base, t_start, len, p.tail_cap, p.scale, o, mz, tid, sg, lane);
    for (uint i = tid; i < RQ * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = o[i];
    if (tid < RQ) {
        const float2 x = mz[tid];
        part_ms[out_row + tid] = x.y > 0.0f ? x : float2(as_type<float>(0xFF800000u), 0.0f);
    }
}

// Private-tail Global INT4 (q4_gs32_zpf16) attention. Grid: (kv_heads * (R / RQ), B, 1).
// Note: `p.agent_stride` is in BYTES for Q4 tail buffers!
template <uint B, uint RQ, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_tail_q4(
    const device float *q [[buffer(0)]],
    const device uchar *k [[buffer(1)]],
    const device uchar *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    const device uint *tail_len [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint TOK_BYTES = (D / 32) * KV_Q4_BLK_BYTES;
    const uint R = FC_HEADS / FC_KV_HEADS;
    const uint chunks_per_kv = R / RQ;
    const uint g = tg.x / chunks_per_kv;
    const uint h_sub = (tg.x % chunks_per_kv) * RQ;
    const uint a = tg.y;
    const uint raw_tl = tail_len[a];
    const uint agent = (raw_tl & 0x80000000u) ? ((raw_tl >> 24) & 0x7Fu) : a;
    const uint len = raw_tl & 0x00FFFFFFu;
    const uint row = a * FC_HEADS + g * R + h_sub;
    const ulong out_row = ulong(p.n_prefix_parts) * B * FC_HEADS + row;
    if (len == 0) {
        for (uint i = tid; i < RQ * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = 0.0f;
        if (tid < RQ) part_ms[out_row + tid] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }
    threadgroup float o[ATTN_TAIL_SG * RQ * D];
    threadgroup float2 mz[ATTN_TAIL_SG * RQ];
    const ulong base = ulong(agent) * p.agent_stride + ulong(g) * p.tail_cap * TOK_BYTES;
    attn_stream_q4<RQ, D, ATTN_TAIL_SG>(q + ulong(row) * D, k + base, v + base, len, p.scale, o, mz, tid, sg, lane);
    for (uint i = tid; i < RQ * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = o[i];
    if (tid < RQ) {
        const float2 x = mz[tid];
        part_ms[out_row + tid] = x.y > 0.0f ? x : float2(as_type<float>(0xFF800000u), 0.0f);
    }
}

// SWA FP16 ring causal prefill. Grid: (kv_heads * (R / RQ), ceil(n / 8), 1), threads: D.
template <uint RQ, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefill_swa_fp16(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint QB = 8;
    constexpr uint M = QB * RQ;
    constexpr uint MT = RQ;
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;
    constexpr uint SG = D / ATTN_SIMD;
    constexpr uint BLOCK = SG * ATTN_SIMD;

    const uint R = FC_HEADS / FC_KV_HEADS;
    const uint chunks_per_kv = R / RQ;
    const uint g = tg.x / chunks_per_kv;
    const uint h_sub = (tg.x % chunks_per_kv) * RQ;
    const uint q0 = tg.y * QB;
    if (q0 >= n) return;
    const ulong kv_base = ulong(g) * p.prefix_cap * D;
    k += kv_base;
    v += kv_base;

    threadgroup float s[M * BLOCK];
    threadgroup float rescale[M * ATTN_TILE];
    threadgroup float sg_top[SG][M], sg_m[SG][M], sg_z[SG][M];
    threadgroup half kv_tile[SG][ATTN_TILE * D];

    // Partial block (1..7 rows): exact streaming path per query row.
    if (q0 + QB > n) {
        threadgroup float2 mz[SG * RQ];
        for (uint qi = 0; q0 + qi < n; qi++) {
            const uint qp = p.pos0 + q0 + qi;
            const uint ts = (p.swa_win > 0 && qp + 1 > p.swa_win) ? (qp + 1 - p.swa_win) : 0u;
            const ulong row = ulong(q0 + qi) * FC_HEADS + g * R + h_sub;
            attn_stream_fp16_ring<RQ, D, SG>(q + row * D, k, v, ts, qp + 1, p.prefix_cap, p.scale, s, mz, tid, sg, lane);
            for (uint c = tid; c < RQ * D; c += D) {
                const float z = mz[c / D].y;
                out[row * D + c] = z > 0.0f ? s[c] / z : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint row_step = FC_HEADS * D;
    const device float *qb_ptr = q + (ulong(q0) * FC_HEADS + g * R + h_sub) * D;
    device float *out_ptr = out + (ulong(q0) * FC_HEADS + g * R + h_sub) * D;
    #define SPRE_ROW(r) (((r) % QB) * FC_HEADS + (r) / QB)

    for (uint i = tid; i < M * ATTN_TILE; i += D) rescale[i] = 0.0f;
    if (lane < M) {
        sg_m[sg][lane] = -FLT_MAX;
        sg_z[sg][lane] = 0.0f;
    }
    simdgroup_float8x8 o[MT][WT];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < WT; j++) o[i][j] = simdgroup_float8x8(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tok_base = p.pos0 + q0;
    const uint kv_start = (p.swa_win > 0 && tok_base + 1 > p.swa_win) ? (tok_base + 1 - p.swa_win) : 0u;
    const uint kv_end = tok_base + QB;
    const uint kv_len = kv_end - kv_start;
    const uint last = (kv_len - 1) / BLOCK * BLOCK;
    const uint odd = kv_len % ATTN_TILE;
    const uint odd_at = kv_len - odd - last;

    for (uint t0 = 0; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, kv_len - t0);
        const uint tiles = used / ATTN_TILE;

        const uint first = sg * WT;
        threadgroup float *own = s + sg * ATTN_SIMD;
        for (uint t = 0; t < WT; t++) {
            const uint tile_idx = first + t;
            if (tile_idx < tiles) {
                for (uint tk = 0; tk < ATTN_TILE; tk++) {
                    const uint slot = (kv_start + t0 + tile_idx * ATTN_TILE + tk) % p.prefix_cap;
                    for (uint d = lane; d < D; d += ATTN_SIMD) {
                        kv_tile[sg][tk * D + d] = k[ulong(slot) * D + d];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                attn_score_tg1<MT, D>(kv_tile[sg], qb_ptr, D, row_step, own + t * ATTN_TILE, BLOCK);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (t0 == last && odd > 0) {
            for (uint r = sg; r < M; r += SG) {
                for (uint t = 0; t < odd; t++) {
                    const uint slot = (kv_start + last + odd_at + t) % p.prefix_cap;
                    float x = 0.0f;
                    for (uint d = lane; d < D; d += ATTN_SIMD)
                        x += qb_ptr[SPRE_ROW(r) * D + d] * float(k[ulong(slot) * D + d]);
                    x = simd_sum(x);
                    if (lane == 0) s[r * BLOCK + odd_at + t] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint tok = kv_start + t0 + sg * ATTN_SIMD + lane;
        const bool in_blk = sg * ATTN_SIMD + lane < used;
        for (uint r = 0; r < M; r++) {
            const uint qp = tok_base + (r % QB);
            const bool valid = in_blk && (tok <= qp) && (p.swa_win == 0 || tok + p.swa_win > qp);
            const float top = simd_max(valid ? own[r * BLOCK + lane] * p.scale : -FLT_MAX);
            if (lane == 0) sg_top[sg][r] = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < M) {
            const float old = sg_m[sg][lane];
            float m = old;
            for (uint i = 0; i < SG; i++) m = max(m, sg_top[i][lane]);
            const float f = (old > -FLT_MAX * 0.5f && m > -FLT_MAX * 0.5f) ? precise::exp(old - m) : 0.0f;
            sg_m[sg][lane] = m;
            sg_z[sg][lane] *= f;
            if (sg == 0) rescale[lane * ATTN_TILE + lane % ATTN_TILE] = f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < M; r++) {
            const uint qp = tok_base + (r % QB);
            const bool valid = in_blk && (tok <= qp) && (p.swa_win == 0 || tok + p.swa_win > qp);
            const float mr = sg_m[sg][r];
            const float w = (valid && mr > -FLT_MAX * 0.5f) ? precise::exp(own[r * BLOCK + lane] * p.scale - mr) : 0.0f;
            own[r * BLOCK + lane] = w;
            const float sum = simd_sum(w);
            if (lane == 0) sg_z[sg][r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 > 0) {
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 f;
                simdgroup_load(f, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
                for (uint j = 0; j < WT; j++) simdgroup_multiply(o[i][j], f, o[i][j]);
            }
        }
        for (uint t = 0; t < tiles; t++) {
            const uint c0 = sg * ATTN_SIMD;
            for (uint tk = 0; tk < ATTN_TILE; tk++) {
                const uint slot = (kv_start + t0 + t * ATTN_TILE + tk) % p.prefix_cap;
                kv_tile[sg][tk * ATTN_SIMD + lane] = v[ulong(slot) * D + c0 + lane];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 vt[WT];
            for (uint j = 0; j < WT; j++)
                simdgroup_load(vt[j], kv_tile[sg] + j * ATTN_TILE, ATTN_SIMD);
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 w;
                simdgroup_load(w, s + (i * BLOCK + t) * ATTN_TILE, BLOCK);
                for (uint j = 0; j < WT; j++) simdgroup_multiply_accumulate(o[i][j], w, vt[j], o[i][j]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t0 < last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (odd == 0) {
        if (sg == 0 && lane < M) {
            float z = 0.0f;
            for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
            rescale[lane * ATTN_TILE + lane % ATTN_TILE] = z > 0.0f ? (1.0f / z) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < MT; i++) {
            simdgroup_float8x8 invz;
            simdgroup_load(invz, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
            for (uint j = 0; j < WT; j++) {
                simdgroup_multiply(o[i][j], invz, o[i][j]);
                simdgroup_store(o[i][j], out_ptr + i * D + sg * ATTN_SIMD + j * ATTN_TILE, row_step);
            }
        }
    } else {
        for (uint i = 0; i < MT; i++)
            for (uint j = 0; j < WT; j++)
                simdgroup_store(o[i][j], out_ptr + i * D + sg * ATTN_SIMD + j * ATTN_TILE, row_step);
        simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (sg == 0 && lane < M) {
            float z = 0.0f;
            for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
            sg_z[0][lane] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = sg * ATTN_SIMD + lane;
        for (uint r = 0; r < M; r++) {
            const uint at = SPRE_ROW(r) * D + c;
            float x = out_ptr[at];
            for (uint t = 0; t < odd; t++) {
                const uint slot = (kv_start + last + odd_at + t) % p.prefix_cap;
                x += s[r * BLOCK + odd_at + t] * float(v[ulong(slot) * D + c]);
            }
            const float z = sg_z[0][r];
            out_ptr[at] = z > 0.0f ? (x / z) : 0.0f;
        }
    }
    #undef SPRE_ROW
}

// Global INT4 (q4_gs32_zpf16) causal prefill. Grid: (kv_heads * (R / RQ), ceil(n / 8), 1), threads: D.
template <uint RQ, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefill_q4(
    const device float *q [[buffer(0)]],
    const device uchar *k [[buffer(1)]],
    const device uchar *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint QB = 8;
    constexpr uint M = QB * RQ;
    constexpr uint MT = RQ;
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;
    constexpr uint SG = D / ATTN_SIMD;
    constexpr uint BLOCK = SG * ATTN_SIMD;
    constexpr uint TOK_BYTES = (D / 32) * KV_Q4_BLK_BYTES;

    const uint R = FC_HEADS / FC_KV_HEADS;
    const uint chunks_per_kv = R / RQ;
    const uint g = tg.x / chunks_per_kv;
    const uint h_sub = (tg.x % chunks_per_kv) * RQ;
    const uint q0 = tg.y * QB;
    if (q0 >= n) return;
    const ulong kv_base = ulong(g) * p.prefix_cap * TOK_BYTES;
    k += kv_base;
    v += kv_base;

    threadgroup float s[M * BLOCK];
    threadgroup float rescale[M * ATTN_TILE];
    threadgroup float sg_top[SG][M], sg_m[SG][M], sg_z[SG][M];
    threadgroup half kv_tile[SG][ATTN_TILE * D];

    if (q0 + QB > n) {
        threadgroup float2 mz[SG * RQ];
        for (uint qi = 0; q0 + qi < n; qi++) {
            const ulong row = ulong(q0 + qi) * FC_HEADS + g * R + h_sub;
            attn_stream_q4<RQ, D, SG>(q + row * D, k, v, p.pos0 + q0 + qi + 1, p.scale, s, mz, tid, sg, lane);
            for (uint c = tid; c < RQ * D; c += D) {
                const float z = mz[c / D].y;
                out[row * D + c] = z > 0.0f ? s[c] / z : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint row_step = FC_HEADS * D;
    const device float *qb_ptr = q + (ulong(q0) * FC_HEADS + g * R + h_sub) * D;
    device float *out_ptr = out + (ulong(q0) * FC_HEADS + g * R + h_sub) * D;
    #define GPRE_ROW(r) (((r) % QB) * FC_HEADS + (r) / QB)

    for (uint i = tid; i < M * ATTN_TILE; i += D) rescale[i] = 0.0f;
    if (lane < M) {
        sg_m[sg][lane] = -FLT_MAX;
        sg_z[sg][lane] = 0.0f;
    }
    simdgroup_float8x8 o[MT][WT];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < WT; j++) o[i][j] = simdgroup_float8x8(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_kv = p.pos0 + q0 + QB;
    const uint last = (total_kv - 1) / BLOCK * BLOCK;
    const uint odd = total_kv % ATTN_TILE;
    const uint odd_at = total_kv - odd - last;

    for (uint t0 = 0; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, total_kv - t0);
        const uint tiles = used / ATTN_TILE;

        const uint first = sg * WT;
        threadgroup float *own = s + sg * ATTN_SIMD;
        for (uint t = 0; t < WT; t++) {
            const uint tile_idx = first + t;
            if (tile_idx < tiles) {
                for (uint tk = 0; tk < ATTN_TILE; tk++) {
                    const device uchar *kt = k + ulong(t0 + tile_idx * ATTN_TILE + tk) * TOK_BYTES;
                    kv_q4_dequant_tok<D>(kt, kv_tile[sg] + tk * D, lane);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                attn_score_tg1<MT, D>(kv_tile[sg], qb_ptr, D, row_step, own + t * ATTN_TILE, BLOCK);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (t0 == last && odd > 0) {
            for (uint r = sg; r < M; r += SG) {
                for (uint t = 0; t < odd; t++) {
                    const device uchar *kt = k + ulong(last + odd_at + t) * TOK_BYTES;
                    float x = 0.0f;
                    for (uint d = lane; d < D; d += ATTN_SIMD)
                        x += qb_ptr[GPRE_ROW(r) * D + d] * kv_q4_elem(kt, d);
                    x = simd_sum(x);
                    if (lane == 0) s[r * BLOCK + odd_at + t] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint tok = t0 + sg * ATTN_SIMD + lane;
        const uint tok_base = p.pos0 + q0;
        for (uint r = 0; r < M; r++) {
            const bool valid = tok <= tok_base + (r % QB);
            const float top = simd_max(valid ? own[r * BLOCK + lane] * p.scale : -FLT_MAX);
            if (lane == 0) sg_top[sg][r] = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < M) {
            const float old = sg_m[sg][lane];
            float m = old;
            for (uint i = 0; i < SG; i++) m = max(m, sg_top[i][lane]);
            const float f = (old > -FLT_MAX * 0.5f && m > -FLT_MAX * 0.5f) ? precise::exp(old - m) : 0.0f;
            sg_m[sg][lane] = m;
            sg_z[sg][lane] *= f;
            if (sg == 0) rescale[lane * ATTN_TILE + lane % ATTN_TILE] = f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < M; r++) {
            const bool valid = tok <= tok_base + (r % QB);
            const float w = valid ? precise::exp(own[r * BLOCK + lane] * p.scale - sg_m[sg][r]) : 0.0f;
            own[r * BLOCK + lane] = w;
            const float sum = simd_sum(w);
            if (lane == 0) sg_z[sg][r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 > 0) {
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 f;
                simdgroup_load(f, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
                for (uint j = 0; j < WT; j++) simdgroup_multiply(o[i][j], f, o[i][j]);
            }
        }
        for (uint t = 0; t < tiles; t++) {
            for (uint tk = 0; tk < ATTN_TILE; tk++) {
                const device uchar *vb = v + ulong(t0 + t * ATTN_TILE + tk) * TOK_BYTES + sg * KV_Q4_BLK_BYTES;
                const float d = float(*(const device half *)(vb + 0));
                const float mn = float(*(const device half *)(vb + 2));
                const uchar qb = vb[4 + (lane & 15u)];
                const uint qv = (lane < 16u) ? (qb & 0xFu) : (qb >> 4);
                kv_tile[sg][tk * ATTN_SIMD + lane] = half(d * float(qv) + mn);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 vt[WT];
            for (uint j = 0; j < WT; j++)
                simdgroup_load(vt[j], kv_tile[sg] + j * ATTN_TILE, ATTN_SIMD);
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 w;
                simdgroup_load(w, s + (i * BLOCK + t) * ATTN_TILE, BLOCK);
                for (uint j = 0; j < WT; j++) simdgroup_multiply_accumulate(o[i][j], w, vt[j], o[i][j]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t0 < last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (odd == 0) {
        if (sg == 0 && lane < M) {
            float z = 0.0f;
            for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
            rescale[lane * ATTN_TILE + lane % ATTN_TILE] = z > 0.0f ? (1.0f / z) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < MT; i++) {
            simdgroup_float8x8 invz;
            simdgroup_load(invz, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
            for (uint j = 0; j < WT; j++) {
                simdgroup_multiply(o[i][j], invz, o[i][j]);
                simdgroup_store(o[i][j], out_ptr + i * D + sg * ATTN_SIMD + j * ATTN_TILE, row_step);
            }
        }
    } else {
        for (uint i = 0; i < MT; i++)
            for (uint j = 0; j < WT; j++)
                simdgroup_store(o[i][j], out_ptr + i * D + sg * ATTN_SIMD + j * ATTN_TILE, row_step);
        simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (sg == 0 && lane < M) {
            float z = 0.0f;
            for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
            sg_z[0][lane] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = sg * ATTN_SIMD + lane;
        for (uint r = 0; r < M; r++) {
            const uint at = GPRE_ROW(r) * D + c;
            float x = out_ptr[at];
            for (uint t = 0; t < odd; t++) {
                const device uchar *vt = v + ulong(last + odd_at + t) * TOK_BYTES;
                x += s[r * BLOCK + odd_at + t] * kv_q4_elem(vt, c);
            }
            const float z = sg_z[0][r];
            out_ptr[at] = z > 0.0f ? (x / z) : 0.0f;
        }
    }
    #undef GPRE_ROW
}

#define ATTN_TAIL_SWA(B, RQ, D) \
    template [[host_name("attn_tail_swa_b" #B "_rq" #RQ "_d" #D)]] \
    kernel void attn_tail_swa_fp16<B, RQ, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant AttnParams &, const device uint *, uint2, uint, uint, uint);
ATTN_TAIL_SWA(1, 4, 128)
ATTN_TAIL_SWA(8, 4, 128)
ATTN_TAIL_SWA(16, 4, 128)
#undef ATTN_TAIL_SWA

#define ATTN_TAIL_Q4(B, RQ, D) \
    template [[host_name("attn_tail_q4_b" #B "_rq" #RQ "_d" #D)]] \
    kernel void attn_tail_q4<B, RQ, D>(const device float *, const device uchar *, const device uchar *, \
        device float *, device float2 *, constant AttnParams &, const device uint *, uint2, uint, uint, uint);
ATTN_TAIL_Q4(1, 4, 128)
ATTN_TAIL_Q4(8, 4, 128)
ATTN_TAIL_Q4(16, 4, 128)
#undef ATTN_TAIL_Q4

#define ATTN_PREFILL_SWA(RQ, D) \
    template [[host_name("attn_prefill_swa_rq" #RQ "_d" #D)]] \
    kernel void attn_prefill_swa_fp16<RQ, D>(const device float *, const device half *, const device half *, \
        device float *, constant AttnParams &, constant uint &, uint2, uint, uint, uint);
ATTN_PREFILL_SWA(4, 128)
#undef ATTN_PREFILL_SWA

// Tree-masked verification attention over SWA FP16 ring buffer (DDTree/PRESTO, n <= 16 nodes).
// Node i sits at temporary ring slot (p.pos0 + i) % p.prefix_cap and attends to:
//   1) Prefix [t_start .. p.pos0) where t_start = max(0, p.pos0 + depth[i] + 1 - p.swa_win)
//   2) Tree nodes j in 0..n with ((anc_mask[i] >> j) & 1u) != 0u (at slot (p.pos0 + j) % p.prefix_cap).
// Grid: (kv_heads * (R / RQ), n, 1), threads: 128 (4 SGs).
template <uint RQ, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_verify_tree_swa_fp16(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    constant uint *tree_meta [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint SG = ATTN_TAIL_SG;
    constexpr uint W = D / ATTN_TAIL_LANES;
    const uint n = tree_meta[0];
    const uint qi = tg.y;
    if (qi >= n) return;
    const uint depth_i = tree_meta[1u + qi];
    const uint mask_i = tree_meta[17u + qi];

    const uint R = FC_HEADS / FC_KV_HEADS;
    const uint chunks_per_kv = R / RQ;
    const uint g = tg.x / chunks_per_kv;
    const uint h_sub = (tg.x % chunks_per_kv) * RQ;
    const ulong kv_base = ulong(g) * p.prefix_cap * D;
    k += kv_base;
    v += kv_base;

    const ulong row = ulong(qi) * FC_HEADS + g * R + h_sub;
    const device float *qp_ptr = q + row * D;
    const uint q_abs = p.pos0 + depth_i;
    const uint t_start = (p.swa_win > 0 && q_abs + 1u > p.swa_win) ? (q_abs + 1u - p.swa_win) : 0u;

    float qr[RQ][W], acc[RQ][W], m[RQ], z[RQ];
    for (uint r = 0; r < RQ; r++) {
        m[r] = -FLT_MAX;
        z[r] = 0.0f;
        for (uint j = 0; j < W; j++) {
            qr[r][j] = qp_ptr[r * D + lane + j * ATTN_TAIL_LANES] * p.scale;
            acc[r][j] = 0.0f;
        }
    }
    // 1. Shared prefix [t_start .. p.pos0) split across 4 SGs.
    for (uint t = t_start + sg; t < p.pos0; t += SG) {
        const uint slot = t % p.prefix_cap;
        float kk[W], vv[W];
        for (uint j = 0; j < W; j++) {
            kk[j] = float(k[ulong(slot) * D + lane + j * ATTN_TAIL_LANES]);
            vv[j] = float(v[ulong(slot) * D + lane + j * ATTN_TAIL_LANES]);
        }
        for (uint r = 0; r < RQ; r++) {
            float s = 0.0f;
            for (uint j = 0; j < W; j++) s += qr[r][j] * kk[j];
            s = simd_sum(s);
            if (s > m[r]) {
                const float f = z[r] > 0.0f ? precise::exp(m[r] - s) : 0.0f;
                z[r] *= f;
                for (uint j = 0; j < W; j++) acc[r][j] *= f;
                m[r] = s;
            }
            const float w = precise::exp(s - m[r]);
            z[r] += w;
            for (uint j = 0; j < W; j++) acc[r][j] += w * vv[j];
        }
    }
    // 2. Masked draft tree slots j in 0..n where anc_mask[qi] has bit j set.
    for (uint j = sg; j < n; j += SG) {
        if (((mask_i >> j) & 1u) == 0u) continue;
        const uint dj = tree_meta[1u + j];
        if (p.pos0 + dj < t_start) continue;
        const uint slot = (p.pos0 + j) % p.prefix_cap;
        float kk[W], vv[W];
        for (uint u = 0; u < W; u++) {
            kk[u] = float(k[ulong(slot) * D + lane + u * ATTN_TAIL_LANES]);
            vv[u] = float(v[ulong(slot) * D + lane + u * ATTN_TAIL_LANES]);
        }
        for (uint r = 0; r < RQ; r++) {
            float s = 0.0f;
            for (uint u = 0; u < W; u++) s += qr[r][u] * kk[u];
            s = simd_sum(s);
            if (s > m[r]) {
                const float f = z[r] > 0.0f ? precise::exp(m[r] - s) : 0.0f;
                z[r] *= f;
                for (uint u = 0; u < W; u++) acc[r][u] *= f;
                m[r] = s;
            }
            const float w = precise::exp(s - m[r]);
            z[r] += w;
            for (uint u = 0; u < W; u++) acc[r][u] += w * vv[u];
        }
    }

    threadgroup float o[SG * RQ * D];
    threadgroup float2 mz[SG * RQ];
    for (uint r = 0; r < RQ; r++) {
        for (uint j = 0; j < W; j++) o[(sg * RQ + r) * D + lane + j * ATTN_TAIL_LANES] = acc[r][j];
        if (lane == 0) mz[sg * RQ + r] = float2(m[r], z[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint STEP = SG * ATTN_TAIL_LANES;
    for (uint i = tid; i < RQ * D; i += STEP) {
        const uint r = i / D;
        float top = -FLT_MAX;
        for (uint s = 0; s < SG; s++) {
            const float2 x = mz[s * RQ + r];
            if (x.y > 0.0f) top = max(top, x.x);
        }
        float x = 0.0f, zz = 0.0f;
        for (uint s = 0; s < SG; s++) {
            const float2 y = mz[s * RQ + r];
            if (y.y > 0.0f) {
                const float f = precise::exp(y.x - top);
                x += f * o[s * RQ * D + i];
                zz += f * y.y;
            }
        }
        out[row * D + i] = zz > 0.0f ? (x / zz) : 0.0f;
    }
}

// Tree-masked verification attention over Global INT4 (q4_gs32_zpf16) KV cache (DDTree/PRESTO, n <= 16).
// Grid: (kv_heads * (R / RQ), n, 1), threads: 128 (4 SGs).
template <uint RQ, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_verify_tree_q4(
    const device float *q [[buffer(0)]],
    const device uchar *k [[buffer(1)]],
    const device uchar *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    constant uint *tree_meta [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint SG = ATTN_TAIL_SG;
    constexpr uint W = D / ATTN_TAIL_LANES;
    constexpr uint TOK_BYTES = (D / 32) * KV_Q4_BLK_BYTES;
    const uint n = tree_meta[0];
    const uint qi = tg.y;
    if (qi >= n) return;
    const uint mask_i = tree_meta[17u + qi];

    const uint R = FC_HEADS / FC_KV_HEADS;
    const uint chunks_per_kv = R / RQ;
    const uint g = tg.x / chunks_per_kv;
    const uint h_sub = (tg.x % chunks_per_kv) * RQ;
    const ulong kv_base = ulong(g) * p.prefix_cap * TOK_BYTES;
    k += kv_base;
    v += kv_base;

    const ulong row = ulong(qi) * FC_HEADS + g * R + h_sub;
    const device float *qp_ptr = q + row * D;

    float qr[RQ][W], acc[RQ][W], m[RQ], z[RQ];
    for (uint r = 0; r < RQ; r++) {
        m[r] = -FLT_MAX;
        z[r] = 0.0f;
        for (uint j = 0; j < W; j++) {
            qr[r][j] = qp_ptr[r * D + lane + j * ATTN_TAIL_LANES] * p.scale;
            acc[r][j] = 0.0f;
        }
    }
    // 1. Shared prefix [0 .. p.pos0) split across 4 SGs.
    for (uint t = sg; t < p.pos0; t += SG) {
        const device uchar *kt = k + ulong(t) * TOK_BYTES;
        const device uchar *vt = v + ulong(t) * TOK_BYTES;
        float kk[W], vv[W];
        for (uint j = 0; j < W; j++) {
            const device uchar *kb = kt + j * KV_Q4_BLK_BYTES;
            const float kd = float(*(const device half *)(kb + 0));
            const float km = float(*(const device half *)(kb + 2));
            const uchar kqb = kb[4 + (lane & 15u)];
            const uint kq = (lane < 16u) ? (kqb & 0xFu) : (kqb >> 4);
            kk[j] = kd * float(kq) + km;

            const device uchar *vb = vt + j * KV_Q4_BLK_BYTES;
            const float vd = float(*(const device half *)(vb + 0));
            const float vm = float(*(const device half *)(vb + 2));
            const uchar vqb = vb[4 + (lane & 15u)];
            const uint vq = (lane < 16u) ? (vqb & 0xFu) : (vqb >> 4);
            vv[j] = vd * float(vq) + vm;
        }
        for (uint r = 0; r < RQ; r++) {
            float s = 0.0f;
            for (uint j = 0; j < W; j++) s += qr[r][j] * kk[j];
            s = simd_sum(s);
            if (s > m[r]) {
                const float f = z[r] > 0.0f ? precise::exp(m[r] - s) : 0.0f;
                z[r] *= f;
                for (uint j = 0; j < W; j++) acc[r][j] *= f;
                m[r] = s;
            }
            const float w = precise::exp(s - m[r]);
            z[r] += w;
            for (uint j = 0; j < W; j++) acc[r][j] += w * vv[j];
        }
    }
    // 2. Masked draft tree slots j in 0..n where anc_mask[qi] has bit j set.
    for (uint j = sg; j < n; j += SG) {
        if (((mask_i >> j) & 1u) == 0u) continue;
        const device uchar *kt = k + ulong(p.pos0 + j) * TOK_BYTES;
        const device uchar *vt = v + ulong(p.pos0 + j) * TOK_BYTES;
        float kk[W], vv[W];
        for (uint u = 0; u < W; u++) {
            const device uchar *kb = kt + u * KV_Q4_BLK_BYTES;
            const float kd = float(*(const device half *)(kb + 0));
            const float km = float(*(const device half *)(kb + 2));
            const uchar kqb = kb[4 + (lane & 15u)];
            const uint kq = (lane < 16u) ? (kqb & 0xFu) : (kqb >> 4);
            kk[u] = kd * float(kq) + km;

            const device uchar *vb = vt + u * KV_Q4_BLK_BYTES;
            const float vd = float(*(const device half *)(vb + 0));
            const float vm = float(*(const device half *)(vb + 2));
            const uchar vqb = vb[4 + (lane & 15u)];
            const uint vq = (lane < 16u) ? (vqb & 0xFu) : (vqb >> 4);
            vv[u] = vd * float(vq) + vm;
        }
        for (uint r = 0; r < RQ; r++) {
            float s = 0.0f;
            for (uint u = 0; u < W; u++) s += qr[r][u] * kk[u];
            s = simd_sum(s);
            if (s > m[r]) {
                const float f = z[r] > 0.0f ? precise::exp(m[r] - s) : 0.0f;
                z[r] *= f;
                for (uint u = 0; u < W; u++) acc[r][u] *= f;
                m[r] = s;
            }
            const float w = precise::exp(s - m[r]);
            z[r] += w;
            for (uint u = 0; u < W; u++) acc[r][u] += w * vv[u];
        }
    }

    threadgroup float o[SG * RQ * D];
    threadgroup float2 mz[SG * RQ];
    for (uint r = 0; r < RQ; r++) {
        for (uint j = 0; j < W; j++) o[(sg * RQ + r) * D + lane + j * ATTN_TAIL_LANES] = acc[r][j];
        if (lane == 0) mz[sg * RQ + r] = float2(m[r], z[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint STEP = SG * ATTN_TAIL_LANES;
    for (uint i = tid; i < RQ * D; i += STEP) {
        const uint r = i / D;
        float top = -FLT_MAX;
        for (uint s = 0; s < SG; s++) {
            const float2 x = mz[s * RQ + r];
            if (x.y > 0.0f) top = max(top, x.x);
        }
        float x = 0.0f, zz = 0.0f;
        for (uint s = 0; s < SG; s++) {
            const float2 y = mz[s * RQ + r];
            if (y.y > 0.0f) {
                const float f = precise::exp(y.x - top);
                x += f * o[s * RQ * D + i];
                zz += f * y.y;
            }
        }
        out[row * D + i] = zz > 0.0f ? (x / zz) : 0.0f;
    }
}

#define ATTN_PREFILL_Q4(RQ, D) \
    template [[host_name("attn_prefill_q4_rq" #RQ "_d" #D)]] \
    kernel void attn_prefill_q4<RQ, D>(const device float *, const device uchar *, const device uchar *, \
        device float *, constant AttnParams &, constant uint &, uint2, uint, uint, uint);
ATTN_PREFILL_Q4(4, 128)
#undef ATTN_PREFILL_Q4

#define ATTN_VERIFY_TREE_SWA(RQ, D) \
    template [[host_name("attn_verify_tree_swa_rq" #RQ "_d" #D)]] \
    kernel void attn_verify_tree_swa_fp16<RQ, D>(const device float *, const device half *, const device half *, \
        device float *, constant AttnParams &, constant uint *, uint2, uint, uint, uint);
ATTN_VERIFY_TREE_SWA(4, 128)
#undef ATTN_VERIFY_TREE_SWA

#define ATTN_VERIFY_TREE_Q4(RQ, D) \
    template [[host_name("attn_verify_tree_q4_rq" #RQ "_d" #D)]] \
    kernel void attn_verify_tree_q4<RQ, D>(const device float *, const device uchar *, const device uchar *, \
        device float *, constant AttnParams &, constant uint *, uint2, uint, uint, uint);
ATTN_VERIFY_TREE_Q4(4, 128)
#undef ATTN_VERIFY_TREE_Q4
