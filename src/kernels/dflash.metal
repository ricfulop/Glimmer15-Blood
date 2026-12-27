// DFlash-2 speculative draft kernels: target hidden tap, grouped causal conv,
// NEOX half-split RoPE + SWA ring KV store, non-causal GQA cross-attention,
// exact GPU top-16, and BF16 bilinear candidate selector.

kernel void dflash_tap_copy(
    device const float *x [[buffer(0)]],
    device float *tap [[buffer(1)]],
    constant uint *p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint n_rows = p[0], dim = p[1], n_taps = p[2], tap_slot = p[3];
    if (gid >= n_rows * dim) return;
    uint r = gid / dim;
    uint d = gid % dim;
    tap[(r * n_taps + tap_slot) * dim + d] = x[r * dim + d];
}

// Register-buffered in-place compaction for DDTree winning path (committed <= 16 nodes).
// Compacts SWA FP16 ring slots (pos0 + win_nodes[k]) % cap -> (pos0 + k) % cap across all layers & KV heads.
// Grid: (n_swa_layers * kv_heads, 1, 1), threads: head_dim (128).
kernel void dflash_compact_kv_swa(
    device half *k_cache [[buffer(0)]],
    device half *v_cache [[buffer(1)]],
    constant uint *p [[buffer(2)]],
    uint lh [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]])
{
    uint pos0 = p[0], cap = p[1], D = p[2], committed = p[3];
    if (d >= D || committed == 0u || committed > 16u) return;
    ulong base = ulong(lh) * cap * D + d;
    half tk[16], tv[16];
    for (uint k = 0u; k < committed; ++k) {
        uint src_slot = (pos0 + p[4u + k]) % cap;
        tk[k] = k_cache[base + ulong(src_slot) * D];
        tv[k] = v_cache[base + ulong(src_slot) * D];
    }
    for (uint k = 0u; k < committed; ++k) {
        uint dst_slot = (pos0 + k) % cap;
        k_cache[base + ulong(dst_slot) * D] = tk[k];
        v_cache[base + ulong(dst_slot) * D] = tv[k];
    }
}

// Compacts Global INT4 (q4_gs32_zpf16) slots (pos0 + win_nodes[k]) -> (pos0 + k) across all global layers & KV heads.
// Grid: (n_glob_layers * kv_heads, 1, 1), threads: tok_words (= tok_bytes / 4, e.g. 20 for D=128).
kernel void dflash_compact_kv_q4(
    device uint *k_cache [[buffer(0)]],
    device uint *v_cache [[buffer(1)]],
    constant uint *p [[buffer(2)]],
    uint lh [[threadgroup_position_in_grid]],
    uint w [[thread_position_in_threadgroup]])
{
    uint pos0 = p[0], cap = p[1], tok_words = p[2], committed = p[3];
    if (w >= tok_words || committed == 0u || committed > 16u) return;
    ulong base = ulong(lh) * cap * tok_words + w;
    uint tk[16], tv[16];
    for (uint k = 0u; k < committed; ++k) {
        uint src_slot = pos0 + p[4u + k];
        tk[k] = k_cache[base + ulong(src_slot) * tok_words];
        tv[k] = v_cache[base + ulong(src_slot) * tok_words];
    }
    for (uint k = 0u; k < committed; ++k) {
        uint dst_slot = pos0 + k;
        k_cache[base + ulong(dst_slot) * tok_words] = tk[k];
        v_cache[base + ulong(dst_slot) * tok_words] = tv[k];
    }
}

// Compacts DFlash tap_buf rows win_nodes[k] -> k in-place (row_stride = n_taps * dim).
// Grid: ((row_stride + 255) / 256, 1, 1), threads: 256.
kernel void dflash_compact_tap(
    device float *tap [[buffer(0)]],
    constant uint *p [[buffer(1)]],
    uint col [[thread_position_in_grid]])
{
    uint row_stride = p[0], committed = p[1];
    if (col >= row_stride || committed == 0u || committed > 16u) return;
    float tmp[16];
    for (uint k = 0u; k < committed; ++k) {
        tmp[k] = tap[ulong(p[2u + k]) * row_stride + col];
    }
    for (uint k = 0u; k < committed; ++k) {
        tap[ulong(k) * row_stride + col] = tmp[k];
    }
}

// Block-local causal grouped convolution:
//   base:  [2, taps, dim] (F32)
//   delta: [T, 2, taps, dim / group_size] (F32)
//   x, out: [T, dim] (F32, distinct buffers)
kernel void dflash_grouped_conv(
    device const float *x [[buffer(0)]],
    device const float *base [[buffer(1)]],
    device const float *delta [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint *p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint T = p[0], dim = p[1], taps = p[2], group_size = p[3], side = p[4];
    if (gid >= T * dim) return;
    uint t = gid / dim;
    uint d = gid % dim;
    uint num_groups = dim / group_size;
    uint g = d / group_size;
    uint stride_delta = 2u * taps * num_groups;
    float acc = 0.0f;
    for (uint tap = 0; tap < taps; ++tap) {
        if (t >= tap) {
            uint st = side * taps + tap;
            float coeff = base[st * dim + d] + delta[t * stride_delta + st * num_groups + g];
            acc += coeff * x[(t - tap) * dim + d];
        }
    }
    out[gid] = acc;
}

// NEOX half-split RoPE on k_in [n_new, G, D] + FP16 ring store into k_ring/v_ring [G, win, D].
kernel void dflash_rope_neox_kv_store(
    device const float *k_in [[buffer(0)]],
    device const float *v_in [[buffer(1)]],
    device half *k_ring [[buffer(2)]],
    device half *v_ring [[buffer(3)]],
    device const float *inv_freq [[buffer(4)]],
    constant uint *p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint n_new = p[0], G = p[1], D = p[2], ctx_start = p[3], win = p[4];
    uint half_d = D >> 1;
    if (gid >= n_new * G * half_d) return;
    uint i = gid % half_d;
    uint tmp = gid / half_d;
    uint g = tmp % G;
    uint r = tmp / G;
    uint pos = ctx_start + r;
    uint slot = pos % win;
    float ang = float(pos) * inv_freq[i];
    float cs = cos(ang);
    float sn = sin(ang);
    uint src = (r * G + g) * D;
    float k0 = k_in[src + i];
    float k1 = k_in[src + half_d + i];
    uint dst = (g * win + slot) * D;
    k_ring[dst + i] = half(k0 * cs - k1 * sn);
    k_ring[dst + half_d + i] = half(k0 * sn + k1 * cs);
    v_ring[dst + i] = half(v_in[src + i]);
    v_ring[dst + half_d + i] = half(v_in[src + half_d + i]);
}

// In-place NEOX half-split RoPE on [T, n_heads, D] at positions pos0 .. pos0 + T - 1.
kernel void dflash_rope_neox_q(
    device float *x [[buffer(0)]],
    device const float *inv_freq [[buffer(1)]],
    constant uint *p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint T = p[0], H = p[1], D = p[2], pos0 = p[3];
    uint half_d = D >> 1;
    if (gid >= T * H * half_d) return;
    uint i = gid % half_d;
    uint tmp = gid / half_d;
    uint h = tmp % H;
    uint t = tmp / H;
    float ang = float(pos0 + t) * inv_freq[i];
    float cs = cos(ang);
    float sn = sin(ang);
    uint base = (t * H + h) * D;
    float x0 = x[base + i];
    float x1 = x[base + half_d + i];
    x[base + i] = x0 * cs - x1 * sn;
    x[base + half_d + i] = x0 * sn + x1 * cs;
}

// Non-causal GQA cross-attention over cached FP16 ring context [G, win, D] + fresh block [T, G, D].
// Metal KDA Flash-SplitK optimization:
// - Grid ((T + 1) / 2, H, 1), 128 threads (4 simdgroups) per TG.
// - Each TG serves 2 block tokens (t0, t1) reusing every k_ring/v_ring half4 load 2x.
// - 4 simdgroups split the SWA context window in parallel (4x less serial depth, ZERO barriers in loop!).
// - Split ring segments eliminate `% win`, native exp2(x*log2e), and 1 single final merge barrier.
[[max_total_threads_per_threadgroup(128)]]
kernel void dflash_attn_swa(
    device const float *q [[buffer(0)]],
    device const half *k_ring [[buffer(1)]],
    device const half *v_ring [[buffer(2)]],
    device const float *k_blk [[buffer(3)]],
    device const float *v_blk [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant uint *p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint T = p[0], H = p[1], G = p[2], D = p[3], total_ctx = p[4], win = p[5];
    float scale_log2e = as_type<float>(p[6]) * 1.4426950408889634f;
    uint t0 = tgid.x * 2u;
    uint t1 = t0 + 1u;
    uint h = tgid.y;
    if (t0 >= T || h >= H) return;
    bool has_t1 = t1 < T;
    uint g = h / (H / G);
    uint d4 = D >> 2;

    uint q_abs0 = total_ctx + t0;
    uint p_start0 = (q_abs0 + 1u > win) ? (q_abs0 + 1u - win) : 0u;
    uint q_abs1 = total_ctx + t1;
    uint p_start1 = has_t1 ? ((q_abs1 + 1u > win) ? (q_abs1 + 1u - win) : 0u) : p_start0;
    uint p_common = min(total_ctx, p_start1);

    device const float4 *q0_4 = (device const float4 *)(q + (ulong(t0) * H + h) * D);
    device const float4 *q1_4 = has_t1 ? (device const float4 *)(q + (ulong(t1) * H + h) * D) : q0_4;
    float4 qv0 = (lane < d4) ? (q0_4[lane] * scale_log2e) : float4(0.0f);
    float4 qv1 = (has_t1 && lane < d4) ? (q1_4[lane] * scale_log2e) : float4(0.0f);

    float m0 = -INFINITY, d0 = 0.0f;
    float4 acc0 = float4(0.0f);
    float m1 = -INFINITY, d1 = 0.0f;
    float4 acc1 = float4(0.0f);

    device const half4 *kr4 = (device const half4 *)(k_ring + ulong(g) * win * D);
    device const half4 *vr4 = (device const half4 *)(v_ring + ulong(g) * win * D);

    // Handle the single leading token (if any) visible to t0 but evicted for t1
    if (sg == 0u && p_start0 < p_common) {
        uint slot = p_start0 % win;
        uint off = slot * d4 + lane;
        float4 kv = (lane < d4) ? float4(kr4[off]) : float4(0.0f);
        float s0 = simd_sum(dot(qv0, kv));
        float4 vv = (lane < d4) ? float4(vr4[off]) : float4(0.0f);
        m0 = s0;
        d0 = 1.0f;
        acc0 = vv;
    }

    // Split [p_common, total_ctx) across 4 simdgroups in parallel (zero barriers in loop!)
    if (p_common < total_ctx) {
        uint rem = total_ctx - p_common;
        uint c0 = p_common + (rem * sg) / 4u;
        uint c1 = p_common + (rem * (sg + 1u)) / 4u;
        if (c0 < c1) {
            uint cnt = c1 - c0;
            uint slot0 = c0 % win;
            uint seg1 = min(cnt, win - slot0);
            uint seg2 = cnt - seg1;

            for (uint s = slot0; s < slot0 + seg1; ++s) {
                uint off = s * d4 + lane;
                float4 kv = (lane < d4) ? float4(kr4[off]) : float4(0.0f);
                float s0 = simd_sum(dot(qv0, kv));
                float s1 = has_t1 ? simd_sum(dot(qv1, kv)) : 0.0f;
                float4 vv = (lane < d4) ? float4(vr4[off]) : float4(0.0f);

                float mn0 = max(m0, s0);
                float a0 = (d0 > 0.0f) ? exp2(m0 - mn0) : 0.0f;
                float w0 = exp2(s0 - mn0);
                d0 = d0 * a0 + w0;
                acc0 = acc0 * a0 + w0 * vv;
                m0 = mn0;

                if (has_t1) {
                    float mn1 = max(m1, s1);
                    float a1 = (d1 > 0.0f) ? exp2(m1 - mn1) : 0.0f;
                    float w1 = exp2(s1 - mn1);
                    d1 = d1 * a1 + w1;
                    acc1 = acc1 * a1 + w1 * vv;
                    m1 = mn1;
                }
            }
            for (uint s = 0u; s < seg2; ++s) {
                uint off = s * d4 + lane;
                float4 kv = (lane < d4) ? float4(kr4[off]) : float4(0.0f);
                float s0 = simd_sum(dot(qv0, kv));
                float s1 = has_t1 ? simd_sum(dot(qv1, kv)) : 0.0f;
                float4 vv = (lane < d4) ? float4(vr4[off]) : float4(0.0f);

                float mn0 = max(m0, s0);
                float a0 = (d0 > 0.0f) ? exp2(m0 - mn0) : 0.0f;
                float w0 = exp2(s0 - mn0);
                d0 = d0 * a0 + w0;
                acc0 = acc0 * a0 + w0 * vv;
                m0 = mn0;

                if (has_t1) {
                    float mn1 = max(m1, s1);
                    float a1 = (d1 > 0.0f) ? exp2(m1 - mn1) : 0.0f;
                    float w1 = exp2(s1 - mn1);
                    d1 = d1 * a1 + w1;
                    acc1 = acc1 * a1 + w1 * vv;
                    m1 = mn1;
                }
            }
        }
    }

    // Fresh block tokens [0..T) handled by sg == 0 (only 16 tokens)
    if (sg == 0u) {
        device const float4 *kb4 = (device const float4 *)k_blk;
        device const float4 *vb4 = (device const float4 *)v_blk;
        for (uint b = 0u; b < T; ++b) {
            uint off = (b * G + g) * d4 + lane;
            float4 kv = (lane < d4) ? kb4[off] : float4(0.0f);
            float s0 = simd_sum(dot(qv0, kv));
            float s1 = has_t1 ? simd_sum(dot(qv1, kv)) : 0.0f;
            float4 vv = (lane < d4) ? vb4[off] : float4(0.0f);

            float mn0 = max(m0, s0);
            float a0 = (d0 > 0.0f) ? exp2(m0 - mn0) : 0.0f;
            float w0 = exp2(s0 - mn0);
            d0 = d0 * a0 + w0;
            acc0 = acc0 * a0 + w0 * vv;
            m0 = mn0;

            if (has_t1) {
                float mn1 = max(m1, s1);
                float a1 = (d1 > 0.0f) ? exp2(m1 - mn1) : 0.0f;
                float w1 = exp2(s1 - mn1);
                d1 = d1 * a1 + w1;
                acc1 = acc1 * a1 + w1 * vv;
                m1 = mn1;
            }
        }
    }

    // Merge 4 simdgroup partials in 1 single barrier (sg 0 finishes t0, sg 1 finishes t1 in parallel!)
    threadgroup float sm[2][4];
    threadgroup float sd[2][4];
    threadgroup float4 sa[2][4][32];
    if (lane == 0u) {
        sm[0][sg] = m0; sd[0][sg] = d0;
        sm[1][sg] = m1; sd[1][sg] = d1;
    }
    if (lane < d4) {
        sa[0][sg][lane] = acc0;
        sa[1][sg][lane] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < d4) {
        float gm = max(max(sm[0][0], sm[0][1]), max(sm[0][2], sm[0][3]));
        float gd = 0.0f;
        float4 ga = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (sd[0][s] > 0.0f) {
                float w = exp2(sm[0][s] - gm);
                gd += sd[0][s] * w;
                ga += sa[0][s][lane] * w;
            }
        }
        device float4 *o0 = (device float4 *)(out + (ulong(t0) * H + h) * D);
        o0[lane] = (gd > 0.0f) ? (ga / gd) : float4(0.0f);
    } else if (sg == 1u && has_t1 && lane < d4) {
        float gm = max(max(sm[1][0], sm[1][1]), max(sm[1][2], sm[1][3]));
        float gd = 0.0f;
        float4 ga = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (sd[1][s] > 0.0f) {
                float w = exp2(sm[1][s] - gm);
                gd += sd[1][s] * w;
                ga += sa[1][s][lane] * w;
            }
        }
        device float4 *o1 = (device float4 *)(out + (ulong(t1) * H + h) * D);
        o1[lane] = (gd > 0.0f) ? (ga / gd) : float4(0.0f);
    }
}

static inline void topk_better(thread float &bv, thread uint &bi, float v, uint i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

// Metal KDA 2-stage Exact Parallel GPU Top-16:
// Stage 1: Grid (n_parts, n_rows, 1), 128 threads/TG. Reads each vocab slice ONCE into SMEM
// (chunk <= 1600 floats = 6.4 KB) and extracts exact top-K in O(1)-mask SMEM passes (~50x faster!).
kernel void dflash_topk16_part(
    device const float *logits [[buffer(0)]],
    device float *part_vals [[buffer(1)]],
    device uint *part_ids [[buffer(2)]],
    constant uint *p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n_rows = p[0], n_vocab = p[1], K = p[2], n_parts = p[3], chunk = p[4];
    uint part = tgid.x;
    uint row_idx = tgid.y;
    if (part >= n_parts || row_idx >= n_rows) return;
    uint start = part * chunk;
    uint len = (start < n_vocab) ? min(chunk, n_vocab - start) : 0u;
    device const float *row = logits + ulong(row_idx) * n_vocab + start;

    threadgroup float s_buf[1600];
    threadgroup float s_v[4];
    threadgroup uint s_i[4];

    for (uint j = tid; j < len; j += 128u) s_buf[j] = row[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(row_idx) * n_parts + part) * K;
    for (uint k = 0u; k < K; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint j = tid; j < len; j += 128u) {
            topk_better(bv, bi, s_buf[j], j);
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            topk_better(bv, bi, simd_shuffle_down(bv, o), simd_shuffle_down(bi, o));
        }
        if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float rv = (lane < 4u) ? s_v[lane] : -INFINITY;
            uint ri = (lane < 4u) ? s_i[lane] : 0xFFFFFFFFu;
            for (ushort o = 2; o > 0; o >>= 1) {
                topk_better(rv, ri, simd_shuffle_down(rv, o), simd_shuffle_down(ri, o));
            }
            if (lane == 0u) {
                part_vals[out_base + k] = rv;
                part_ids[out_base + k] = (ri < len) ? (start + ri) : 0u;
                if (ri < len) s_buf[ri] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 2: Grid (n_rows, 1, 1), 256 threads/TG. Merges n_parts * K candidates into exact top-K.
kernel void dflash_topk16_merge(
    device const float *part_vals [[buffer(0)]],
    device const uint *part_ids [[buffer(1)]],
    device float *top_vals [[buffer(2)]],
    device uint *top_ids [[buffer(3)]],
    constant uint *p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint n_rows = p[0], n_cand = p[1], K = p[2];
    if (tgid >= n_rows) return;
    device const float *pv = part_vals + ulong(tgid) * n_cand;
    device const uint *pi = part_ids + ulong(tgid) * n_cand;

    threadgroup float s_cv[2560];
    threadgroup uint s_ci[2560];
    threadgroup float s_v[8];
    threadgroup uint s_i[8];
    threadgroup uint s_slot[8];

    for (uint j = tid; j < n_cand; j += 256u) {
        s_cv[j] = pv[j];
        s_ci[j] = pi[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < K; ++k) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint bslot = 0xFFFFFFFFu;
        for (uint j = tid; j < n_cand; j += 256u) {
            float v = s_cv[j];
            uint idx = s_ci[j];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; bslot = j; }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            float ov = simd_shuffle_down(bv, o);
            uint oi = simd_shuffle_down(bi, o);
            uint os = simd_shuffle_down(bslot, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bslot = os; }
        }
        if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; s_slot[sg] = bslot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float rv = (lane < 8u) ? s_v[lane] : -INFINITY;
            uint ri = (lane < 8u) ? s_i[lane] : 0xFFFFFFFFu;
            uint rs = (lane < 8u) ? s_slot[lane] : 0xFFFFFFFFu;
            for (ushort o = 4; o > 0; o >>= 1) {
                float ov = simd_shuffle_down(rv, o);
                uint oi = simd_shuffle_down(ri, o);
                uint os = simd_shuffle_down(rs, o);
                if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; rs = os; }
            }
            if (lane == 0u) {
                top_vals[tgid * K + k] = rv;
                top_ids[tgid * K + k] = ri;
                if (rs < n_cand) s_cv[rs] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Legacy single-TG topk16 kept for reference/self-test compatibility.
kernel void dflash_topk16(
    device const float *logits [[buffer(0)]],
    device float *top_vals [[buffer(1)]],
    device uint *top_ids [[buffer(2)]],
    constant uint *p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n_rows = p[0], n_vocab = p[1], K = p[2];
    if (tgid >= n_rows) return;
    device const float *row = logits + (ulong)tgid * n_vocab;
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];
    threadgroup uint picked[32];

    for (uint k = 0; k < K; ++k) {
        float best_v = -INFINITY;
        uint best_i = 0;
        for (uint i = tid; i < n_vocab; i += 256u) {
            bool skip = false;
            for (uint j = 0; j < k; ++j) {
                if (i == picked[j]) { skip = true; break; }
            }
            if (skip) continue;
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_val[tid + stride] > s_val[tid] ||
                    (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
                    s_val[tid] = s_val[tid + stride];
                    s_idx[tid] = s_idx[tid + stride];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            picked[k] = s_idx[0];
            top_vals[tgid * K + k] = s_val[0];
            top_ids[tgid * K + k] = s_idx[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// DFlash2 CandidateSelector:
//   scores[s, p, c] = top_vals[s, c] + sum_r( pred_cb[pred_id, r] * hidden_proj[s, r] * succ_cb[succ_id, r] )
//   pred_cb, succ_cb: BF16 [vocab, rank] (raw uint16)
//   hidden_proj: F32 [steps, rank]
// Grid: (steps, K, K) threadgroups of 256 threads (rank=256).
kernel void dflash_selector_score(
    device const ushort *pred_cb [[buffer(0)]],
    device const ushort *succ_cb [[buffer(1)]],
    device const float *hidden_proj [[buffer(2)]],
    device const float *top_vals [[buffer(3)]],
    device const uint *top_ids [[buffer(4)]],
    device float *out_scores [[buffer(5)]],
    constant uint *p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    uint steps = p[0], K = p[1], rank = p[2], anchor_id = p[3];
    uint s = tgid.x;
    uint pred_k = tgid.y;
    uint cand_k = tgid.z;
    if (s >= steps || pred_k >= K || cand_k >= K) return;

    uint pred_id = (s == 0u) ? anchor_id : top_ids[(s - 1u) * K + pred_k];
    uint succ_id = top_ids[s * K + cand_k];

    float partial = 0.0f;
    for (uint r = tid; r < rank; r += 256u) {
        float pv = as_type<float>(uint(pred_cb[(ulong)pred_id * rank + r]) << 16);
        float sv = as_type<float>(uint(succ_cb[(ulong)succ_id * rank + r]) << 16);
        float hv = hidden_proj[s * rank + r];
        partial += pv * hv * sv;
    }
    float ssum = simd_sum(partial);
    threadgroup float s_red[8];
    if (simd_lane == 0) s_red[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        out_scores[(s * K + pred_k) * K + cand_k] = top_vals[s * K + cand_k] + tot;
    }
}
