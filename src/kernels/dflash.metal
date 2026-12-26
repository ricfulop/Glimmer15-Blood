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
// One threadgroup of 128 threads (D=128) per (t in 0..T, h in 0..H).
kernel void dflash_attn_swa(
    device const float *q [[buffer(0)]],
    device const half *k_ring [[buffer(1)]],
    device const half *v_ring [[buffer(2)]],
    device const float *k_blk [[buffer(3)]],
    device const float *v_blk [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant uint *p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    uint T = p[0], H = p[1], G = p[2], D = p[3], total_ctx = p[4], win = p[5];
    float scale = as_type<float>(p[6]);
    uint t = tgid.x;
    uint h = tgid.y;
    if (t >= T || h >= H || tid >= D) return;
    uint g = h / (H / G);
    uint q_abs = total_ctx + t;
    uint p_start = (q_abs + 1u > win) ? (q_abs + 1u - win) : 0u;

    float qv = q[(t * H + h) * D + tid] * scale;
    threadgroup float s_red[4];
    float m = -INFINITY;
    float denom = 0.0f;
    float acc = 0.0f;

    uint ring_head = g * win * D;
    for (uint pos = p_start; pos < total_ctx; ++pos) {
        uint slot = pos % win;
        uint off = ring_head + slot * D + tid;
        float kv = float(k_ring[off]);
        float ssum = simd_sum(qv * kv);
        if (simd_lane == 0) s_red[simd_id] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float w = exp(score - m_new);
        denom = denom * alpha + w;
        acc = acc * alpha + w * float(v_ring[off]);
        m = m_new;
    }

    for (uint b = 0; b < T; ++b) {
        uint off = (b * G + g) * D + tid;
        float kv = k_blk[off];
        float ssum = simd_sum(qv * kv);
        if (simd_lane == 0) s_red[simd_id] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float w = exp(score - m_new);
        denom = denom * alpha + w;
        acc = acc * alpha + w * v_blk[off];
        m = m_new;
    }

    out[(t * H + h) * D + tid] = (denom > 0.0f) ? (acc / denom) : 0.0f;
}

// Exact GPU top-16 per row over [n_rows, n_vocab] float32 logits.
// One threadgroup of 256 threads per row.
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
