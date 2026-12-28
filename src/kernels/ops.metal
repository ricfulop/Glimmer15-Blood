// Small kernels for Muse Glimmer 1.5: embeddings (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/BF16/F16/F32),
// RMSNorm (weighted, weightless, QK per-head, fused post-norm+residual), RoPE,
// hybrid KV store (FP16 SWA ring & asymmetric INT4 q4_gs32_zpf16 global),
// attention output gate (mul_sigmoid), SwiGLU, add, logit scale+softcap, argmax.

// --- Embedding lookup kernels (one thread per output value: grid x over E, y over rows) ---

kernel void embed_q2_K(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                       device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    device const uchar *b = weight + ulong(token[row]) * p.row_bytes + ulong(j / 256) * 84;
    uint k = j % 256;
    uint half_idx = k / 128, jb = (k % 128) / 32, r = k % 32;
    uint shift = 2 * jb;
    uint is = half_idx * 8 + 2 * jb + (r / 16);
    uchar sc = b[is];
    float dl = float(*(device const half *)(b + 80)) * float(sc & 0xFu);
    float ml = float(*(device const half *)(b + 82)) * float(sc >> 4);
    uchar qb = b[16 + half_idx * 32 + r];
    out[ulong(row) * p.n + j] = dl * float((qb >> shift) & 3u) - ml;
}

kernel void embed_q3_K(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                       device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    device const uchar *b = weight + ulong(token[row]) * p.row_bytes + ulong(j / 256) * 110;
    uint k = j % 256;
    uint half_idx = k / 128, jb = (k % 128) / 32, r = k % 32;
    uint shift = 2 * jb;
    uchar m_bit = uchar(1u << (half_idx * 4 + jb));
    uint is = half_idx * 8 + 2 * jb + (r / 16);
    uint a0 = as_type<uint>(ushort2(*(device const packed_ushort2 *)(b + 96)));
    uint a1 = as_type<uint>(ushort2(*(device const packed_ushort2 *)(b + 100)));
    uint a2 = as_type<uint>(ushort2(*(device const packed_ushort2 *)(b + 104)));
    const uint km1 = 0x03030303u, km2 = 0x0F0F0F0Fu;
    uint sc_w;
    if (is < 4)       sc_w = (a0 & km2) | (((a2 >> 0) & km1) << 4);
    else if (is < 8)  sc_w = (a1 & km2) | (((a2 >> 2) & km1) << 4);
    else if (is < 12) sc_w = ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4);
    else              sc_w = ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4);
    int sc_i = int((sc_w >> (8 * (is & 3u))) & 0xFFu) - 32;
    float dl = float(*(device const half *)(b + 108)) * float(sc_i);
    uchar qb = b[32 + half_idx * 32 + r];
    uchar hm = b[r];
    int v = int((qb >> shift) & 3u) - ((hm & m_bit) ? 0 : 4);
    out[ulong(row) * p.n + j] = dl * float(v);
}

kernel void embed_q4_K(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                       device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    device const uchar *b = weight + ulong(token[row]) * p.row_bytes + ulong(j / 256) * 144;
    uint k = j % 256;
    uint grp = k / 64, sub = (k % 64) / 32, l = k % 32;
    uint is = grp * 2 + sub;
    device const uchar *sc = b + 4;
    uint s_u, m_u;
    if (is < 4) {
        s_u = sc[is] & 63u;
        m_u = sc[is + 4] & 63u;
    } else {
        s_u = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4);
        m_u = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
    }
    float d = float(*(device const half *)b) * float(s_u);
    float mn = float(*(device const half *)(b + 2)) * float(m_u);
    uchar qb = b[16 + grp * 32 + l];
    uint q = (sub == 0) ? (qb & 0xFu) : (qb >> 4);
    out[ulong(row) * p.n + j] = d * float(q) - mn;
}

kernel void embed_q5_K(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                       device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    device const uchar *b = weight + ulong(token[row]) * p.row_bytes + ulong(j / 256) * 176;
    uint k = j % 256;
    uint grp = k / 64, sub = (k % 64) / 32, l = k % 32;
    uint is = grp * 2 + sub;
    device const uchar *sc = b + 4;
    uint s_u, m_u;
    if (is < 4) {
        s_u = sc[is] & 63u;
        m_u = sc[is + 4] & 63u;
    } else {
        s_u = (sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4);
        m_u = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
    }
    float d = float(*(device const half *)b) * float(s_u);
    float mn = float(*(device const half *)(b + 2)) * float(m_u);
    uchar qh = b[16 + l];
    uchar qb = b[48 + grp * 32 + l];
    uint q = ((sub == 0) ? (qb & 0xFu) : (qb >> 4)) + ((qh & (1u << is)) ? 16u : 0u);
    out[ulong(row) * p.n + j] = d * float(q) - mn;
}

kernel void embed_q6_K(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                       device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    device const uchar *b = weight + ulong(token[row]) * p.row_bytes + ulong(j / 256) * 210;
    uint k = j % 256;
    uint h = k / 128, r = k % 128, quad = r / 32, i = r % 32;
    device const uchar *lo = b + 64 * h;
    device const uchar *hi = b + 128 + 32 * h;
    uchar l = lo[i + (quad & 1) * 32];
    uint low = (quad < 2) ? (l & 15) : (l >> 4);
    uint v = low | (((hi[i] >> (2 * quad)) & 3) << 4);
    float d = float(*(device const half *)(b + 208));
    float sc = float(((device const char *)(b + 192))[k / 16]);
    out[ulong(row) * p.n + j] = d * sc * (float(int(v)) - 32.0f);
}

kernel void embed_q8_0(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                       device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    device const uchar *b = weight + ulong(token[row]) * p.row_bytes + ulong(j / 32) * 34;
    float d = float(*(device const half *)b);
    float q = float(((device const char *)(b + 2))[j % 32]);
    out[ulong(row) * p.n + j] = d * q;
}

kernel void embed_bf16(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                       device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    ushort u = *(device const ushort *)(weight + ulong(token[row]) * p.row_bytes + ulong(j) * 2);
    out[ulong(row) * p.n + j] = as_type<float>(uint(u) << 16);
}

kernel void embed_f16(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                      device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    half h = *(device const half *)(weight + ulong(token[row]) * p.row_bytes + ulong(j) * 2);
    out[ulong(row) * p.n + j] = float(h);
}

kernel void embed_f32(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                      device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    out[ulong(row) * p.n + j] = *(device const float *)(weight + ulong(token[row]) * p.row_bytes + ulong(j) * 4);
}

// --- Normalization kernels ---

// Weightless RMSNorm in-place or out-of-place (used for Muse Glimmer embedding norm).
kernel void rms_norm_noweight(device const float *x [[buffer(0)]], device float *out [[buffer(1)]],
                              constant NormParams &p [[buffer(2)]],
                              uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                              uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    const uint n4 = p.n_embd / 4;
    device const float4 *xr = (device const float4 *)(x + ulong(row) * p.n_embd);
    float sum = 0.0f;
    for (uint i = t; i < n4; i += nt) {
        float4 v = xr[i];
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) part[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(part[0] / float(p.n_embd) + p.eps);
    device float4 *o = (device float4 *)(out + ulong(row) * p.n_embd);
    for (uint i = t; i < n4; i += nt) {
        o[i] = xr[i] * inv;
    }
}

// One threadgroup of 256 threads per row (float4 vectorized, supports any n_embd % 4 == 0 including 6656).
kernel void rms_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device float *out [[buffer(2)]], constant NormParams &p [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    const uint n4 = p.n_embd / 4;
    device const float4 *xr = (device const float4 *)(x + ulong(row) * p.n_embd);
    float4 reg[7];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = xr[i];
        if (k < 7) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) part[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(part[0] / float(p.n_embd) + p.eps);
    device const float4 *wr = (device const float4 *)w;
    device float4 *o = (device float4 *)(out + ulong(row) * p.n_embd);
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 7) ? reg[k] : xr[i];
        o[i] = v * inv * wr[i];
    }
}

// Fused post-norm + residual add: x[row] += rms_norm(res[row], eps=1e-8) * w_post.
kernel void post_norm_add(device float *x [[buffer(0)]], device const float *res [[buffer(1)]],
                          device const float *w_post [[buffer(2)]], constant NormParams &p [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                          uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    const uint n4 = p.n_embd / 4;
    device const float4 *rr = (device const float4 *)(res + ulong(row) * p.n_embd);
    float4 reg[7];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = rr[i];
        if (k < 7) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) part[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(part[0] / float(p.n_embd) + p.eps);
    device const float4 *wr = (device const float4 *)w_post;
    device float4 *xr = (device float4 *)(x + ulong(row) * p.n_embd);
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 7) ? reg[k] : rr[i];
        xr[i] = xr[i] + v * inv * wr[i];
    }
}

// Metal KDA Fusion: fused post-norm residual add + next-block RMSNorm in one dispatch!
//   x[row] += rms_norm(res[row], post_eps) * w_post
//   out[row] = rms_norm(x[row], norm_eps) * w_next
// Eliminates 104 dispatches + 104 barriers + 104 hidden-state DRAM roundtrips per forward pass.
kernel void post_norm_add_rms_norm(
    device float *x [[buffer(0)]],
    device const float *res [[buffer(1)]],
    device const float *w_post [[buffer(2)]],
    device const float *w_next [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant uint *p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n_embd = p[1];
    const float post_eps = as_type<float>(p[2]);
    const float norm_eps = as_type<float>(p[3]);
    threadgroup float part[32];
    const uint n4 = n_embd / 4;
    device const float4 *rr = (device const float4 *)(res + ulong(row) * n_embd);
    float4 reg[7];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = rr[i];
        if (k < 7) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) part[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_r = rsqrt(part[0] / float(n_embd) + post_eps);
    device const float4 *wp = (device const float4 *)w_post;
    device float4 *xr = (device float4 *)(x + ulong(row) * n_embd);

    float sum_x = 0.0f;
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 7) ? reg[k] : rr[i];
        float4 nv = xr[i] + v * inv_r * wp[i];
        xr[i] = nv;
        if (k < 7) reg[k] = nv;
        sum_x += dot(nv, nv);
    }
    sum_x = simd_sum(sum_x);
    if (lane == 0) part[sg] = sum_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) part[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_x = rsqrt(part[0] / float(n_embd) + norm_eps);
    device const float4 *wn = (device const float4 *)w_next;
    device float4 *o = (device float4 *)(out + ulong(row) * n_embd);
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 nv = (k < 7) ? reg[k] : xr[i];
        o[i] = nv * inv_x * wn[i];
    }
}

// Fused residual add + RMS norm (kept for compatibility).
kernel void add_rms_norm(device float *x [[buffer(0)]], device const float *res [[buffer(1)]],
                         device const float *w [[buffer(2)]], device float *out [[buffer(3)]],
                         constant NormParams &p [[buffer(4)]],
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    const uint n4 = p.n_embd / 4;
    device float4 *xr = (device float4 *)(x + ulong(row) * p.n_embd);
    device const float4 *rr = (device const float4 *)(res + ulong(row) * p.n_embd);
    float4 reg[7];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = xr[i] + rr[i];
        xr[i] = v;
        if (k < 7) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = lane < (nt + 31) / 32 ? part[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) part[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(part[0] / float(p.n_embd) + p.eps);
    device const float4 *wr = (device const float4 *)w;
    device float4 *o = (device float4 *)(out + ulong(row) * p.n_embd);
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 7) ? reg[k] : xr[i];
        o[i] = v * inv * wr[i];
    }
}

// Per-head QK RMSNorm in-place: x [n_rows, n_heads, head_dim] *= rsqrt(mean(x^2)+eps) * w [head_dim].
// Grid: (n_heads, n_rows, 1), threads: (32, 1, 1) — 1 simdgroup per (row, head), zero TG memory.
kernel void qk_rms_norm(device float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                        constant QkNormParams &p [[buffer(2)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, row = tg.y;
    const uint n4 = p.head_dim / 4;
    device float4 *xh = (device float4 *)(x + (ulong(row) * p.n_heads + h) * p.head_dim);
    device const float4 *wh = (device const float4 *)w;
    float sum = 0.0f;
    float4 v0 = float4(0.0f);
    if (lane < n4) {
        v0 = xh[lane];
        sum += dot(v0, v0);
    }
    for (uint i = lane + 32; i < n4; i += 32) {
        float4 v = xh[i];
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    float inv = rsqrt(sum / float(p.head_dim) + p.eps);
    if (lane < n4) xh[lane] = v0 * inv * wh[lane];
    for (uint i = lane + 32; i < n4; i += 32) xh[i] = xh[i] * inv * wh[i];
}

// --- RoPE & Hybrid KV Store ---

static inline float2 np_cos_sin(float x) {
    float q = rint(x * 0x1.45f306p-1f);
    float r = fma(q, -0x1.921fb0p+00f, x);
    r = fma(q, -0x1.5110b4p-22f, r);
    r = fma(q, -0x1.846988p-48f, r);
    float r2 = r * r;
    float cp = fma(0x1.98e616p-16f, r2, -0x1.6c06dcp-10f);
    cp = fma(cp, r2, 0x1.55553cp-05f);
    cp = fma(cp, r2, -0x1.000000p-01f);
    cp = fma(cp, r2, 0x1.000000p+00f);
    float sp = fma(0x1.7d3bbcp-19f, r2, -0x1.a06bbap-13f);
    sp = fma(sp, r2, 0x1.11119ap-07f);
    sp = fma(sp, r2, -0x1.555556p-03f);
    sp = fma(sp, r2, 0.0f);
    sp = fma(sp, r, r);
    int iq = int(rint(q));
    int ic = iq + 1;
    float s = (iq & 1) == 0 ? sp : cp;
    float c = (ic & 1) == 0 ? sp : cp;
    if ((iq & 2) == 2) s = 0.0f - s;
    if ((ic & 2) == 2) c = 0.0f - c;
    return float2(c, s);
}

static inline float2 rot_pair(float a, float b, float f, uint pos) {
    float2 cs = np_cos_sin(float(pos) * f);
    float c = cs.x, s = cs.y;
    float ac = fma(a, c, 0.0f), bs = fma(b, s, 0.0f), as = fma(a, s, 0.0f), bc = fma(b, c, 0.0f);
    return float2(ac - bs, as + bc);
}

// SAW-INT4 (arXiv:2604.19157) register-only group-local orthogonal 32-point Fast Walsh-Hadamard Transform.
// Lane `l` (0..31) holds (x[l], x[32+l], x[64+l], x[96+l]). Applying H_32 / sqrt(32) independently within
// each 32-element q4_gs32_zpf16 quantization group (block-diagonal I_4 (x) H_32 / sqrt(32)):
//   1. Is strictly orthogonal (U^T U = I_128), preserving Q.K inner products exactly,
//   2. Uses 0 B SMEM and 0 barriers (pure SIMD32 butterfly),
//   3. Flattens outlier channels within each 32-element group WITHOUT bleeding low-frequency RoPE band
//      energy (dims 96..127) into high-frequency RoPE bands (dims 0..31) that already have their own FP16 scale!
static inline void fwht_128_reg(thread float &v0, thread float &v1, thread float &v2, thread float &v3, uint lane) {
    for (ushort stride = 1; stride < 32; stride <<= 1) {
        bool neg = (lane & stride) != 0;
        float p0 = simd_shuffle_xor(v0, stride);
        float p1 = simd_shuffle_xor(v1, stride);
        float p2 = simd_shuffle_xor(v2, stride);
        float p3 = simd_shuffle_xor(v3, stride);
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    constexpr float INV_SQRT32 = 0.17677669529663689f;
    v0 *= INV_SQRT32;
    v1 *= INV_SQRT32;
    v2 *= INV_SQRT32;
    v3 *= INV_SQRT32;
}

// One thread per pair. Grid: x over heads * head_dim / 2, y over rows.
kernel void rope_q(device const float *q_in [[buffer(0)]], device float *q_out [[buffer(1)]],
                   device const float *inv_freq [[buffer(2)]], device const uint *pos [[buffer(3)]],
                   constant RopeParams &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    uint half_d = p.head_dim / 2;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.n_rows) return;
    uint i = gid.x % half_d;
    ulong at = ulong(gid.y) * p.n_heads * p.head_dim + 2 * ulong(gid.x);
    float2 r = rot_pair(q_in[at], q_in[at + 1], inv_freq[i], pos[gid.y]);
    q_out[at] = r.x;
    q_out[at + 1] = r.y;
}

// RoPE + register-only 128-dim FWHT for Global INT4 query heads (head_dim == 128).
// Grid: (n_heads, n_rows, 1), threads: (32, 1, 1).
kernel void rope_q_fwht(device const float *q_in [[buffer(0)]], device float *q_out [[buffer(1)]],
                        device const float *inv_freq [[buffer(2)]], device const uint *pos [[buffer(3)]],
                        constant RopeParams &p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, row = tg.y;
    const uint pt = pos[row];
    const ulong base = (ulong(row) * p.n_heads + h) * 128ul;
    const uint even = lane & ~1u;
    const bool is_odd = (lane & 1u) != 0;
    float qv[4];
    for (uint grp = 0; grp < 4; grp++) {
        uint d0 = grp * 32 + even;
        float2 r = rot_pair(q_in[base + d0], q_in[base + d0 + 1], inv_freq[d0 / 2], pt);
        qv[grp] = is_odd ? r.y : r.x;
    }
    fwht_128_reg(qv[0], qv[1], qv[2], qv[3], lane);
    for (uint grp = 0; grp < 4; grp++) {
        q_out[base + grp * 32 + lane] = qv[grp];
    }
}

// FP16 KV store (used for SWA ring buffers and FP16 test mode).
kernel void kv_store(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                     device half *k_cache [[buffer(2)]], device half *v_cache [[buffer(3)]],
                     device const float *inv_freq [[buffer(4)]], device const uint *pos [[buffer(5)]],
                     device const uint *row_base [[buffer(6)]], constant RopeParams &p [[buffer(7)]],
                     uint2 gid [[thread_position_in_grid]]) {
    uint half_d = p.head_dim / 2;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.n_rows) return;
    uint g = gid.x / half_d, i = gid.x % half_d, d = 2 * i;
    ulong src = ulong(gid.y) * p.n_heads * p.head_dim + ulong(g) * p.head_dim + d;
    float2 r = rot_pair(k[src], k[src + 1], inv_freq[i], pos[gid.y]);
    ulong dst = ulong(row_base[gid.y]) + ulong(g) * p.head_stride + d;
    k_cache[dst] = half(r.x);
    k_cache[dst + 1] = half(r.y);
    v_cache[dst] = half(v[src]);
    v_cache[dst + 1] = half(v[src + 1]);
}

// Asymmetric INT4 (q4_gs32_zpf16) KV store for Global layers (fallback for head_dim != 128).
// Each group of 32 dims is packed into 20 bytes: half d (2B), half m (2B), uchar qs[16] (lo=0..15, hi=16..31).
// Grid: (n_heads * (head_dim / 32), n_rows, 1), threads: (32, 1, 1).
// `row_base[row]` is a BYTE offset (slot * (head_dim/32) * 20), `head_stride` is a BYTE stride per KV head.
kernel void kv_store_q4(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                        device uchar *k_cache [[buffer(2)]], device uchar *v_cache [[buffer(3)]],
                        device const float *inv_freq [[buffer(4)]], device const uint *pos [[buffer(5)]],
                        device const uint *row_base [[buffer(6)]], constant RopeParams &p [[buffer(7)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint n_grp = p.head_dim / 32;
    const uint g = tg.x / n_grp;
    const uint grp = tg.x % n_grp;
    const uint row = tg.y;
    const uint d0 = grp * 32;
    const ulong src_base = (ulong(row) * p.n_heads + g) * p.head_dim + d0;
    const uint pair_i = (d0 + (lane & ~1u)) / 2;
    const float2 r = rot_pair(k[src_base + (lane & ~1u)], k[src_base + (lane & ~1u) + 1], inv_freq[pair_i], pos[row]);
    const float kval = (lane & 1u) == 0 ? r.x : r.y;
    const float vval = v[src_base + lane];

    const ulong dst_byte = ulong(row_base[row]) + ulong(g) * ulong(p.head_stride) + ulong(grp) * 20;

    // Quantize K group of 32
    {
        float mn = simd_min(kval);
        float mx = simd_max(kval);
        float d = (mx > mn) ? (mx - mn) / 15.0f : 0.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint q = uint(clamp(rint((kval - mn) * id), 0.0f, 15.0f));
        uint qhi = simd_shuffle_down(q, 16);
        device uchar *kb = k_cache + dst_byte;
        if (lane == 0) {
            *(device half *)(kb + 0) = half(d);
            *(device half *)(kb + 2) = half(mn);
        }
        if (lane < 16) kb[4 + lane] = uchar(q | (qhi << 4));
    }
    // Quantize V group of 32
    {
        float mn = simd_min(vval);
        float mx = simd_max(vval);
        float d = (mx > mn) ? (mx - mn) / 15.0f : 0.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint q = uint(clamp(rint((vval - mn) * id), 0.0f, 15.0f));
        uint qhi = simd_shuffle_down(q, 16);
        device uchar *vb = v_cache + dst_byte;
        if (lane == 0) {
            *(device half *)(vb + 0) = half(d);
            *(device half *)(vb + 2) = half(mn);
        }
        if (lane < 16) vb[4 + lane] = uchar(q | (qhi << 4));
    }
}

// SAW-INT4 (arXiv:2604.19157) RoPE + 128-dim FWHT + q4_gs32_zpf16 KV store (head_dim == 128).
// Grid: (n_heads, n_rows, 1), threads: (32, 1, 1) — 1 simdgroup handles all 4 groups in registers!
kernel void kv_store_q4_fwht(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                             device uchar *k_cache [[buffer(2)]], device uchar *v_cache [[buffer(3)]],
                             device const float *inv_freq [[buffer(4)]], device const uint *pos [[buffer(5)]],
                             device const uint *row_base [[buffer(6)]], constant RopeParams &p [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.x;
    const uint row = tg.y;
    const uint pt = pos[row];
    const ulong src_base = (ulong(row) * p.n_heads + g) * 128ul;
    const uint even = lane & ~1u;
    const bool is_odd = (lane & 1u) != 0;
    float kv[4];
    for (uint grp = 0; grp < 4; grp++) {
        uint d0 = grp * 32 + even;
        float2 r = rot_pair(k[src_base + d0], k[src_base + d0 + 1], inv_freq[d0 / 2], pt);
        kv[grp] = is_odd ? r.y : r.x;
    }
    fwht_128_reg(kv[0], kv[1], kv[2], kv[3], lane);

    const ulong dst_head = ulong(row_base[row]) + ulong(g) * ulong(p.head_stride);
    for (uint grp = 0; grp < 4; grp++) {
        const ulong dst_byte = dst_head + ulong(grp) * 20ul;
        const float kval = kv[grp];
        {
            float mn = simd_min(kval);
            float mx = simd_max(kval);
            float d = (mx > mn) ? (mx - mn) / 15.0f : 0.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint q = uint(clamp(rint((kval - mn) * id), 0.0f, 15.0f));
            uint qhi = simd_shuffle_down(q, 16);
            device uchar *kb = k_cache + dst_byte;
            if (lane == 0) {
                *(device half *)(kb + 0) = half(d);
                *(device half *)(kb + 2) = half(mn);
            }
            if (lane < 16) kb[4 + lane] = uchar(q | (qhi << 4));
        }
        const float vval = v[src_base + grp * 32 + lane];
        {
            float mn = simd_min(vval);
            float mx = simd_max(vval);
            float d = (mx > mn) ? (mx - mn) / 15.0f : 0.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint q = uint(clamp(rint((vval - mn) * id), 0.0f, 15.0f));
            uint qhi = simd_shuffle_down(q, 16);
            device uchar *vb = v_cache + dst_byte;
            if (lane == 0) {
                *(device half *)(vb + 0) = half(d);
                *(device half *)(vb + 2) = half(mn);
            }
            if (lane < 16) vb[4 + lane] = uchar(q | (qhi << 4));
        }
    }
}

// --- Elementwise ops ---

// Attention output gate: out[i] = att[i] * sigmoid(gate[i]).
kernel void mul_sigmoid(device float4 *att [[buffer(0)]], device const float4 *gate [[buffer(1)]],
                        constant VecParams &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n / 4) return;
    float4 g = gate[i];
    att[i] = att[i] / (1.0f + precise::exp(-g));
}

kernel void swiglu(device const float4 *gate [[buffer(0)]], device const float4 *up [[buffer(1)]],
                   device float4 *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p.n / 4) return;
    float4 g = gate[i];
    out[i] = g / (1.0f + precise::exp(-g)) * up[i];
}

kernel void add(device const float4 *a [[buffer(0)]], device const float4 *b [[buffer(1)]], device float4 *out [[buffer(2)]],
                constant VecParams &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n / 4) out[i] = a[i] + b[i];
}

// In-place logit scaling + optional tanh softcapping.
kernel void scale_softcap(device float4 *logits [[buffer(0)]], constant ScaleCapParams &p [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.n / 4) return;
    float4 v = logits[i] * p.scale;
    if (p.softcap > 0.0f) {
        v = p.softcap * tanh(v / p.softcap);
    }
    logits[i] = v;
}

static inline void better(thread float &bv, thread uint &bi, float v, uint i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

// One threadgroup of 1024 threads per row (float4 vectorized); ties go to the lower ID.
kernel void argmax(device const float4 *logits [[buffer(0)]], device uint *token [[buffer(1)]],
                   constant VecParams &p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                   uint t [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float pv[32];
    threadgroup uint pi[32];
    const uint n4 = p.n / 4;
    device const float4 *z = logits + ulong(row) * n4;
    float bv = -FLT_MAX;
    uint bi = 0xFFFFFFFFu;
    for (uint i = t; i < n4; i += nt) {
        float4 v = z[i];
        uint base = i * 4;
        better(bv, bi, v.x, base);
        better(bv, bi, v.y, base + 1);
        better(bv, bi, v.z, base + 2);
        better(bv, bi, v.w, base + 3);
    }
    for (ushort o = 16; o > 0; o /= 2) better(bv, bi, simd_shuffle_down(bv, o), simd_shuffle_down(bi, o));
    if (lane == 0) { pv[sg] = bv; pi[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        bool live = lane < (nt + 31) / 32;
        bv = live ? pv[lane] : -FLT_MAX;
        bi = live ? pi[lane] : 0xFFFFFFFFu;
        for (ushort o = 16; o > 0; o /= 2) better(bv, bi, simd_shuffle_down(bv, o), simd_shuffle_down(bi, o));
        if (lane == 0) token[row] = bi;
    }
}
