// Muse Glimmer 1.5 On-Demand ViT-G/14 Vision Encoder kernels.
// 50-layer ViT (n_embd=1536, n_heads=16, head_dim=96, n_ff=8960, eps=1e-5, GELU-erf, 2D RoPE)
// + 2x2 pixel-shuffle (6144) + 3-layer BF16 MLP projector (6144 -> 4096 -> 4096 -> 6656).
// Linear projections reuse mul_mm_pre_{q4_1, q8_0, bf16, f32} from matmul_pre.metal.

// High-precision float32 erf(x) (Abramowitz & Stegun 7.1.26, max error < 1.5e-7).
static inline float vit_erf_approx(float x) {
    const float s = x < 0.0f ? -1.0f : 1.0f;
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float y = 1.0f - poly * precise::exp(-ax * ax);
    return s * y;
}

// Patch Conv3d(pt=2) for still image: out[tok, oc] = dot(patch[tok], w0[oc] + w1[oc]) + pos[tok, oc].
// patches: [n_tok, patch_dim] (patch_dim = 3*14*14 = 588)
// w0, w1: [n_embd, patch_dim] F32
// pos_embd: [n_tok, n_embd] F32 (already bilinearly resized)
// params: [n_tok, n_embd, patch_dim, has_w1]
// Grid: (ceil(n_embd/64), n_tok, 1), threads: (64, 1, 1).
kernel void vit_patch_embed(
    const device float *patches [[buffer(0)]],
    const device float *w0 [[buffer(1)]],
    const device float *w1 [[buffer(2)]],
    const device float *pos_embd [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant uint4 &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint oc = gid.x;
    const uint tok = gid.y;
    const uint n_tok = p.x;
    const uint n_embd = p.y;
    const uint patch_dim = p.z;
    const uint has_w1 = p.w;
    if (tok >= n_tok || oc >= n_embd) return;

    const device float *px = patches + ulong(tok) * patch_dim;
    const device float *k0 = w0 + ulong(oc) * patch_dim;
    const device float *k1 = w1 + ulong(oc) * patch_dim;
    float sum = 0.0f;
    if (has_w1 != 0) {
        for (uint i = 0; i < patch_dim; i++) sum += px[i] * (k0[i] + k1[i]);
    } else {
        for (uint i = 0; i < patch_dim; i++) sum += px[i] * k0[i];
    }
    out[ulong(tok) * n_embd + oc] = sum + pos_embd[ulong(tok) * n_embd + oc];
}

// Row gather: out[row, c] = x[perm[row], c].
// params: [n_rows, n_cols, 0, 0] (n_cols % 4 == 0).
// Grid: (ceil((n_cols/4)/64), n_rows, 1), threads: (64, 1, 1).
kernel void vit_gather_rows(
    const device float4 *x [[buffer(0)]],
    const device uint *perm [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant uint4 &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint n_rows = p.x;
    const uint cols4 = p.y >> 2;
    const uint c = gid.x;
    const uint row = gid.y;
    if (row >= n_rows || c >= cols4) return;
    const uint src = perm[row];
    out[ulong(row) * cols4 + c] = x[ulong(src) * cols4 + c];
}

// Standard LayerNorm with weight & bias: out[row, c] = (x - mean) * rsqrt(var + eps) * w[c] + b[c].
// params: [n_rows, n_cols, eps_bits, 0]
// Grid: (n_rows, 1, 1), threads: (256, 1, 1).
kernel void vit_layernorm(
    const device float *x [[buffer(0)]],
    const device float *w [[buffer(1)]],
    const device float *b [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint4 &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n_cols = p.y;
    const float eps = as_type<float>(p.z);
    const device float *xr = x + ulong(row) * n_cols;
    device float *yr = out + ulong(row) * n_cols;

    threadgroup float partials[8];
    float sum = 0.0f;
    for (uint i = tid; i < n_cols; i += 256) sum += xr[i];
    sum = simd_sum(sum);
    if (lane == 0) partials[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = lane < 8 ? partials[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) partials[0] = tot / float(n_cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = partials[0];

    float vsum = 0.0f;
    for (uint i = tid; i < n_cols; i += 256) {
        const float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (lane == 0) partials[sg] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = lane < 8 ? partials[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) partials[0] = rsqrt(tot / float(n_cols) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partials[0];

    for (uint i = tid; i < n_cols; i += 256) {
        yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

// In-place bias addition: y[row, c] += b[c].
// params: [n_rows, n_cols, 0, 0] (n_cols % 4 == 0).
// Grid: (ceil((n_cols/4)/64), n_rows, 1), threads: (64, 1, 1).
kernel void vit_add_bias(
    device float4 *y [[buffer(0)]],
    const device float4 *b [[buffer(1)]],
    constant uint4 &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint n_rows = p.x;
    const uint cols4 = p.y >> 2;
    const uint c = gid.x;
    const uint row = gid.y;
    if (row >= n_rows || c >= cols4) return;
    y[ulong(row) * cols4 + c] += b[c];
}

// In-place exact GELU (erf): x[i] = 0.5 * x * (1 + erf(x * M_SQRT1_2_F)).
// params: [count, 0, 0, 0] (count % 4 == 0).
// Grid: (ceil((count/4)/256), 1, 1), threads: (256, 1, 1).
kernel void vit_gelu_erf(
    device float4 *x [[buffer(0)]],
    constant uint4 &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    const uint n4 = p.x >> 2;
    if (gid >= n4) return;
    const float inv_sqrt2 = 0.70710678118654752440f;
    float4 v = x[gid];
    v.x = 0.5f * v.x * (1.0f + vit_erf_approx(v.x * inv_sqrt2));
    v.y = 0.5f * v.y * (1.0f + vit_erf_approx(v.y * inv_sqrt2));
    v.z = 0.5f * v.z * (1.0f + vit_erf_approx(v.z * inv_sqrt2));
    v.w = 0.5f * v.w * (1.0f + vit_erf_approx(v.w * inv_sqrt2));
    x[gid] = v;
}

// In-place 2D RoPE on q or k [n_tok, n_heads, head_dim] (head_dim=96, half=48, rope_base=10000).
// First half dims [0..47] use pos_w[tok] with inv_freq[0..23]; second half [48..95] use pos_h[tok] with inv_freq[0..23].
// params: [n_tok, n_heads, head_dim, 0]
// Grid: (ceil((n_heads * head_dim / 2) / 64), n_tok, 1), threads: (64, 1, 1).
kernel void vit_rope_2d(
    device float *x [[buffer(0)]],
    const device float *inv_freq [[buffer(1)]],
    const device uint *pos_w [[buffer(2)]],
    const device uint *pos_h [[buffer(3)]],
    constant uint4 &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint n_tok = p.x;
    const uint n_heads = p.y;
    const uint head_dim = p.z;
    const uint half_pairs = head_dim >> 2; // 24 pairs per spatial axis
    const uint pairs_per_head = head_dim >> 1; // 48 pairs per head
    const uint total_pairs = n_heads * pairs_per_head;
    const uint idx = gid.x;
    const uint tok = gid.y;
    if (tok >= n_tok || idx >= total_pairs) return;

    const uint h = idx / pairs_per_head;
    const uint pair = idx % pairs_per_head;
    const bool is_h = pair >= half_pairs;
    const uint freq_idx = is_h ? (pair - half_pairs) : pair;
    const float pos_val = float(is_h ? pos_h[tok] : pos_w[tok]);
    const float angle = pos_val * inv_freq[freq_idx];
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);

    const ulong base = (ulong(tok) * n_heads + h) * head_dim + pair * 2;
    const float x0 = x[base];
    const float x1 = x[base + 1];
    x[base]     = x0 * c - x1 * s;
    x[base + 1] = x0 * s + x1 * c;
}

// ViT bidirectional FlashAttention for head_dim=96, n_heads=16 (4 simdgroups x 32 lanes = 128 threads).
// Each lane holds 3 elements of head_dim=96: d = lane, lane+32, lane+64.
// params: [n_tok, n_heads, scale_bits, use_window]
// Grid: (n_heads, n_tok, 1), threads: (128, 1, 1).
kernel void vit_attn_d96(
    const device float *q [[buffer(0)]],
    const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]],
    const device uint *win_start [[buffer(3)]],
    const device uint *win_end [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant uint4 &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint D = 96;
    constexpr uint SG = 4;
    const uint n_tok = p.x;
    const uint n_heads = p.y;
    const float scale = as_type<float>(p.z);
    const uint use_win = p.w;
    const uint h = tg.x;
    const uint qi = tg.y;
    if (h >= n_heads || qi >= n_tok) return;

    const uint j0 = use_win != 0 ? win_start[qi] : 0u;
    const uint j1 = use_win != 0 ? win_end[qi] : n_tok;
    const ulong tok_stride = ulong(n_heads) * D;
    const ulong q_off = ulong(qi) * tok_stride + ulong(h) * D;

    const float q0 = q[q_off + lane] * scale;
    const float q1 = q[q_off + lane + 32] * scale;
    const float q2 = q[q_off + lane + 64] * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float m = -FLT_MAX;
    float z = 0.0f;

    const ulong h_off = ulong(h) * D;
    for (uint j = j0 + sg; j < j1; j += SG) {
        const ulong kv_off = ulong(j) * tok_stride + h_off;
        float dot = q0 * k[kv_off + lane] + q1 * k[kv_off + lane + 32] + q2 * k[kv_off + lane + 64];
        const float s = simd_sum(dot);
        if (s > m) {
            const float f = z > 0.0f ? precise::exp(m - s) : 0.0f;
            z *= f;
            a0 *= f; a1 *= f; a2 *= f;
            m = s;
        }
        const float w = precise::exp(s - m);
        z += w;
        a0 += w * v[kv_off + lane];
        a1 += w * v[kv_off + lane + 32];
        a2 += w * v[kv_off + lane + 64];
    }

    threadgroup float sm_o[SG * D];
    threadgroup float2 sm_mz[SG];
    sm_o[sg * D + lane]      = a0;
    sm_o[sg * D + lane + 32] = a1;
    sm_o[sg * D + lane + 64] = a2;
    if (lane == 0) sm_mz[sg] = float2(m, z);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < D) {
        float top = -FLT_MAX;
        for (uint s = 0; s < SG; s++) {
            if (sm_mz[s].y > 0.0f) top = max(top, sm_mz[s].x);
        }
        float val = 0.0f;
        float zz = 0.0f;
        for (uint s = 0; s < SG; s++) {
            if (sm_mz[s].y > 0.0f) {
                const float f = precise::exp(sm_mz[s].x - top);
                val += f * sm_o[s * D + tid];
                zz += f * sm_mz[s].y;
            }
        }
        out[q_off + tid] = zz > 0.0f ? (val / zz) : 0.0f;
    }
}

// Fused inv_perm + 2x2 pixel-shuffle downsample:
// out[o, c * 4 + s] = x[inv_perm[ds_perm[o * 4 + s]], c]
// params: [n_out, n_embd, ds2 (4), 0]
// Grid: (ceil(n_embd / 64), n_out, 1), threads: (64, 1, 1).
kernel void vit_pixel_shuffle(
    const device float *x [[buffer(0)]],
    const device uint *inv_perm [[buffer(1)]],
    const device uint *ds_perm [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint4 &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint n_out = p.x;
    const uint n_embd = p.y;
    const uint ds2 = p.z;
    const uint c = gid.x;
    const uint o = gid.y;
    if (o >= n_out || c >= n_embd) return;
    const ulong out_base = ulong(o) * (ulong(n_embd) * ds2) + ulong(c) * ds2;
    for (uint s = 0; s < ds2; s++) {
        const uint orig_idx = ds_perm[o * ds2 + s];
        const uint sp_idx = inv_perm[orig_idx];
        out[out_base + s] = x[ulong(sp_idx) * n_embd + c];
    }
}
