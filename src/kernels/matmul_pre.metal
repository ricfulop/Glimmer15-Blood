// Quantized prefill matmul + shared decode_8 dequantizers for all 17 GGML weight formats
// (F32, F16, BF16, Q4_0, Q4_1, Q8_0, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S).
//
// 64x64 output tiles (PRE_R=64, PRE_O=64, PRE_K=32, 256 threads / 8 simdgroups) with simdgroup_matrix FP32.
// Every quant struct provides `decode_8(row, k, part, vals)` (where k % 32 == 0, part in 0..3)
// so prefill, decode r1, decode r8, and decode r16 share one verified dequantization implementation.

constant uint PRE_R = 64;
constant uint PRE_O = 64;
constant uint PRE_K = 32;
constant uint PRE_KS = 36;
constant uint PRE_OS = 68;
constant uint PRE_THREADS = 256;

static inline float pre_half(const device uchar *p) { return float(*(const device half *)p); }
static inline uint pre_u32(const device uchar *p) { return as_type<uint>(ushort2(*(const device packed_ushort2 *)p)); }
static inline ushort pre_u16(const device uchar *p) { return *(const device ushort *)p; }

static inline void get_scale_min_k4(uint j, const device uchar *q, thread uint &d, thread uint &m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

struct PreF32 {
    static constexpr constant uint BLK_K = 32;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device float *p = (const device float *)row + k + 8 * part;
        for (uint i = 0; i < 8; i++) out[i] = p[i];
    }
};

struct PreF16 {
    static constexpr constant uint BLK_K = 32;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device half *p = (const device half *)row + k + 8 * part;
        for (uint i = 0; i < 8; i++) out[i] = float(p[i]);
    }
};

struct PreBF16 {
    static constexpr constant uint BLK_K = 32;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device ushort *p = (const device ushort *)row + k + 8 * part;
        for (uint i = 0; i < 8; i++) out[i] = as_type<float>(uint(p[i]) << 16);
    }
};

struct PreQ4_0 {
    static constexpr constant uint BLK_K = 32;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 32) * 18;
        const float d = pre_half(b);
        const uint shift = 4 * (part / 2);
        const uint qoff = 2 + 8 * (part & 1);
        const uint q0 = pre_u32(b + qoff), q1 = pre_u32(b + qoff + 4);
        const float4 v0 = (float4(as_type<uchar4>((q0 >> shift) & 0x0F0F0F0Fu)) - 8.0f) * d;
        const float4 v1 = (float4(as_type<uchar4>((q1 >> shift) & 0x0F0F0F0Fu)) - 8.0f) * d;
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
    }
};

struct PreQ4_1 {
    static constexpr constant uint BLK_K = 32;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 32) * 20;
        const float d = pre_half(b), m = pre_half(b + 2);
        const uint shift = 4 * (part / 2);
        const uint qoff = 4 + 8 * (part & 1);
        const uint q0 = pre_u32(b + qoff), q1 = pre_u32(b + qoff + 4);
        const float4 v0 = float4(as_type<uchar4>((q0 >> shift) & 0x0F0F0F0Fu)) * d + m;
        const float4 v1 = float4(as_type<uchar4>((q1 >> shift) & 0x0F0F0F0Fu)) * d + m;
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
    }
};

struct PreQ8_0 {
    static constexpr constant uint BLK_K = 32;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 32) * 34;
        const float d = pre_half(b);
        const device char *q = (const device char *)(b + 2 + 8 * part);
        for (uint i = 0; i < 8; i++) out[i] = float(q[i]) * d;
    }
};

struct PreIQ4_NL {
    static constexpr constant uint BLK_K = 32;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 32) * 18;
        const float d = pre_half(b);
        const uint shift = 4 * (part / 2);
        const device uchar *q = b + 2 + 8 * (part & 1);
        for (uint i = 0; i < 8; i++) out[i] = float(kvalues_iq4nl[(q[i] >> shift) & 0xFu]) * d;
    }
};

struct PreQ2_K {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 84;
        const uint kb = k % 256, half_idx = kb / 128, j = (kb % 128) / 32;
        const uint shift = 2 * j;
        const uint is = half_idx * 8 + 2 * j + (part / 2);
        const uchar sc = b[is];
        const float dl = pre_half(b + 80) * float(sc & 0xFu);
        const float ml = pre_half(b + 82) * float(sc >> 4);
        const device uchar *q = b + 16 + half_idx * 32 + 8 * part;
        for (uint i = 0; i < 8; i++) out[i] = dl * float((q[i] >> shift) & 3u) - ml;
    }
};

struct PreQ3_K {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 110;
        const uint kb = k % 256, half_idx = kb / 128, j = (kb % 128) / 32;
        const uint shift = 2 * j;
        const uchar m_bit = uchar(1u << (half_idx * 4 + j));
        const uint is = half_idx * 8 + 2 * j + (part / 2);
        const uint a0 = pre_u32(b + 96), a1 = pre_u32(b + 100), a2 = pre_u32(b + 104);
        const uint km1 = 0x03030303u, km2 = 0x0F0F0F0Fu;
        uint sc_w;
        if (is < 4)       sc_w = (a0 & km2) | (((a2 >> 0) & km1) << 4);
        else if (is < 8)  sc_w = (a1 & km2) | (((a2 >> 2) & km1) << 4);
        else if (is < 12) sc_w = ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4);
        else              sc_w = ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4);
        const int sc_i = int((sc_w >> (8 * (is & 3u))) & 0xFFu) - 32;
        const float dl = pre_half(b + 108) * float(sc_i);
        const device uchar *q = b + 32 + half_idx * 32 + 8 * part;
        const device uchar *hm = b + 8 * part;
        for (uint i = 0; i < 8; i++) {
            const int v = int((q[i] >> shift) & 3u) - ((hm[i] & m_bit) ? 0 : 4);
            out[i] = dl * float(v);
        }
    }
};

struct PreQ4_K {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 144;
        const uint kb = k % 256, grp = kb / 64, sub = (kb % 64) / 32;
        uint s_u, m_u;
        get_scale_min_k4(grp * 2 + sub, b + 4, s_u, m_u);
        const float dl = pre_half(b) * float(s_u);
        const float ml = pre_half(b + 2) * float(m_u);
        const uint shift = 4 * sub;
        const uint q0 = pre_u32(b + 16 + grp * 32 + 8 * part);
        const uint q1 = pre_u32(b + 16 + grp * 32 + 8 * part + 4);
        const float4 v0 = float4(as_type<uchar4>((q0 >> shift) & 0x0F0F0F0Fu)) * dl - ml;
        const float4 v1 = float4(as_type<uchar4>((q1 >> shift) & 0x0F0F0F0Fu)) * dl - ml;
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
    }
};

struct PreQ5_K {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 176;
        const uint kb = k % 256, grp = kb / 64, sub = (kb % 64) / 32;
        const uint is = grp * 2 + sub;
        uint s_u, m_u;
        get_scale_min_k4(is, b + 4, s_u, m_u);
        const float dl = pre_half(b) * float(s_u);
        const float ml = pre_half(b + 2) * float(m_u);
        const uint shift = 4 * sub;
        const uchar bit = uchar(1u << is);
        const device uchar *q = b + 48 + grp * 32 + 8 * part;
        const device uchar *qh = b + 16 + 8 * part;
        for (uint i = 0; i < 8; i++) {
            const uint v = ((q[i] >> shift) & 0xFu) + ((qh[i] & bit) ? 16u : 0u);
            out[i] = dl * float(v) - ml;
        }
    }
};

struct PreQ6_K {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 210;
        const uint kb = k % 256, h = kb / 128, s = (kb % 128) / 32;
        const device uchar *lo = b + 64 * h + 32 * (s & 1);
        const device uchar *hi = b + 128 + 32 * h;
        const uint lshift = 4 * (s / 2), hshift = 2 * s;
        const device char *sc = (const device char *)(b + 192 + 8 * h + 2 * s);
        const uint j0 = 8 * part;
        const float d = pre_half(b + 208) * float(sc[j0 / 16]);
        const uint l0 = pre_u32(lo + j0), l1 = pre_u32(lo + j0 + 4);
        const uint h0 = pre_u32(hi + j0), h1 = pre_u32(hi + j0 + 4);
        const uint c0 = ((l0 >> lshift) & 0x0F0F0F0Fu) | (((h0 >> hshift) & 0x03030303u) << 4);
        const uint c1 = ((l1 >> lshift) & 0x0F0F0F0Fu) | (((h1 >> hshift) & 0x03030303u) << 4);
        const float4 v0 = (float4(as_type<uchar4>(c0)) - 32.0f) * d;
        const float4 v1 = (float4(as_type<uchar4>(c1)) - 32.0f) * d;
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
    }
};

struct PreIQ3_XXS {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 98;
        const uint ib32 = (k % 256) / 32;
        const uint aux32 = pre_u32(b + 66 + 4 * ib32);
        const float db = pre_half(b) * (0.5f + float(aux32 >> 28)) * 0.5f;
        const uchar signs = ksigns_iq2xs[(aux32 >> (7 * part)) & 127u];
        const uchar4 c1 = as_type<uchar4>(iq3xxs_grid[b[2 + ib32 * 8 + 2 * part + 0]]);
        const uchar4 c2 = as_type<uchar4>(iq3xxs_grid[b[2 + ib32 * 8 + 2 * part + 1]]);
        out[0] = db * float(c1.x) * ((signs & kmask_iq2xs[0]) ? -1.0f : 1.0f);
        out[1] = db * float(c1.y) * ((signs & kmask_iq2xs[1]) ? -1.0f : 1.0f);
        out[2] = db * float(c1.z) * ((signs & kmask_iq2xs[2]) ? -1.0f : 1.0f);
        out[3] = db * float(c1.w) * ((signs & kmask_iq2xs[3]) ? -1.0f : 1.0f);
        out[4] = db * float(c2.x) * ((signs & kmask_iq2xs[4]) ? -1.0f : 1.0f);
        out[5] = db * float(c2.y) * ((signs & kmask_iq2xs[5]) ? -1.0f : 1.0f);
        out[6] = db * float(c2.z) * ((signs & kmask_iq2xs[6]) ? -1.0f : 1.0f);
        out[7] = db * float(c2.w) * ((signs & kmask_iq2xs[7]) ? -1.0f : 1.0f);
    }
};

struct PreIQ3_S {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 110;
        const uint ib32 = (k % 256) / 32;
        const uint sc_nib = ((ib32 & 1u) == 0u) ? (b[106 + ib32 / 2] & 0xFu) : (b[106 + ib32 / 2] >> 4);
        const float db = pre_half(b) * float(1u + 2u * sc_nib);
        const uint qhi = uint(b[66 + ib32]);
        const uint idx1 = uint(b[2 + ib32 * 8 + 2 * part + 0]) | ((qhi << (8 - 2 * part)) & 256u);
        const uint idx2 = uint(b[2 + ib32 * 8 + 2 * part + 1]) | ((qhi << (7 - 2 * part)) & 256u);
        const uchar signs = b[74 + ib32 * 4 + part];
        const uchar4 c1 = as_type<uchar4>(iq3s_grid[idx1]);
        const uchar4 c2 = as_type<uchar4>(iq3s_grid[idx2]);
        out[0] = db * float(c1.x) * ((signs & kmask_iq2xs[0]) ? -1.0f : 1.0f);
        out[1] = db * float(c1.y) * ((signs & kmask_iq2xs[1]) ? -1.0f : 1.0f);
        out[2] = db * float(c1.z) * ((signs & kmask_iq2xs[2]) ? -1.0f : 1.0f);
        out[3] = db * float(c1.w) * ((signs & kmask_iq2xs[3]) ? -1.0f : 1.0f);
        out[4] = db * float(c2.x) * ((signs & kmask_iq2xs[4]) ? -1.0f : 1.0f);
        out[5] = db * float(c2.y) * ((signs & kmask_iq2xs[5]) ? -1.0f : 1.0f);
        out[6] = db * float(c2.z) * ((signs & kmask_iq2xs[6]) ? -1.0f : 1.0f);
        out[7] = db * float(c2.w) * ((signs & kmask_iq2xs[7]) ? -1.0f : 1.0f);
    }
};

struct PreIQ2_XXS {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 66;
        const uint ib32 = (k % 256) / 32;
        const uint aux1 = pre_u32(b + 2 + ib32 * 8 + 4);
        const float dl = pre_half(b) * (0.5f + float(aux1 >> 28)) * 0.25f;
        const ulong gv = iq2xxs_grid[b[2 + ib32 * 8 + part]];
        const uchar signs = ksigns_iq2xs[(aux1 >> (7 * part)) & 127u];
        const uchar4 c1 = as_type<uchar4>(uint(gv));
        const uchar4 c2 = as_type<uchar4>(uint(gv >> 32));
        out[0] = dl * float(c1.x) * ((signs & kmask_iq2xs[0]) ? -1.0f : 1.0f);
        out[1] = dl * float(c1.y) * ((signs & kmask_iq2xs[1]) ? -1.0f : 1.0f);
        out[2] = dl * float(c1.z) * ((signs & kmask_iq2xs[2]) ? -1.0f : 1.0f);
        out[3] = dl * float(c1.w) * ((signs & kmask_iq2xs[3]) ? -1.0f : 1.0f);
        out[4] = dl * float(c2.x) * ((signs & kmask_iq2xs[4]) ? -1.0f : 1.0f);
        out[5] = dl * float(c2.y) * ((signs & kmask_iq2xs[5]) ? -1.0f : 1.0f);
        out[6] = dl * float(c2.z) * ((signs & kmask_iq2xs[6]) ? -1.0f : 1.0f);
        out[7] = dl * float(c2.w) * ((signs & kmask_iq2xs[7]) ? -1.0f : 1.0f);
    }
};

struct PreIQ2_XS {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 74;
        const uint ib32 = (k % 256) / 32;
        const uint sc_nib = (part < 2u) ? (b[66 + ib32] & 0xFu) : (b[66 + ib32] >> 4);
        const float dl = pre_half(b) * (0.5f + float(sc_nib)) * 0.25f;
        const uint q16 = uint(pre_u16(b + 2 + ib32 * 8 + 2 * part));
        const ulong gv = iq2xs_grid[q16 & 511u];
        const uchar signs = ksigns_iq2xs[q16 >> 9];
        const uchar4 c1 = as_type<uchar4>(uint(gv));
        const uchar4 c2 = as_type<uchar4>(uint(gv >> 32));
        out[0] = dl * float(c1.x) * ((signs & kmask_iq2xs[0]) ? -1.0f : 1.0f);
        out[1] = dl * float(c1.y) * ((signs & kmask_iq2xs[1]) ? -1.0f : 1.0f);
        out[2] = dl * float(c1.z) * ((signs & kmask_iq2xs[2]) ? -1.0f : 1.0f);
        out[3] = dl * float(c1.w) * ((signs & kmask_iq2xs[3]) ? -1.0f : 1.0f);
        out[4] = dl * float(c2.x) * ((signs & kmask_iq2xs[4]) ? -1.0f : 1.0f);
        out[5] = dl * float(c2.y) * ((signs & kmask_iq2xs[5]) ? -1.0f : 1.0f);
        out[6] = dl * float(c2.z) * ((signs & kmask_iq2xs[6]) ? -1.0f : 1.0f);
        out[7] = dl * float(c2.w) * ((signs & kmask_iq2xs[7]) ? -1.0f : 1.0f);
    }
};

struct PreIQ2_S {
    static constexpr constant uint BLK_K = 256;
    static inline void decode_8(const device uchar *row, uint k, uint part, thread float out[8]) {
        const device uchar *b = row + ulong(k / 256) * 82;
        const uint ib32 = (k % 256) / 32;
        const uint sc_nib = (part < 2u) ? (b[74 + ib32] & 0xFu) : (b[74 + ib32] >> 4);
        const float dl = pre_half(b) * (0.5f + float(sc_nib)) * 0.25f;
        const uint qhi = uint(b[66 + ib32]);
        const uint idx = uint(b[2 + ib32 * 4 + part]) | ((qhi << (8 - 2 * part)) & 0x300u);
        const ulong gv = iq2s_grid[idx];
        const uchar signs = b[34 + ib32 * 4 + part];
        const uchar4 c1 = as_type<uchar4>(uint(gv));
        const uchar4 c2 = as_type<uchar4>(uint(gv >> 32));
        out[0] = dl * float(c1.x) * ((signs & kmask_iq2xs[0]) ? -1.0f : 1.0f);
        out[1] = dl * float(c1.y) * ((signs & kmask_iq2xs[1]) ? -1.0f : 1.0f);
        out[2] = dl * float(c1.z) * ((signs & kmask_iq2xs[2]) ? -1.0f : 1.0f);
        out[3] = dl * float(c1.w) * ((signs & kmask_iq2xs[3]) ? -1.0f : 1.0f);
        out[4] = dl * float(c2.x) * ((signs & kmask_iq2xs[4]) ? -1.0f : 1.0f);
        out[5] = dl * float(c2.y) * ((signs & kmask_iq2xs[5]) ? -1.0f : 1.0f);
        out[6] = dl * float(c2.z) * ((signs & kmask_iq2xs[6]) ? -1.0f : 1.0f);
        out[7] = dl * float(c2.w) * ((signs & kmask_iq2xs[7]) ? -1.0f : 1.0f);
    }
};

template <typename Q>
[[max_total_threads_per_threadgroup(PRE_THREADS)]]
kernel void mul_mm_pre(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct {
            float xs[PRE_R * PRE_KS];
            float ws[PRE_K * PRE_OS];
        } k;
        float out[PRE_R * PRE_O];
    } smem;

    const uint o0 = tg.x * PRE_O, r0 = tg.y * PRE_R;
    const uint wo = tid / 4, part = tid & 3;
    const bool w_ok = o0 + wo < p.n_out;
    const device uchar *wrow = w + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;
    const uint sr = 16 * (sg / 2), so = 32 * (sg & 1);

    simdgroup_float8x8 acc[2][4];
    for (uint a = 0; a < 2; a++)
        for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n_in; k += PRE_K) {
        for (uint e = tid; e < (PRE_R * PRE_K) / 4; e += PRE_THREADS) {
            const uint r = e / (PRE_K / 4), c = (e % (PRE_K / 4)) * 4;
            const float4 xv = (r0 + r < p.n_rows)
                ? float4(*(const device packed_float4 *)(x + ulong(r0 + r) * p.n_in + k + c))
                : float4(0.0f);
            threadgroup float *dst = smem.k.xs + r * PRE_KS + c;
            dst[0] = xv.x; dst[1] = xv.y; dst[2] = xv.z; dst[3] = xv.w;
        }
        const uint j0 = 8 * part;
        if (w_ok) {
            float vals[8];
            Q::decode_8(wrow, k, part, vals);
            for (uint i = 0; i < 8; i++) smem.k.ws[(j0 + i) * PRE_OS + wo] = vals[i];
        } else {
            for (uint i = 0; i < 8; i++) smem.k.ws[(j0 + i) * PRE_OS + wo] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < PRE_K; kk += 8) {
            simdgroup_float8x8 xa[2], wb[4];
            for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], smem.k.xs + (sr + 8 * a) * PRE_KS + kk, PRE_KS);
            for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], smem.k.ws + kk * PRE_OS + so + 8 * c, PRE_OS);
            for (uint a = 0; a < 2; a++)
                for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint a = 0; a < 2; a++)
        for (uint c = 0; c < 4; c++)
            simdgroup_store(acc[a][c], smem.out + (sr + 8 * a) * PRE_O + so + 8 * c, PRE_O);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < PRE_R * PRE_O; e += PRE_THREADS) {
        const uint r = e / PRE_O, c = e % PRE_O;
        if (r0 + r < p.n_rows && o0 + c < p.n_out) y[ulong(r0 + r) * p.n_out + o0 + c] = smem.out[e];
    }
}

#define MM_PRE(NAME, Q)                                                                         \
    template [[host_name("mul_mm_pre_" NAME)]] kernel void mul_mm_pre<Q>(                       \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint2, uint, uint);
MM_PRE("f32", PreF32)
MM_PRE("f16", PreF16)
MM_PRE("bf16", PreBF16)
MM_PRE("q4_0", PreQ4_0)
MM_PRE("q4_1", PreQ4_1)
MM_PRE("q8_0", PreQ8_0)
MM_PRE("iq4_nl", PreIQ4_NL)
MM_PRE("q2_K", PreQ2_K)
MM_PRE("q3_K", PreQ3_K)
MM_PRE("q4_K", PreQ4_K)
MM_PRE("q5_K", PreQ5_K)
MM_PRE("q6_K", PreQ6_K)
MM_PRE("iq2_xxs", PreIQ2_XXS)
MM_PRE("iq2_xs", PreIQ2_XS)
MM_PRE("iq3_xxs", PreIQ3_XXS)
MM_PRE("iq3_s", PreIQ3_S)
MM_PRE("iq2_s", PreIQ2_S)
#undef MM_PRE

// Metal 4 / Apple M5+ Neural Accelerator (NAX) SLC-striped quantized prefill & ViT GEMM:
// Dequantizes each weight stripe ONCE via shared Q::decode_8 into an L2/SLC-resident FP16 buffer,
// then dispatches hardware-pipelined mpp::tensor_ops::matmul2d (64x64, 4 SGs, 0 B SMEM, ~60 TFLOP/s).
// Gated on Apple10+ (M5, M6, ...); M1-M4 automatically use Metal 3.2 simdgroup_matrix above.
#if defined(HAS_METAL4_NAX)
kernel void cast_f32_to_f16(
    const device float4 *x [[buffer(0)]],
    device half4 *xh [[buffer(1)]],
    constant uint &n4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n4) xh[gid] = half4(x[gid]);
}

template <typename Q>
kernel void dequant_f16_stripe(
    const device uchar *w [[buffer(0)]],
    device half *wf16 [[buffer(1)]],
    constant NaxParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint k8 = gid.x;
    const uint lr = gid.y;
    const uint row = p.out_off + lr;
    if (lr >= p.n_stripe || row >= p.n_out || (k8 << 3) >= p.n_in) return;
    const uint k = (k8 >> 2) << 5;
    const uint part = k8 & 3u;
    float vals[8];
    Q::decode_8(w + ulong(row) * p.row_bytes, k, part, vals);
    device half4 *dst = (device half4 *)(wf16 + ulong(lr) * p.n_in + k + (part << 3));
    dst[0] = half4(vals[0], vals[1], vals[2], vals[3]);
    dst[1] = half4(vals[4], vals[5], vals[6], vals[7]);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void nax_mm_f16_64x64(
    const device half *X [[buffer(0)]],
    const device half *W [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant NaxParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half *>(X), dextents<int32_t, 2>(int(p.n_in), int(p.n_rows)));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half *>(W), dextents<int32_t, 2>(int(p.n_in), int(p.n_stripe)));
    auto tY = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(p.n_out), int(p.n_rows)));
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sX = tX.slice(0, int(tg.y * 64u));
    auto sW = tW.slice(0, int(tg.x * 64u));
    auto sY = tY.slice(int(p.out_off + tg.x * 64u), int(tg.y * 64u));
    op.run(sX, sW, sY);
}

#define DEQ_F16(NAME, Q)                                                                        \
    template [[host_name("dequant_f16_" NAME)]] kernel void dequant_f16_stripe<Q>(              \
        const device uchar *, device half *, constant NaxParams &, uint2);
DEQ_F16("f32", PreF32)
DEQ_F16("f16", PreF16)
DEQ_F16("bf16", PreBF16)
DEQ_F16("q4_0", PreQ4_0)
DEQ_F16("q4_1", PreQ4_1)
DEQ_F16("q8_0", PreQ8_0)
DEQ_F16("iq4_nl", PreIQ4_NL)
DEQ_F16("q2_K", PreQ2_K)
DEQ_F16("q3_K", PreQ3_K)
DEQ_F16("q4_K", PreQ4_K)
DEQ_F16("q5_K", PreQ5_K)
DEQ_F16("q6_K", PreQ6_K)
DEQ_F16("iq2_xxs", PreIQ2_XXS)
DEQ_F16("iq2_xs", PreIQ2_XS)
DEQ_F16("iq3_xxs", PreIQ3_XXS)
DEQ_F16("iq3_s", PreIQ3_S)
DEQ_F16("iq2_s", PreIQ2_S)
#undef DEQ_F16
#endif
