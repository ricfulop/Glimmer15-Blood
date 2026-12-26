// Shared-prefix attention:
// - attn_prefix_fp16 (SWA FP16 ring buffer, active window [swa_p0 .. prefix_len-1], per-agent pos masking)
// - attn_prefix_q4   (Global asymmetric INT4 q4_gs32_zpf16 KV cache, on-the-fly dequant into TG half tiles)
// - attn_merge       (exact log-sum-exp reduction across prefix parts + tail part)
//
// Supports arbitrary GQA ratios R (including Glimmer 1.5's 32:2 -> R=16) by tiling RQ=4 query heads
// per threadgroup along grid.y (grid.y = kv_heads * (R / RQ)), keeping SMEM <= 26 KB for zero spills.

constant uint ATTN_TILE = 8;
constant uint ATTN_SIMD = 32;
constant uint KV_Q4_BLK_BYTES = 20; // 32 dims: half d (2B), half m (2B), uchar qs[16]

// Dequantizes one token's Q4 KV head (D dims, D/32 blocks) into `dst[0..D-1]` using 32 lanes of a simdgroup.
template <uint D>
static inline void kv_q4_dequant_tok(const device uchar *src_tok, threadgroup half *dst, uint lane) {
    constexpr uint N_GRP = D / 32;
    for (uint grp = 0; grp < N_GRP; grp++) {
        const device uchar *b = src_tok + grp * KV_Q4_BLK_BYTES;
        const float d = float(*(const device half *)(b + 0));
        const float m = float(*(const device half *)(b + 2));
        const uchar qbyte = b[4 + (lane & 15u)];
        const uint q = (lane < 16u) ? (qbyte & 0xFu) : (qbyte >> 4);
        dst[grp * 32 + lane] = half(d * float(q) + m);
    }
}

// Dequantizes one single element `d` of a Q4 KV head (for streaming / scalar tail paths).
static inline float kv_q4_elem(const device uchar *src_tok, uint d) {
    const uint grp = d >> 5;
    const uint r = d & 31u;
    const device uchar *b = src_tok + grp * KV_Q4_BLK_BYTES;
    const float sc = float(*(const device half *)(b + 0));
    const float mn = float(*(const device half *)(b + 2));
    const uchar qbyte = b[4 + (r & 15u)];
    const uint q = (r < 16u) ? (qbyte & 0xFu) : (qbyte >> 4);
    return sc * float(q) + mn;
}

// Scores N tiles of tokens from a contiguous half tile buffer (stride D):
// s[MT*8, N*8] = q * transpose(k).
template <uint MT, uint D, uint N, typename QPtr>
static inline void attn_score_half(const device half *k, QPtr q, uint tile_step, uint row_step,
                                   threadgroup float *s, uint block) {
    simdgroup_float8x8 acc[MT][N];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < N; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint d = 0; d < D; d += ATTN_TILE) {
        simdgroup_half8x8 kt[N];
        for (uint j = 0; j < N; j++) simdgroup_load(kt[j], k + ulong(j) * ATTN_TILE * D + d, D, ulong2(0), true);
        for (uint i = 0; i < MT; i++) {
            simdgroup_float8x8 qt;
            simdgroup_load(qt, q + i * tile_step + d, row_step);
            for (uint j = 0; j < N; j++) simdgroup_multiply_accumulate(acc[i][j], qt, kt[j], acc[i][j]);
        }
    }
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < N; j++)
            simdgroup_store(acc[i][j], s + i * ATTN_TILE * block + j * ATTN_TILE, block);
}

// Same as attn_score_half, reading a single 8-token tile from threadgroup half memory.
template <uint MT, uint D, typename QPtr>
static inline void attn_score_tg1(const threadgroup half *kt_smem, QPtr q, uint tile_step, uint row_step,
                                  threadgroup float *s, uint block) {
    simdgroup_float8x8 acc[MT];
    for (uint i = 0; i < MT; i++) acc[i] = simdgroup_float8x8(0.0f);
    for (uint d = 0; d < D; d += ATTN_TILE) {
        simdgroup_half8x8 kt;
        simdgroup_load(kt, kt_smem + d, D, ulong2(0), true);
        for (uint i = 0; i < MT; i++) {
            simdgroup_float8x8 qt;
            simdgroup_load(qt, q + i * tile_step + d, row_step);
            simdgroup_multiply_accumulate(acc[i], qt, kt, acc[i]);
        }
    }
    for (uint i = 0; i < MT; i++)
        simdgroup_store(acc[i], s + i * ATTN_TILE * block, block);
}

// SWA shared-prefix attention over FP16 ring buffer.
// Grid: (x = B==16 ? 2 : 1, y = kv_heads * (R / RQ), z = n_prefix_parts).
// Active prefix range starts at p.pos0 (= max(0, prefix_len - swa_win)); chunk z covers
// tokens [p.pos0 + z*FC_CHUNK .. min(prefix_len, p.pos0 + (z+1)*FC_CHUNK) - 1].
// Each token `tok` is read from ring slot `tok % p.prefix_cap`, and masked by `tok + p.swa_win > pos[agent]`.
template <uint B, uint RQ, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefix_swa_fp16(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    const device uint *pos [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint M = B * RQ;
    constexpr uint MT = (M + ATTN_TILE - 1) / ATTN_TILE;
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;
    constexpr uint SG = D / ATTN_SIMD;
    constexpr uint BLOCK = SG * ATTN_SIMD;
    constexpr bool DIRECT = B == ATTN_TILE;

    threadgroup float s[MT * ATTN_TILE * BLOCK];
    threadgroup float rescale[MT * ATTN_TILE * ATTN_TILE];
    threadgroup float sg_top[SG][M], sg_m[SG][M], sg_z[SG][M];
    threadgroup float pad[DIRECT ? 1 : MT * ATTN_TILE * D];
    threadgroup half kv_tile[SG][ATTN_TILE * D]; // 8 KB total for ring-safe tile loads

    const uint R = FC_HEADS / FC_KV_HEADS;
    const uint chunks_per_kv = R / RQ;
    const uint g = tg.y / chunks_per_kv;
    const uint h_sub = (tg.y % chunks_per_kv) * RQ;
    const uint start = p.pos0 + tg.z * FC_CHUNK;
    const uint n = start < p.prefix_len ? min(FC_CHUNK, p.prefix_len - start) : 0;
    const uint agent_step = FC_HEADS * D;
    const uint a0 = tg.x * B;
    const uint h0 = g * R + h_sub;

    q += (ulong(a0) * FC_HEADS + h0) * D;
    part_o += ((ulong(tg.z) * FC_ROWS + a0) * FC_HEADS + h0) * D;
    part_ms += (ulong(tg.z) * FC_ROWS + a0) * FC_HEADS + h0;
    #define SWA_ROW(r) (((r) % B) * FC_HEADS + (r) / B)

    if (n == 0) {
        for (uint i = tid; i < M * D; i += D) part_o[SWA_ROW(i / D) * D + i % D] = 0.0f;
        if (tid < M) part_ms[SWA_ROW(tid)] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }

    k += ulong(g) * p.prefix_cap * D;
    v += ulong(g) * p.prefix_cap * D;

    if (!DIRECT) {
        for (uint i = tid; i < MT * ATTN_TILE * D; i += D) {
            uint r = i / D, c = i % D;
            pad[i] = r < M ? q[SWA_ROW(r) * D + c] : 0.0f;
        }
    }
    for (uint i = tid; i < MT * ATTN_TILE * ATTN_TILE; i += D) rescale[i] = 0.0f;
    if (lane < M) {
        sg_m[sg][lane] = -FLT_MAX;
        sg_z[sg][lane] = 0.0f;
    }
    simdgroup_float8x8 o[MT][WT];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < WT; j++) o[i][j] = simdgroup_float8x8(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Precompute SWA min valid token for each agent in this tile.
    uint min_tok[B];
    for (uint b = 0; b < B; b++) {
        uint qp = pos[a0 + b];
        min_tok[b] = (p.swa_win > 0 && qp + 1 > p.swa_win) ? (qp + 1 - p.swa_win) : 0u;
    }

    const uint last = (n - 1) / BLOCK * BLOCK;
    const uint odd = n % ATTN_TILE;
    const uint odd_at = n - odd - last;

    for (uint t0 = 0; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, n - t0);
        const uint tiles = used / ATTN_TILE;

        // 1. Scores: each simdgroup scores up to WT=4 tiles of 8 tokens, gathering from ring buffer.
        const uint first = sg * WT;
        threadgroup float *own = s + sg * ATTN_SIMD;
        for (uint t = 0; t < WT; t++) {
            const uint tile_idx = first + t;
            if (tile_idx < tiles) {
                for (uint tk = 0; tk < ATTN_TILE; tk++) {
                    const uint slot = (start + t0 + tile_idx * ATTN_TILE + tk) % p.prefix_cap;
                    for (uint d = lane; d < D; d += ATTN_SIMD) {
                        kv_tile[sg][tk * D + d] = k[ulong(slot) * D + d];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (DIRECT) attn_score_tg1<MT, D>(kv_tile[sg], q, D, agent_step, own + t * ATTN_TILE, BLOCK);
                else attn_score_tg1<MT, D>(kv_tile[sg], (const threadgroup float *)pad, ATTN_TILE * D, D, own + t * ATTN_TILE, BLOCK);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (t0 == last && odd > 0) {
            for (uint r = sg; r < M; r += SG) {
                for (uint t = 0; t < odd; t++) {
                    const uint slot = (start + last + odd_at + t) % p.prefix_cap;
                    float x = 0.0f;
                    for (uint d = lane; d < D; d += ATTN_SIMD)
                        x += q[SWA_ROW(r) * D + d] * float(k[ulong(slot) * D + d]);
                    x = simd_sum(x);
                    if (lane == 0) s[r * BLOCK + odd_at + t] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint tok_abs = start + t0 + sg * ATTN_SIMD + lane;
        const bool in_blk = sg * ATTN_SIMD + lane < used;
        for (uint r = 0; r < M; r++) {
            const bool valid = in_blk && (tok_abs >= min_tok[r % B]);
            const float top = simd_max(valid ? own[r * BLOCK + lane] * p.scale : -FLT_MAX);
            if (lane == 0) sg_top[sg][r] = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Running max & weights.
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
            const bool valid = in_blk && (tok_abs >= min_tok[r % B]);
            const float mr = sg_m[sg][r];
            const float w = (valid && mr > -FLT_MAX * 0.5f) ? precise::exp(own[r * BLOCK + lane] * p.scale - mr) : 0.0f;
            own[r * BLOCK + lane] = w;
            const float sum = simd_sum(w);
            if (lane == 0) sg_z[sg][r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale & accumulate W * V (gathering V from ring buffer).
        if (t0 > 0) {
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 f;
                simdgroup_load(f, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
                for (uint j = 0; j < WT; j++) simdgroup_multiply(o[i][j], f, o[i][j]);
            }
        }
        for (uint t = 0; t < tiles; t++) {
            // Load this simdgroup's 32 columns of 8 V tokens from ring slots into kv_tile[sg].
            const uint c0 = sg * ATTN_SIMD;
            for (uint tk = 0; tk < ATTN_TILE; tk++) {
                const uint slot = (start + t0 + t * ATTN_TILE + tk) % p.prefix_cap;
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

    for (uint i = 0; i < MT; i++) {
        for (uint j = 0; j < WT; j++) {
            const uint c = sg * ATTN_SIMD + j * ATTN_TILE;
            if (DIRECT) simdgroup_store(o[i][j], part_o + i * D + c, agent_step);
            else simdgroup_store(o[i][j], pad + i * ATTN_TILE * D + c, D);
        }
    }
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!DIRECT || odd > 0) {
        const uint c = sg * ATTN_SIMD + lane;
        for (uint r = 0; r < M; r++) {
            const uint at = SWA_ROW(r) * D + c;
            float x = DIRECT ? part_o[at] : pad[r * D + c];
            for (uint t = 0; t < odd; t++) {
                const uint slot = (start + last + odd_at + t) % p.prefix_cap;
                x += s[r * BLOCK + odd_at + t] * float(v[ulong(slot) * D + c]);
            }
            part_o[at] = x;
        }
    }
    if (sg == 0 && lane < M) {
        float z = 0.0f;
        for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
        part_ms[SWA_ROW(lane)] = z > 0.0f ? float2(sg_m[0][lane], z) : float2(as_type<float>(0xFF800000u), 0.0f);
    }
    #undef SWA_ROW
}

// Global shared-prefix attention over asymmetric INT4 (q4_gs32_zpf16) KV cache!
// Dequantizes 8-token K and V tiles into threadgroup half memory on the fly, feeding simdgroup_matrix.
template <uint B, uint RQ, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefix_q4(
    const device float *q [[buffer(0)]],
    const device uchar *k [[buffer(1)]],
    const device uchar *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint M = B * RQ;
    constexpr uint MT = (M + ATTN_TILE - 1) / ATTN_TILE;
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;
    constexpr uint SG = D / ATTN_SIMD;
    constexpr uint BLOCK = SG * ATTN_SIMD;
    constexpr bool DIRECT = B == ATTN_TILE;
    constexpr uint TOK_BYTES = (D / 32) * KV_Q4_BLK_BYTES;

    threadgroup float s[MT * ATTN_TILE * BLOCK];
    threadgroup float rescale[MT * ATTN_TILE * ATTN_TILE];
    threadgroup float sg_top[SG][M], sg_m[SG][M], sg_z[SG][M];
    threadgroup float pad[DIRECT ? 1 : MT * ATTN_TILE * D];
    threadgroup half kv_tile[SG][ATTN_TILE * D]; // 8 KB total

    const uint R = FC_HEADS / FC_KV_HEADS;
    const uint chunks_per_kv = R / RQ;
    const uint g = tg.y / chunks_per_kv;
    const uint h_sub = (tg.y % chunks_per_kv) * RQ;
    const uint start = tg.z * FC_CHUNK;
    const uint n = start < p.prefix_len ? min(FC_CHUNK, p.prefix_len - start) : 0;
    const uint agent_step = FC_HEADS * D;
    const uint a0 = tg.x * B;
    const uint h0 = g * R + h_sub;

    q += (ulong(a0) * FC_HEADS + h0) * D;
    part_o += ((ulong(tg.z) * FC_ROWS + a0) * FC_HEADS + h0) * D;
    part_ms += (ulong(tg.z) * FC_ROWS + a0) * FC_HEADS + h0;
    #define G4_ROW(r) (((r) % B) * FC_HEADS + (r) / B)

    if (n == 0) {
        for (uint i = tid; i < M * D; i += D) part_o[G4_ROW(i / D) * D + i % D] = 0.0f;
        if (tid < M) part_ms[G4_ROW(tid)] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }

    k += (ulong(g) * p.prefix_cap + start) * TOK_BYTES;
    v += (ulong(g) * p.prefix_cap + start) * TOK_BYTES;

    if (!DIRECT) {
        for (uint i = tid; i < MT * ATTN_TILE * D; i += D) {
            uint r = i / D, c = i % D;
            pad[i] = r < M ? q[G4_ROW(r) * D + c] : 0.0f;
        }
    }
    for (uint i = tid; i < MT * ATTN_TILE * ATTN_TILE; i += D) rescale[i] = 0.0f;
    if (lane < M) {
        sg_m[sg][lane] = -FLT_MAX;
        sg_z[sg][lane] = 0.0f;
    }
    simdgroup_float8x8 o[MT][WT];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < WT; j++) o[i][j] = simdgroup_float8x8(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint last = (n - 1) / BLOCK * BLOCK;
    const uint odd = n % ATTN_TILE;
    const uint odd_at = n - odd - last;

    for (uint t0 = 0; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, n - t0);
        const uint tiles = used / ATTN_TILE;

        // 1. Dequantize K tiles & compute Q*K^T.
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
                if (DIRECT) attn_score_tg1<MT, D>(kv_tile[sg], q, D, agent_step, own + t * ATTN_TILE, BLOCK);
                else attn_score_tg1<MT, D>(kv_tile[sg], (const threadgroup float *)pad, ATTN_TILE * D, D, own + t * ATTN_TILE, BLOCK);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (t0 == last && odd > 0) {
            for (uint r = sg; r < M; r += SG) {
                for (uint t = 0; t < odd; t++) {
                    const device uchar *kt = k + ulong(last + odd_at + t) * TOK_BYTES;
                    float x = 0.0f;
                    for (uint d = lane; d < D; d += ATTN_SIMD)
                        x += q[G4_ROW(r) * D + d] * kv_q4_elem(kt, d);
                    x = simd_sum(x);
                    if (lane == 0) s[r * BLOCK + odd_at + t] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const bool valid = sg * ATTN_SIMD + lane < used;
        for (uint r = 0; r < M; r++) {
            const float top = simd_max(valid ? own[r * BLOCK + lane] * p.scale : -FLT_MAX);
            if (lane == 0) sg_top[sg][r] = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Update running max & compute weights.
        if (lane < M) {
            const float old = sg_m[sg][lane];
            float m = old;
            for (uint i = 0; i < SG; i++) m = max(m, sg_top[i][lane]);
            const float f = precise::exp(old - m);
            sg_m[sg][lane] = m;
            sg_z[sg][lane] *= f;
            if (sg == 0) rescale[lane * ATTN_TILE + lane % ATTN_TILE] = f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < M; r++) {
            const float w = valid ? precise::exp(own[r * BLOCK + lane] * p.scale - sg_m[sg][r]) : 0.0f;
            own[r * BLOCK + lane] = w;
            const float sum = simd_sum(w);
            if (lane == 0) sg_z[sg][r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale & accumulate W * V (dequantizing this simdgroup's 32-col V group).
        if (t0 > 0) {
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 f;
                simdgroup_load(f, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
                for (uint j = 0; j < WT; j++) simdgroup_multiply(o[i][j], f, o[i][j]);
            }
        }
        for (uint t = 0; t < tiles; t++) {
            // Simdgroup `sg` owns columns [sg*32 .. sg*32 + 31], which is EXACTLY Q4 group `sg`!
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

    for (uint i = 0; i < MT; i++) {
        for (uint j = 0; j < WT; j++) {
            const uint c = sg * ATTN_SIMD + j * ATTN_TILE;
            if (DIRECT) simdgroup_store(o[i][j], part_o + i * D + c, agent_step);
            else simdgroup_store(o[i][j], pad + i * ATTN_TILE * D + c, D);
        }
    }
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!DIRECT || odd > 0) {
        const uint c = sg * ATTN_SIMD + lane;
        for (uint r = 0; r < M; r++) {
            const uint at = G4_ROW(r) * D + c;
            float x = DIRECT ? part_o[at] : pad[r * D + c];
            for (uint t = 0; t < odd; t++) {
                const device uchar *vt = v + ulong(last + odd_at + t) * TOK_BYTES;
                x += s[r * BLOCK + odd_at + t] * kv_q4_elem(vt, c);
            }
            part_o[at] = x;
        }
    }
    if (sg == 0 && lane < M) {
        float z = 0.0f;
        for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
        part_ms[G4_ROW(lane)] = float2(sg_m[0][lane], z);
    }
    #undef G4_ROW
}

#define ATTN_SWA_PREFIX(B, RQ, D) \
    template [[host_name("attn_prefix_swa_b" #B "_rq" #RQ "_d" #D)]] \
    kernel void attn_prefix_swa_fp16<B, RQ, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant AttnParams &, const device uint *, uint3, uint, uint, uint);
ATTN_SWA_PREFIX(1, 4, 128)
ATTN_SWA_PREFIX(8, 4, 128)
#undef ATTN_SWA_PREFIX

#define ATTN_Q4_PREFIX(B, RQ, D) \
    template [[host_name("attn_prefix_q4_b" #B "_rq" #RQ "_d" #D)]] \
    kernel void attn_prefix_q4<B, RQ, D>(const device float *, const device uchar *, const device uchar *, \
        device float *, device float2 *, constant AttnParams &, uint3, uint, uint, uint);
ATTN_Q4_PREFIX(1, 4, 128)
ATTN_Q4_PREFIX(8, 4, 128)
#undef ATTN_Q4_PREFIX

// One threadgroup per query row, one thread per 4 output columns.
kernel void attn_merge(
    const device float4 *part_o [[buffer(0)]],
    const device float2 *part_ms [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant AttnParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint col [[thread_index_in_threadgroup]])
{
    const uint rows = FC_ROWS * FC_HEADS;
    const uint width = FC_HEAD_DIM / 4;
    float top = -FLT_MAX;
    for (uint i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[i * rows + row];
        if (mz.y > 0.0f) top = max(top, mz.x);
    }
    float4 o = 0.0f;
    float z = 0.0f;
    for (uint i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[i * rows + row];
        if (mz.y > 0.0f) {
            const float f = precise::exp(mz.x - top);
            o += f * part_o[(i * rows + row) * width + col];
            z += f * mz.y;
        }
    }
    out[row * width + col] = z > 0.0f ? o / z : float4(0.0f);
}
