# `glimmer-blood`: Native Blood + Metal Inference Engine for Muse Glimmer 1.5 30B

**Architecture & Benchmark Report vs. Stock `muse-inference` (Apple M5 Max, 128 GB Unified Memory)**

---

## 1. Executive Summary

We ported the entire Muse Glimmer 1.5 30B multimodal + speculative + RLM inference stack from Python / PyTorch / ExecuTorch (`muse-inference`) into a **single `1.4 MB` self-contained native macOS binary** (`blood_cpp`) written in **Blood `0.0.22`** and hand-tuned **Apple Metal (MSL)** shaders (`13,838` total lines: `9,775` lines of Blood across 28 files, `3,754` lines of Metal across 9 shader files, and `309` lines of Objective-C Metal/ImageIO FFI).

Every component runs with **zero Python runtime, zero PyTorch/ExecuTorch dependencies, compile-time linear FD/resource safety, `38/38` passing unit tests, `128/128` bit-exact greedy speculative parity**, and passes the official `muse-inference` live verification suite (`verify_live.py` -> **`ALL_LIVE_CHECKS_PASSED`**).

### Headline Performance Comparison (Apple M5 Max 128 GB)

| Metric | Stock `muse-inference` (`model.pte` 8da4w) | `glimmer-blood` (`UD-Q2_K_XL` + DFlash-2) | Delta vs. Stock |
|---|---:|---:|---|
| **Binary / Runtime Footprint** | Python + PyTorch + ExecuTorch + Helion stack | **1.4 MB** single native binary (`blood_cpp`) | Zero runtime dependencies |
| **Cold Server Boot** (`--mmproj --dflash --max-batch 8 --max-prefix 65536`) | `21.1 s` | **`0.34 s`** (`0.94 s` cold FS cache) | **`62x` faster** (`22x` cold FS) |
| **Steady-State Memory** (Full server: LLM + DFlash-2 + KV + 8-batch) | `19.94 GB` RSS | **`14.13 GiB`** (`15.17 GB` GPU alloc; `12.17 GB` base) | **`-4.8 GB` (`-24%`)** |
| **256K-Cap Idle Boot KV Memory** (Paged Global INT4) | Static allocation | **`114.5 MiB` KV** (`12.17 GB` total GPU alloc) | **`>1.1 GB` saved** at 256K cap |
| **Streaming Pure Decode** (`verify_live.py`, 1,024 tokens) | `30.9 tok/s` | **`50.6 tok/s`** (`mean_acc = 6.77/8`, `151` cycles) | **`+63.8%` (`1.64x` faster)** |
| **Streaming End-to-End** (`verify_live.py`, 1,024 tokens) | `27.7–29.4 tok/s` | **`48.1 tok/s`** (`TTFT = 1.07 s`) | **`+63.6%–73.6%` (`1.74x`)** |
| **128-Token Greedy Speculative Parity** (DFlash-2 vs. baseline `r1`) | — | **`46.39 tok/s`** vs. `25.43 tok/s` (**`128/128` bit-exact**) | **`1.82x` lossless speedup** |
| **Tool Call (`ipython` JSON emission)** (`verify_live.py`) | `6.11 s` | **`6.15 s`** (`mean_acc = 4.29`, exact JSON) | Parity (`~1.0x`) |
| **Vision Turn-1 Encode (`128x64` PNG)** | `3.79 s` total (resident `mmproj`) | `12.75 s` total (`244–374 ms` ViT, **`0 B` decode leak**) | **`0 B` persistent VRAM** |
| **Vision Turn-2 Repeat Image** (SHA-256 `VisionCache`) | Re-encodes ViT every turn | **`0.000 ms`** ViT, **`0 B` GPU spike** | **Instant cached reuse** |
| **Multi-Turn Prefix Reuse** (Turn 1 -> Helper -> Turn 2) | `99.3%` in-RAM cache | **`97.5%` disk LRU hit** (`15.3 ms` reload; TTFT `9.65 s -> 0.84 s`) | **`11.5x` faster TTFT**, `0 B` extra VRAM |
| **Multi-Client Concurrent SSE Batching** (up to 8 clients) | Single-stream only | **8 concurrent SSE streams** (`39.0 tok/s` live SSE; **`81.3 ms/step` = `97.0 tok/s`** `r8` peak) | **New capability** |
| **Native RLM Agent + Parallel Tree Search** (`blood_cpp rlm`) | External Python harness | Native Blood live-KV `ipython` loop (`0 ms` re-prefill) + 4–8 parallel branches | **New capability** |

> **Note on Quantization Differences:** Stock `muse-inference` benchmarks use Meta's `17.9 GB` `model.pte` (`8da4w`), whereas the local GGUF checkpoint tested here is Unsloth's `12.44 GB` `Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf` paired with `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.80 GB`) and `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`1.55 GB`). `glimmer-blood` natively compiles and verifies all **15 GGML quantization formats** (including `Q4_K`, `IQ4_NL`, `Q8_0`, and `BF16` used by `UD-Q4_K_XL` and RLM checkpoints) in `./blood_cpp selfcheck`.

---

## 2. Complete Inventory of Ported Components

### Codebase Breakdown (`13,838` lines -> `1.4 MB` native binary)

| Layer | Files | Lines | Key Modules |
|---|---:|---:|---|
| **Blood Engine & Server** | 28 `.blood` | `9,775` | `graph.blood`, `server.blood`, `dflash.blood`, `vision.blood`, `unicode_tables.blood`, `chat.blood`, `rlm.blood`, `tokenizer.blood`, `main.blood`, `demo.blood`, `kda_bench.blood`, `sampling.blood`, `enc_*.blood`, `gguf_loader.blood`, `metal.blood`, `scheduler.blood`, `model.blood`, tests |
| **Apple Metal Shaders** | 9 `.metal` | `3,754` | `attn_tail.metal`, `attn_prefix.metal`, `ops.metal`, `dflash.metal`, `iq_tables.metal`, `matmul_dec.metal`, `matmul_pre.metal`, `vision.metal`, `common.metal` |
| **Objective-C Metal / ImageIO FFI** | 2 `.h/.m` | `309` | `metal_bridge.m` (279), `metal_bridge.h` (30) |

---

### Detailed Component-by-Component Port Summary

#### A. Core 30B Transformer, GGUF Loader & Tokenizer
- **Zero-Copy GGUF Mapping (`src/gguf_loader.blood`, `src/model.blood`):** Maps the `12.44 GB` GGUF directly into Metal unified memory via `newBufferWithBytesNoCopy` (zero host-to-GPU copy; `0.34 s` server boot). Automatically parses Muse Glimmer 1.5's exact 52-layer architecture (`dim=6656`, `ffn=19968`, `heads=32`, `kv_heads=2`, `head_dim=128`, `vocab=202048`, 3:1 SWA-2048/Global schedule, `rope_theta=1e6` global / `1e4` SWA, weightless embedding RMSNorm, QK RMSNorm, attention output sigmoid gate, post-attention/post-FFN norms with `eps=1e-8`, logit scaling & softcapping).
- **All 15 GGML Quantization Kernels (`src/kernels/matmul_dec.metal`, `src/kernels/matmul_pre.metal`, `src/kernels/iq_tables.metal`):** Native Metal `simdgroup_matrix` kernels for `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`, and `IQ2_S` across `r1`, `r8`, `r16`, and 64x64 prefill GEMMs (all 60 pipelines verified by `./blood_cpp selfcheck`).
- **Native BPE Tokenizer & Chat Template (`src/tokenizer.blood`, `src/unicode_tables.blood`, `src/chat.blood`):** Full Unicode pre-tokenization + BPE merge engine, Glimmer 1.5 `reasoning_effort` (`low`/`medium`/`high`/`xhigh`), `<atem:function_calls>` parser, and recipient routing (`to=self`, `to=commentary`, `to=<tool>`, `to=user`).

#### B. Hybrid SWA FP16 Ring + Dynamically Paged 256K Global INT4 KV Cache (Port 4)
- **Hybrid Precision (`src/graph.blood`, `src/kernels/ops.metal`, `src/kernels/attn_prefix.metal`, `src/kernels/attn_tail.metal`):**
  - **39 SWA layers:** Fixed-size FP16 circular ring buffer (`swa_window=2048 + 512` headroom) — **constant memory** regardless of total context length.
  - **13 Global layers:** Asymmetric per-32-element INT4 (`q4_gs32_zpf16`, `20 B` per 32 dims = `80 B` per token per KV head) with on-the-fly dequantization into threadgroup `half` tiles feeding `simdgroup_matrix` FlashAttention and Split-KV FlashDecoding (`attn_merge`).
- **Dynamic 4K-Token Paged Global Slab (`KV_PAGE_TOKENS = 4096`):**
  - `Graph.open(..., max_prefix=262144)` boots with only `1` page (`4,096` tokens) allocated -> **`114.5 MiB` total KV (`12.17 GB` total GPU alloc)** instead of pre-allocating `>1.23 GB` upfront.
  - `Graph.ensure_q4_capacity` transparently grows `shared_k_q4`, `shared_v_q4`, `part_o`, and `part_ms` in page increments (`4K -> 8K -> 16K -> ... -> 256K`) preserving live KV rows with **bit-exact parity across page boundaries** (verified by unit test across `4095 -> 4096 -> 4097` and live 30B `9,012`-token DFlash-2 prompt at `203.2 MiB` KV, `26.0 tok/s` decode).

#### C. DFlash-2 Block-Parallel Speculative Decoding + Fused GEMM Acceleration (Port 2)
- **Architecture (`src/dflash.blood`, `src/kernels/dflash.metal`):** Loads `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (8-layer draft transformer, `swa_window=512`, 6-layer target hidden-state taps `[4, 13, 22, 31, 40, 49]` fused via `fc_w` + `hidden_norm`, sharing target `token_embd` and `lm_head` with zero duplicate weights).
- **Port 2 Optimizations:**
  1. **TILES=4 FP32 `mul_mm_dec_r8` (`src/kernels/matmul_dec.metal`, `src/enc_matmul.blood`):** Doubled output tile width on `r8` from `16` to `32` outputs per threadgroup (`256` threads = 1 output/thread in reduction) while preserving exact FP32 accumulation.
  2. **Fused `ingest_ctx` + `propose` (`src/dflash.blood`):** Defers context-ring projection (`fc_w` -> `hidden_norm` -> `k_proj`/`v_proj` + RoPE) from the end of `verify_block` and encodes it into the **same Metal command buffer** as the next `propose()` pass, eliminating 1 GPU/CPU round-trip sync per speculative cycle.
- **Measured Impact of Port 2:**
  - 128-token benchmark: cycle time dropped from `132 ms` -> **`115.0 ms`** (`prop+ing = 26.2 ms`, `ver = 88.6 ms`), boosting throughput to **`46.39 tok/s`** (`1.82x` over baseline `25.43 tok/s`) with **`128/128` bit-exact greedy parity**!
  - Live `verify_live.py` 1,024-token streaming SSE: jumped from `34.8 tok/s` -> **`50.6 tok/s` pure decode (`48.1 tok/s` e2e)** — **`1.64x` faster than stock `muse-inference`'s `30.9 tok/s`**!

#### D. On-Demand ViT-G/14 Vision Encoder + SHA-256 Vision Embedding Cache (Port 3)
- **Zero-Leak On-Demand ViT (`src/vision.blood`, `src/kernels/vision.metal`, `src/metal_bridge.m`):** Decodes PNG/JPEG/WebP/HEIC via macOS ImageIO, resizes with Lanczos-3, maps `mmproj` (`1.55 GB`) on demand, runs the 50-layer ViT-G/14 (2D RoPE, sparse 32x32 window + global FlashAttention, LayerNorm, GELU-erf, 2x2 pixel-shuffle, 3-layer BF16 MLP projector), and **immediately unresidents and releases every `mmproj` + ViT Metal buffer via `defer`**.
  - Verified live: `GPU alloc 15,172,091,904 -> peak 16,840,065,024 -> after 15,172,091,904` (**exact `0 B` leak**).
- **SHA-256 Content-Addressed `VisionCache` (`src/vision.blood`, `src/server.blood`):** 16-slot host-RAM LRU cache keyed by `SHA-256(mmproj_path || 0x00 || raw_image_bytes)` using Blood's `std.crypto.sha256`.
  - Verified live: Turn-2 repeat of the `128x64` PNG hits `vision-cache: HIT 128x64 -> 8 toks in 0.000 ms (0 B GPU spike, hits=1)`!

#### E. 8-Slot Disk-Backed Prefix LRU Cache + Multi-Client Continuous Batching (Port 1)
- **8-Slot Disk Prefix LRU (`src/server.blood`, `src/graph.blood`, `src/dflash.blood`):** Snapshots active hybrid KV + DFlash context ring to compact `.glmkv` / `.dfkv` files on disk (`0 B` extra VRAM), honoring SWA ring headroom (`can_reuse_prefix`).
  - Verified live: multi-turn chat interrupted by an unrelated helper call hits **`1,104 / 1,132` tokens (`97.5%`)**, reloading in **`15.3 ms`** and cutting TTFT from **`9,652 ms -> 840 ms` (`11.5x` faster)**.
- **Multi-Client Continuous Batching (`--max-batch 8`, `src/server.blood`):**
  - Uses non-blocking `std.sys.Net` accept draining + compile-time linear FD ownership (`close_all_fds`, zero FD leaks proven by `blood check`) with an 8 ms burst coalescing window.
  - **Dual Fast Path:** Solo requests automatically take the **`50.6 tok/s` DFlash-2** path; 2–8 concurrent text requests compute their longest common prefix (`batch_common_prefix`), prefill the shared prefix ONCE (reusing Prefix LRU), and stream all clients simultaneously via the **`r8` decode GEMM** (`39.0 tok/s` live 8-client SSE; up to **`81.3 ms/step` = `97.0 tok/s`** pure decode in `blood_cpp agents`), closing each client's write side (`shutdown_write`) the instant its sequence finishes.

#### F. Native Blood RLM Agent & Parallel Tree-Search Controller (Port 5)
- **Subcommand (`src/rlm.blood`, `blood_cpp rlm`):** Replaces external Python RLM orchestration loops with a native Blood controller:
  - **Live-KV Multi-Turn `ipython` Loop (`--branches 1`):** Executes model-emitted Python tool calls via Blood's sandboxed `std.sys.run_bytes` (`python3 -c`, timeout + 64 KiB output cap), aligns KV & DFlash context ring to exact EOT, and appends ONLY the `<tool_output>` continuation tokens directly onto the live KV cache (**`0 ms` re-prefill of prior turns**). Verified live on `12345 * 6789` (`turns=2`, `out='83810205'`, exact identical answer `'$$12345 \times 6789 = 83,\!810,\!205$$'` on both baseline and DFlash-2!).
  - **Parallel Shared-Prefix Rollouts (`--branches 2..8`):** Prefills the shared RLM prompt once, generates `K` diverse candidate code solutions simultaneously via `r8`, executes every branch's Python code in sandboxed subprocesses, scores branches on execution verification (`+140` for clean `exit_code == 0` + non-empty stdout vs. `-50` for syntax/runtime errors), and selects the best verified branch (verified live on 4-branch prime-sum rollout: branches 0, 1, 3 returned exact `'5736396'` with `score=190`, cleanly rejecting branch 2's syntax error!).

---

## 3. Verification Summary

| Verification Gate | Command / Harness | Result |
|---|---|---|
| **Blood Type & Linear Ownership Check** | `blood check` | **PASS** (`0` errors, 100% linear FD leak-free) |
| **Unit Test Suite** | `blood test` | **PASS (`38 / 38` passed, `0` failed)** |
| **All-15 Quant Metal Shader Selfcheck** | `./blood_cpp selfcheck` | **PASS** (`15 quant types x r1/r8/r16/prefill`) |
| **128-Token Greedy Parity (DFlash-2 vs. `r1`)** | `generate --dflash` vs. baseline | **PASS (`128 / 128` bit-exact, `46.39 tok/s`)** |
| **256K Paged Global INT4 KV Parity + 9K Live Run** | `graph_tests` + `generate --max-prefix 262144` | **PASS** (`114.5 MiB` idle KV; `203.2 MiB` at 9,012 toks) |
| **Official Live Server Suite** | `verify_live.py http://127.0.0.1:8000` | **PASS (`ALL_LIVE_CHECKS_PASSED`, `50.6 tok/s`)** |
| **Vision Zero-Leak + Turn-2 SHA-256 Cache** | Live `/v1/chat/completions` multimodal | **PASS (`0 B` leak; Turn-2 `0.000 ms` HIT)** |
| **8-Client Concurrent SSE Batching** | 8 parallel SSE streams (`--max-batch 8`) | **PASS (`384` toks in `9.85 s`, `39.0 tok/s` agg)** |
| **Native RLM Single & 4-Branch Rollout** | `./blood_cpp rlm` live 30B tests | **PASS** (exact `83,810,205` + verified `5736396`) |

---

## 4. 16 GB & 32 GB Mac Comparison: Stock `muse-inference` vs. `glimmer-blood`

### A. Side-by-Side Matrix (16 GB Mac vs. 32 GB Mac)

| Capability / Resource | 16 GB Mac — Stock `muse-inference` | 16 GB Mac — `glimmer-blood` | 32 GB Mac — Stock `muse-inference` (`serve-32gb.toml`) | 32 GB Mac — `glimmer-blood` |
|---|---|---|---|---|
| **Can Run 30B Locally?** | **No (OOM / swap thrash)** — `model.pte` alone is `17.9 GB` (`~19.9 GB` RSS); official README requires 32 GB+ and relegates 16 GB Macs to remote thin clients | **Yes!** `11.88 GiB` (`12,168 MiB`) steady-state GPU alloc (`UD-Q2_K_XL` + paged KV + on-demand vision + 8-slot disk LRU); `13.81 GiB` with DFlash-2 on dedicated 16 GB Mac mini | **Yes (tight)** — `~19.0–19.5 GB` RSS leaves only `~12 GB` for macOS + IDE + browser | **Yes (huge headroom)** — **`14.13 GiB`** (`14,469 MiB`) with DFlash-2 + 8-batch + 256K-cap paged KV + 8-slot disk LRU (`~17+ GB` free for OS/IDE!) |
| **Max Context Window** | N/A (won't fit) | **64K–256K** (`114.5 MiB` idle KV; grows lazily in 4K pages only when needed) | **128K** (`serve-32gb.toml`; statically allocates KV upfront) | **256K** (`114.5 MiB` idle KV at boot; `203 MiB` at 9K toks; grows lazily) |
| **Concurrent Clients / Agents** | N/A | `1` solo (`2`–`4` with `--max-tail 512`) | **Locked to `concurrency = 1`** (no parallel `rlm.spawn_many`) | **Up to `8` concurrent SSE streams / `8` parallel RLM branches** (`--max-batch 8`) |
| **Multi-Turn Prefix Cache** | N/A | **8-slot Disk LRU** (`0 B` extra VRAM, `97.5%` hit, `15.3 ms` reload) | **Locked to `prefix_cache_entries = 1`** (helper calls evict active chat!) | **8-slot Disk LRU** (`0 B` extra VRAM, `97.5%` hit, `11.5x` faster TTFT) |
| **Multimodal Vision (ViT-G/14)** | N/A (`mmproj` permanently baked into `17.9 GB` `.pte`) | **Full 50-layer ViT-G/14** on demand (`0 B` decode VRAM, Turn-2+ SHA-256 cache `0.000 ms`) | Permanently occupies `~1.55 GB` inside `model.pte` even for text-only coding | **On-Demand ViT-G/14 (`0 B` decode VRAM)** + **SHA-256 `VisionCache` (`0.000 ms`, `0 B` spike on repeat images)** |
| **Speculative Decoding (`DFlash-2`)** | N/A | Optional (`11.88 GiB` off / `13.81 GiB` on dedicated headless 16 GB Mac mini) | Included (`30.9 tok/s` measured on M5 Max; scales with SoC memory bandwidth) | **Included + Fused (`TILES=4` FP32 `r8`)** — **`50.6 tok/s`** measured on M5 Max (**`1.64x`** faster than stock; bandwidth-proportional speedup on M4/M5 32 GB Macs) |
| **Cold Boot Time** | N/A | **`~0.34–0.94 s`** (zero-copy `mmap`) | **`~21.1 s`** (Python + PyTorch + ExecuTorch load) | **`0.34 s`** (`62x` faster) |
| **Equivalent 4-Bit (`UD-Q4_K_XL` ~17.5 GB) Headroom** | N/A | N/A (weights alone exceed 16 GB) | `~19.5 GB` RSS (1 client, 1 prefix slot, 128K static) | **Fits comfortably on 32 GB** (`~18.5–19.5 GB` with on-demand vision `0 B`, paged KV `115 MiB`, 8-slot disk LRU `0 B`, and zero Python/ExecuTorch runtime!) |

### B. Every Ported Component & Its Direct Benefit on 16 GB / 32 GB Macs

| # | Component Ported to Blood + Metal | Core Engineering Change | Concrete Benefit on 16 GB & 32 GB Macs |
|---|---|---|---|
| **1** | **Zero-Copy GGUF + Native Blood Binary** (`gguf_loader.blood`, `model.blood`, `main.blood`) | Replaced Python + PyTorch + ExecuTorch stack with a single **`1.4 MB`** native binary using `newBufferWithBytesNoCopy` unified-memory mapping | Cuts cold boot **`21.1 s -> 0.34 s` (`62x`)** and eliminates **`~1.5–2.0 GB`** of Python/PyTorch/MLX runtime RSS — critical for fitting on 16 GB and keeping 32 GB snappy |
| **2** | **All-15 GGML Quant Metal Kernels** (`matmul_dec.metal`, `matmul_pre.metal`, `iq_tables.metal`) | Native `simdgroup_matrix` kernels for `Q2_K`, `Q3_K`, `Q4_K`, `IQ4_NL`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`, etc. (`r1`/`r8`/`r16`/prefill) | Unlocks **`UD-Q2_K_XL` (`12.44 GB`)** so 30B runs locally on **16 GB Macs** for the first time, while also supporting `UD-Q4_K_XL` on **32 GB Macs** with zero code changes |
| **3** | **Hybrid SWA FP16 Ring + Lazily Paged 256K Global INT4 KV** (`graph.blood`, `attn_prefix.metal`, `attn_tail.metal`, `ops.metal`) | 39 SWA layers capped to fixed 2048-token FP16 ring; 13 Global layers compressed to asymmetric `q4_gs32_zpf16` (`80 B`/tok/head) and lazily paged in `4K`-token slabs | Shrinks 256K-capable boot KV from **`>1.23 GB` -> `114.5 MiB`** (`>1.1 GB` saved!), allowing **256K context** on both 16 GB and 32 GB Macs without upfront OOM |
| **4** | **On-Demand ViT-G/14 Vision Encoder** (`vision.blood`, `vision.metal`, `metal_bridge.m`) | Maps `mmproj` (`1.55 GB`) via ImageIO + Lanczos-3 + 50-layer ViT only when an image arrives, then immediately unresidents & releases every Metal buffer via `defer` | Reclaims **`1.55 GB`** of permanent VRAM during text/coding (**`0 B` decode leak** proven live), keeping 16 GB Macs under wired memory limits and 32 GB Macs with extra headroom |
| **5** | **SHA-256 Vision Embedding Cache** (`vision.blood`, `server.blood`) | 16-slot host-RAM LRU keyed by `std.crypto.sha256(mmproj_path \|\| raw_bytes)` | Eliminates repeated ViT passes in multi-turn multimodal chats (**`374 ms` + `1.67 GB` peak -> `0.000 ms` + `0 B` GPU spike**) |
| **6** | **8-Slot Disk-Backed Prefix LRU Cache** (`server.blood`, `graph.blood`, `dflash.blood`) | Serializes live hybrid KV + DFlash context ring to compact `.glmkv`/`.dfkv` files honoring SWA ring headroom | Gives 16 GB and 32 GB Macs **128 GB-class 8-slot prefix caching (`97.5%` hit, `15.3 ms` reload, `11.5x` TTFT speedup)** at **`0 B` extra VRAM** (stock `serve-32gb.toml` is stuck at 1 slot!) |
| **7** | **DFlash-2 Speculative Decoding + `TILES=4` FP32 `r8` + Fused `ingest+propose`** (`dflash.blood`, `dflash.metal`, `matmul_dec.metal`) | Shared `token_embd`/`lm_head`, 32-output/TG FP32 `r8` GEMM, and fused single-command-buffer context ingestion + proposal | Delivers **`50.6 tok/s`** live streaming decode (**`1.64x` faster than stock `30.9 tok/s`**) with **`128/128` bit-exact greedy parity**, turning interactive coding on 32 GB Macs (and dedicated 16 GB Mac minis) into cloud-speed output |
| **8** | **Multi-Client Continuous Batching (`--max-batch 8`)** (`server.blood`) | Non-blocking TCP accept coalescing with compile-time linear FD safety (`blood check`), solo DFlash-2 fast path + 2–8 client shared-prefix `r8` streaming batch loop | Unlocks **8 concurrent SSE streams** on a **32 GB Mac** in `14.13 GiB` (`39.0 tok/s` live SSE, `97.0 tok/s` `r8` peak) — stock `serve-32gb.toml` is forced to `concurrency = 1` |
| **9** | **Native BPE Tokenizer, Chat Template & `<atem>` Tool Parser** (`tokenizer.blood`, `unicode_tables.blood`, `chat.blood`) | Pure Blood Unicode BPE + Glimmer 1.5 `reasoning_effort` + streaming `<atem:function_calls>` parser | Zero external tokenizer/HTTP dependencies; drop-in OpenAI `/v1/chat/completions` compatibility for Prime Agent, OpenResearch, OpenCode, T3 Code, and VS Code |
| **10** | **Native Blood RLM Agent & Parallel Branch Controller** (`rlm.blood`, `blood_cpp rlm`) | Sandboxed `python3` execution via `std.sys.run_bytes`, zero-re-prefill live-KV tool turns, and `--branches 2..8` shared-prefix parallel rollouts with automated execution scoring | Eliminates Python agent harness memory overhead and enables 4–8 parallel verified hypothesis rollouts directly inside **`~14.1 GiB`** on a **32 GB Mac** |

---

## 5. Metal KDA Optimization Pass (arXiv:2612.38337)

We applied the Kernel Design Agents (KDA) methodology natively in **Blood + Apple Metal**, building an automated GPU contract runner (`./bin/blood_cpp kda-bench`, [`src/kda_bench.blood`](src/kda_bench.blood)) and hardware optimization skill ([`docs/metal-kda-skill.md`](docs/metal-kda-skill.md)) that verifies numerical precision and hardware GPU timing (`MTLCommandBuffer.GPUStartTime..GPUEndTime`) across real 30B and DFlash-2 tensors.

### Kernel-Level Improvements

| Kernel / Subsystem | Optimization | Measured Kernel Speedup | Parity / Accuracy |
|---|---|---|---|
| **DFlash-2 `dflash_topk16`** (`src/kernels/dflash.metal`) | Replaced 1-TG/row 16-pass scan (`7` TGs over `202,048` logits) with 2-stage parallel exact `topk16_part` (`889` TGs, single DRAM pass, `6.4 KB` SMEM) + `topk16_merge` | **`34x–60x` faster** (`5.93–10.32 ms -> 0.17–0.23 ms`) | **Bit-for-bit exact** (`[PASS exact]`) |
| **DFlash-2 `dflash_attn_swa`** (`src/kernels/dflash.metal`) | Upgraded 1-SG/token kernel to **Flash-SplitK** (`2` tokens/TG x `4` SGs splitting the 2048-token SWA ring, 0 inner barriers, split ring segments, `exp2`) | **`~3.1x` faster** (`2.79 ms -> 0.86–0.97 ms/layer` at `ctx=2048`) | Exact online softmax |
| **DFlash-2 `mul_mm_dec_r16h`** (`src/kernels/matmul_dec.metal`) | Dedicated FP16-MMA -> FP32-accum (`simdgroup_half8x8`, `S=4`, `5,120 B` double-buffered SMEM, `3.2x` smaller than baseline) exclusively for lossless speculative drafting | **`2.24x–2.74x` faster** (`df.fc: 3.25->1.19 ms`, `df.ffn_gate: 1.66->0.62 ms`, `df.ffn_down: 2.25->1.00 ms`) | `rel_err ~ 2.5e-4`; **100% lossless** under target FP32 verification |
| **Target 16-Agent `mul_mm_dec_r16`** (`src/kernels/matmul_dec.metal`) | Full FP32 `simdgroup_float8x8` with `4,608 B` SMEM (`3.55x` smaller than baseline's `16,384 B`, reusing `smem.out` across rows `0..7` and `8..15`) | Higher SG occupancy (`24 SGs/32 KB`) | **16-agent exact parity** (`38/38` `blood test`) |
| **Target `post_norm_add_rms_norm`** (`src/kernels/ops.metal`, `src/graph.blood`) | Fused post-attention/post-FFN residual add + next-block RMSNorm in registers (`reg[7]` `float4`) across prefill, decode, and verify | Eliminates **104 dispatches + 104 barriers + 104 hidden-state roundtrips** per forward pass | **`128/128` bit-exact** (`base_r1 == opt_r1`) |
| **DFlash `add_rms_norm`** (`src/dflash.blood`) | Wired fused `add_rms_norm` across all 10 post-conv residual adds in `DFlash.propose` | Eliminates **10 dispatches + 10 barriers** per draft proposal | Exact |

### Paired End-to-End A-B-B-A Benchmarks (Same-Session Interleaved vs. Pre-KDA Baseline)

> Measured back-to-back on battery under concurrent host CPU load (so absolute tok/s is lower than plugged-in idle M5 Max runs above, while paired A-B-B-A ratios isolate the true kernel speedup cleanly).

| Benchmark (128 generated tokens) | Pre-KDA Baseline | Post-KDA Optimized | Paired Speedup | Greedy Token Parity |
|---|---:|---:|---:|---|
| **Short Prompt (35 tok) — DFlash-2 `propose/cyc`** | `100.91 ms/cyc` | **`55.46 ms/cyc`** | **`1.82x` faster** | **`128/128` bit-exact** (`base_df == opt_df`) |
| **Short Prompt (35 tok) — DFlash-2 Total Decode** | `24.08 s` (`5.32 tok/s`) | **`21.20 s` (`6.04 tok/s`)** | **`+13.6%` (`1.14x`)** | **`128/128` bit-exact** (`base_r1 == opt_r1`) |
| **Long Context (1,836 tok) — DFlash-2 `propose/cyc`** | `72.03 ms/cyc` | **`35.88 ms/cyc`** | **`2.01x` faster** | Matches ground-truth `r1` (**16/16 exact**) |
| **Long Context (1,836 tok) — DFlash-2 Total Decode** | `19.87 s` (`6.44 tok/s`) | **`15.97 s` (`8.01 tok/s`)** | **`+24.4%` (`1.24x`)** | `verify/cyc`: `270.40 -> 264.76 ms` (`1.02x`) |
| **Full Verification Gates** | — | `blood check`, `blood test` (`38/38`), `selfcheck` (`r1/r8/r16/r16h/prefill`), `kda-bench`, `verify_live.py` | **ALL PASSED** | **`ALL_LIVE_CHECKS_PASSED`** |

### Empirically Tested & Reverted Hypotheses (KDA Negative Findings)
- **Fused `ffn_gate + ffn_up + swiglu` (`mul_mm_dec_swiglu`):** Regressed `r1` by `8%`, `r8` by `15%`, and `r16` by `16%` (`3.63 ms` unfused vs. `4.22 ms` fused) because doubling live `simdgroup_matrix` accumulators (`4 -> 8` tiles) spilled registers while saving only `0.14–1.1%` intermediate DRAM. Reverted to concurrent unfused `gate` + `up` + `swiglu`.
- **256-Element Super-Block K-Split on `r8`:** Created a `23%` simdgroup load imbalance on `n_in=6656` (`26` super-blocks across `8` SGs -> `3` vs. `4` super-blocks/SG). Restored exact 32-elem K-split (`208 / 8 = 26.0` blocks/SG).
- **Bit-Shift/XOR IQ Sign Extraction & Manual 4x Pointer Hoisting:** Slower than Apple GPU's native 1-cycle `select` and increased register/I-cache pressure inside `IQ3_S`/`IQ2_S` decode loops; reverted.

---

## 6. Metal 4 Neural Accelerators (`BaseRT-M5`) & 16-Node DDTree + Zero-Entropy (`ZE`/`MZE`) Pass

Building on the Metal KDA kernel suite (`c317937`), we implemented two additional research-backed upgrades directly in Blood + Metal:

### A. Metal 4 Neural Accelerators (`BaseRT-M5`, arXiv:2607.19438)
- **Hardware Detection & Forward Compatibility (`src/metal_bridge.m`, `src/metal.blood`):** Queries `[device supportsFamily:MTLGPUFamilyApple10]` on macOS 26+ (true on M5/Apple10 and M6/Apple11+, false on M1–M4) and compiles shaders with `MTLLanguageVersion4_0` + `GLIMMER_METAL4_NAX=1`, falling back automatically to Metal 3.2 on M1–M4 or when `GLIMMER_DISABLE_METAL4=1` is set.
- **SLC-Striped Dequant-Once + `mpp::tensor_ops::matmul2d` (`src/kernels/matmul_pre.metal`, `src/enc_matmul_pre.blood`):** For `n_rows >= 64` (30B prefill and 1.1B ViT-G/14 vision), casts activations once to FP16 (`cast_f32_to_f16`), dequantizes each weight stripe once across all 15 GGML formats (`dequant_f16_*`) into L2/SLC-resident FP16 staging buffers (`56 MB` W / `36 MB` X on 24 GB+ Macs; `32 MB` / `20 MB` on 16 GB Macs), and runs `nax_mm_f16_64x64` (`execution_simdgroups<4>`, `0 B` threadgroup memory, FP16 inputs -> FP32 accumulation).

### B. 16-Node DDTree/PRESTO Draft Tree + Zero-Entropy Verification (arXiv:2604.12989, 2607.22634, 2612.25280)
- **Confidence-Adaptive 16-Node Tree (`src/dflash.blood`):** Replaces the 7-token linear draft with a 16-node tree (`--dflash-tree 16`, `--dflash-draft 15`, works on all Apple Silicon Macs M1–M6): a primary chain plus confidence-triggered top-2 forks at uncertain positions (`gap < threshold`), with exact depth and 16-bit ancestor bitmask metadata.
- **Bitmask Tree Verification & In-Place GPU KV Compaction (`src/kernels/attn_tail.metal`, `src/kernels/dflash.metal`, `src/graph.blood`):** Added `attn_verify_tree_swa_fp16` and `attn_verify_tree_q4` so each draft node attends only to `0..pos0` plus its bitmask ancestors at RoPE position `pos0 + depth[i]`, followed by single-command-buffer in-place compaction (`compact_kv_swa`, `compact_kv_q4`, `compact_tap`) whenever a side branch wins.
- **Zero-Entropy (`ZE` / `MZE`) Speculative Verification (`src/sampling.blood`):** Adds `--spec-mode ze` (default, lossless optimal transport coupling preserving the exact target distribution and 128/128 exact greedy parity), `--spec-mode mze` (maximum-efficiency stochastic acceptance), and `--spec-mode std` (classic rejection sampling).

### C. Measured Improvements vs. Prior KDA Baseline (`c317937`, Apple M5 Max)

| Benchmark | Prior Baseline (`c317937`) | New (Metal 4 NAX + DDTree-16 + ZE/MZE) | Speedup / Verification |
|---|---:|---:|---|
| **Prefill GEMM `M=512` (`blk0.attn_q` Q4_K)** | `8.05 ms` (`3.47 TFLOP/s`) | **`2.17 ms` (`12.86 TFLOP/s`)** | **`3.71x`** (`rel_err = 3.04e-4`) |
| **Prefill GEMM `M=512` (`blk0.ffn_down` IQ3_S)** | `44.74 ms` (`3.04 TFLOP/s`) | **`12.47 ms` (`10.92 TFLOP/s`)** | **`3.59x`** (`rel_err = 2.74e-4`) |
| **End-to-End 1K Prefill (`1,262` tokens)** | `18.67 s` (`67.6 tok/s`) | **`7.45 s` (`169.4 tok/s`)** | **`2.50x`** (`0.000e+00` deterministic) |
| **ViT-G/14 Vision Encode (`560x560` -> `400` toks)** | `2,813.1 ms` | **`2,214.8 ms`** | **`1.27x`** (`-598 ms`, `0 B` leak) |
| **Greedy Decode — General Prompt (`128` tok)** | `18.31 tok/s` (`mean_acc = 6.68`) | **`22.97 tok/s` (`mean_acc = 10.58`)** | **`+25.5%`** vs. DF7 (**`3.52x`** vs. `r1`), **`128/128` exact** |
| **Greedy Decode — Code Prompt (`128` tok)** | `16.81 tok/s` (`mean_acc = 5.77`) | **`26.07 tok/s` (`mean_acc = 10.58`)** | **`+55.1%`** vs. DF7 (**`3.79x`** vs. `r1`), **`128/128` exact** |
| **Stochastic `T=0.7` — Code Prompt (`128` tok)** | `15.92 tok/s` (`std`, `mean_acc = 5.08`) | **`28.07 tok/s` (`mze`, `mean_acc = 10.58`)** | **`1.76x`** vs. `std` DF7 (**`4.07x`** vs. `r1`) |
| **Full Regression & Contract Gates** | `38/38` tests | `blood check`, `blood lint`, **`41/41` tests**, `selfcheck` (M4 ON/OFF), `kda-bench`, `--save/load-prefix` (32/32 exact), `agents`, `rlm --dflash`, 3x concurrent SSE + prefix-LRU, `verify_live.py` | **ALL PASSED** |

---

## 7. Grammar-as-a-Drafter (`GaaD`), AdaSpark + `D-Cut`, and SAW-INT4 FWHT Pass

Building on `f016d6f`, we added four targeted research upgrades (`17,395` total LOC across 29 `.blood` + 9 `.metal` + 2 Obj-C files, `1.57 MiB` binary, **`48/48` unit & GPU tests**) covering structured tool/JSON output, code-edit speculation, multi-client batched speculation, and long-context INT4 KV accuracy:

### A. SAW-INT4 Group-Local 32-Dim FWHT (`arXiv:2604.19157`)
- **Design (`src/kernels/ops.metal`, `src/enc_ops.blood`, `src/graph.blood`):** Added register-only `fwht_128_reg` computing the group-local 32-dim Walsh-Hadamard transform (`I_4 ⊗ H_32 / √32`) in 5 SIMD32 XOR add/sub butterflies (`0 B` threadgroup memory, `0` barriers), fused into `rope_q_fwht` and `kv_store_q4_fwht` across all 13 Global INT4 KV layers (`Q` & `K` rotated, `V` untouched; KV snapshot magic bumped to `GLMKV002`).
- **Empirical Finding:** Group-local 32-dim FWHT outperforms full 128-dim FWHT on Glimmer 1.5 because Muse Glimmer 1.5 pairs weightless QK-RMSNorm + RoPE with four distinct 32-dim frequency bands that already carry independent FP16 `(scale, min)` quantizers in `q4_gs32_zpf16`. Rotating within each 32-dim quantization group prevents cross-band energy bleed while cutting outlier key L2 quantization MSE by **`>4x`** (verified by GPU unit test in `src/graph_tests.blood`) at `~0%` runtime overhead.

### B. Grammar-as-a-Drafter (`GaaD`) & Strict JSON Enforcement (`arXiv:2611.28349`)
- **Design (`src/grammar.blood`, `src/dflash.blood`, `src/graph.blood`, `src/server.blood`, `src/rlm.blood`):** Added `ToolSpec`, `extract_tool_specs`, `parse_response_format`, RFC 8259 incremental `JsonGrammar`, `GrammarDrafter`, and `dflash_cycle_gaad` with `verify_block_ex(..., skip_lm_rows)`.
- **Capabilities:** Grafts `<atem:function_calls>` headers/closing tags and JSON schema keys directly into the 16-node DDTree, skips the `202,048`-vocab `lm_head` projection on strictly forced spans, and guarantees **100% RFC 8259 valid JSON** for `response_format: json_object` / `json_schema` (including provisional mid-cycle `to=user<|message|>` tracking).

### C. AdaSpark (`arXiv:2610.05774`) & `D-Cut` Batched Speculative Decoding (`arXiv:2607.14647`)
- **AdaSpark (`src/dflash.blood`):** Added `PromptNgram` (5/4/3/2-gram suffix matcher over prompt + generated history) grafted losslessly into the 16-node DDTree (`graft_chain_into_tree`), plus online EMA acceptance tracking (`df.ema_acc`, `df.adapt_width`) that dynamically trims verify width (`r16 <-> r8`) on low-acceptance stretches.
- **`D-Cut` Multi-Client Batched Speculation (`src/kernels/attn_tail.metal`, `src/graph.blood`, `src/server.blood`):** Extended `attn_tail_swa_fp16` and `attn_tail_q4` with packed `(0x80000000 | (agent << 24) | len)` agent-indexed tail addressing and added `decode_step_batched_spec` to pack multi-client burst suffix prefill and `W = 2..4` n-gram/grammar draft tokens per client into `r8`/`r16` verify GEMMs (verified bit-exact vs. sequential `r1` in `src/graph_tests.blood`).

### D. Measured Results & Verification (Apple M5 Max)

| Check / Benchmark | Result |
|---|---|
| `blood check` & `blood lint` | **0 errors, 0 warnings** |
| `blood test --all-reaching` | **`48 / 48` passed** (including SAW-INT4 orthogonality/MSE, RoPE/V exactness, GaaD, AdaSpark & `D-Cut` GPU parity tests) |
| `selfcheck` (Metal 4 ON & OFF) & `kda-bench` | **ALL PASSED** |
| `verify_live.py` (Text + Tool Call + Vision + VisionCache) | **`ALL_LIVE_CHECKS_PASSED`** — `ipython` tool call **`mean_acc = 7.00`** (`10` cycles vs. `6.36` / `11` cycles on `f016d6f`, **`+10.1%`**) |
| GaaD Strict `json_schema` | **100% valid RFC 8259 JSON** (`json.loads` pass, `238 toks`, `gaad_grafts = 1`) |
| AdaSpark Code-Edit A/B (`160` max toks, greedy) | **`130/130` bit-exact vs. `r1`**, **`2.66x`** faster than `r1` (`13.45` vs. `5.06 tok/s`), **`+32.3%` tok/cycle** (`8.06` vs. `6.09`) & **`-15.4%` latency** vs. linear DFlash |
| `D-Cut` Concurrent SSE (`--max-batch 8`) | **2-client:** `223` GPU steps (**`1.75x` fewer** vs. `~390`) · **3-client:** `282` GPU steps (**`1.38x` fewer** vs. `~390`) |
| Multi-turn `rlm --dflash --json` | **3-turn live-KV `ipython` loop passed** (`183 toks`, `24.37 s`, zero re-prefill, exact answer `2870`) |

