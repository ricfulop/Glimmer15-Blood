# Glimmer15-Blood

**A `1.4 MB` native Blood + Apple Metal inference engine for Muse Glimmer 1.5 30B (multimodal ViT-G/14 + DFlash-2 speculative decoding + 256K paged INT4 KV + 8-client continuous batching + native RLM agent) on Apple Silicon.**

- **Self-Contained GGUF Bundle & Model Card on Hugging Face:** [`ric-fulop/MIT-CBA-Glimmer15-Blood`](https://huggingface.co/ric-fulop/MIT-CBA-Glimmer15-Blood)
- **`1.64x` faster streaming decode:** **`50.6 tok/s`** pure decode (`48.1 tok/s` end-to-end) vs. stock `muse-inference`'s `30.9 tok/s` (`27.7–29.4 tok/s` e2e) — with **`128/128` bit-exact** greedy speculative parity.
- **`62x` faster cold server boot:** **`0.34 s`** (`0.94 s` cold filesystem cache) vs. stock's `21.1 s` via zero-copy `newBufferWithBytesNoCopy` unified-memory GGUF mapping.
- **`-4.8 GB` (`-24%`) lower memory & runs on 16 GB Macs:** **`11.88 GiB`** steady-state on **16 GB Macs** (where stock `muse-inference` OOMs) and **`14.13 GiB`** full server on **32 GB / 64 GB / 128 GB Macs** (vs. stock's `19.94 GB` RSS) — with **full 50-layer ViT-G/14 vision (`0 B` persistent decode VRAM)**, **SHA-256 `VisionCache` (`0.000 ms` repeat turns)**, **256K lazily paged Global INT4 KV (`114.5 MiB` idle at boot)**, **8-slot disk prefix LRU (`0 B` extra VRAM)**, **8-client continuous batching**, and a **native Blood RLM agent**.
- **Zero Python / PyTorch / ExecuTorch runtime dependencies:** Single `1.4 MB` macOS `arm64` binary ([`bin/blood_cpp`](bin/blood_cpp)) compiled from `13,838` lines (`9,775` Blood + `3,754` Metal + `309` Obj-C FFI).
- **Metal KDA Kernel Optimizations (arXiv:2612.38337):** Native Blood GPU contract runner (`./bin/blood_cpp kda-bench`), **`34x–60x`** faster 2-stage parallel exact `dflash_topk16`, **`~3.1x`** faster Flash-SplitK `dflash_attn_swa`, **`2.24x–2.74x`** faster FP16-MMA `mul_mm_dec_r16h` DFlash-2 drafter GEMMs, and fused `post_norm_add_rms_norm` (-104 dispatches/pass) — delivering **`1.82x–2.01x` faster DFlash-2 proposals** and **`+13.6%` to `+24.4%` higher end-to-end DFlash-2 decode throughput** in paired A-B-B-A benchmarks with **`128/128` exact parity** and **`38/38` unit tests**.

---

## Performance Improvements vs. Stock `muse-inference`

Measured on **Apple M5 Max (128 GB Unified Memory)** against the official `muse-inference` stack and live verification suite (`verify_live.py` -> `ALL_LIVE_CHECKS_PASSED`):

| Metric | Stock `muse-inference` (`model.pte` 8da4w) | `Glimmer15-Blood` (`UD-Q2_K_XL` + DFlash-2) | Improvement vs. Stock |
|---|---:|---:|---|
| **Binary / Runtime Footprint** | Python + PyTorch + ExecuTorch + Helion | **`1.45 MB`** single native binary (`blood_cpp`) | Zero runtime dependencies |
| **Cold Server Boot** (`--mmproj --dflash --max-batch 8`) | `21.1 s` | **`0.34 s`** (`0.94 s` cold FS cache) | **`62x` faster** (`22x` cold FS) |
| **Steady-State Memory** (Full server: LLM + DFlash-2 + KV + 8-batch) | `19.94 GB` RSS | **`14.13 GiB`** (`11.88 GiB` 16 GB profile) | **`-4.8 GB` (`-24%`)** |
| **256K-Cap Idle Boot KV Memory** (Paged Global INT4) | Static upfront allocation | **`114.5 MiB`** KV (`12.17 GB` total GPU alloc) | **`>1.1 GB` saved** at 256K cap |
| **Streaming Pure Decode** (`verify_live.py`, 1,024 tokens) | `30.9 tok/s` | **`50.6 tok/s`** (`mean_acc = 6.77/8`, `151` cycles) | **`+63.8%` (`1.64x` faster)** |
| **Streaming End-to-End** (`verify_live.py`, 1,024 tokens) | `27.7–29.4 tok/s` | **`48.1 tok/s`** (`TTFT = 1.07 s`) | **`+64–74%` (`1.74x` faster)** |
| **128-Token Greedy Speculative Parity** (DFlash-2 vs. `r1`) | — | **`46.39 tok/s`** vs. `25.43 tok/s` (**`128/128` bit-exact**) | **`1.82x` lossless speedup** |
| **Tool Call (`ipython` JSON emission)** (`verify_live.py`) | `6.11 s` | **`6.15 s`** (`mean_acc = 4.29`, exact JSON) | Parity (`~1.0x`) |
| **Vision Turn-1 Encode (`128x64` PNG)** | `3.79 s` (resident `mmproj` in `.pte`) | `244–374 ms` ViT encode (**`0 B` decode leak**) | **`0 B` persistent VRAM** |
| **Vision Turn-2 Repeat Image** (SHA-256 `VisionCache`) | Re-encodes ViT every turn | **`0.000 ms`** ViT, **`0 B` GPU spike** | **Instant cached reuse** |
| **Multi-Turn Prefix Reuse** (Turn 1 -> Helper -> Turn 2) | `99.3%` in-RAM cache | **`97.5%` disk LRU hit** (`15.3 ms` reload; TTFT `9.65 s -> 0.84 s`) | **`11.5x` faster TTFT**, `0 B` VRAM |
| **Multi-Client Continuous Batching** (up to 8 clients) | Single-stream (`concurrency = 1` on 32 GB) | **8 concurrent SSE streams** (`39.0 tok/s` SSE; **`97.0 tok/s`** `r8` peak) | **New capability** |
| **Native RLM Agent + Parallel Tree Search** (`blood_cpp rlm`) | External Python harness | Live-KV `ipython` loop (`0 ms` re-prefill) + 4–8 parallel branches | **New capability** |

> **Quantization Note:** Stock `muse-inference` uses Meta's `17.9 GB` `model.pte` (`8da4w`), while the default bundle on Hugging Face ships Unsloth's `12.44 GB` `Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf` paired with Meta's `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.88 GB`) and `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`1.66 GB`). `blood_cpp` natively compiles and verifies **all 15 GGML quantization formats** (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`), so 32 GB+ Mac users can drop in any 4-bit checkpoint (such as `UD-Q4_K_XL` or `INT4-Q4_K`) via `--model` with zero recompilation.

---

## 16 GB & 32 GB Mac Comparison: Stock vs. `Glimmer15-Blood`

| Capability / Resource | 16 GB Mac — Stock `muse-inference` | 16 GB Mac — `Glimmer15-Blood` | 32 GB Mac — Stock (`serve-32gb.toml`) | 32 GB Mac — `Glimmer15-Blood` |
|---|---|---|---|---|
| **Runs 30B Locally?** | **No (OOM / swap thrash)** — `model.pte` alone is `17.9 GB` (`~19.9 GB` RSS); 16 GB Macs are relegated to remote thin clients | **Yes!** **`11.88 GiB`** steady-state GPU alloc (on-demand vision + paged KV + 8-slot disk LRU); `13.81 GiB` with DFlash-2 on dedicated 16 GB Mac mini | **Yes (tight)** — `~19.0–19.5 GB` RSS leaves only `~12 GB` for macOS + IDE + browser | **Yes (huge headroom)** — **`14.13 GiB`** with DFlash-2 + 8-batch + 256K-cap paged KV + 8-slot disk LRU (`~17+ GB` free for OS/IDE!) |
| **Max Context Window** | N/A | **64K–256K** (`114.5 MiB` idle KV; lazily paged in 4K slabs) | **128K** (static KV allocation) | **256K** (`114.5 MiB` idle KV at boot; `203 MiB` at 9K tokens) |
| **Concurrent Clients / Agents** | N/A | `1` solo (`2–4` with `--max-tail 512`) | **Locked to `concurrency = 1`** (no parallel `rlm.spawn_many`) | **Up to `8` concurrent SSE streams / `8` parallel RLM branches** (`--max-batch 8`) |
| **Multi-Turn Prefix Cache** | N/A | **8-slot Disk LRU** (`0 B` VRAM, `97.5%` hit, `15.3 ms` reload) | **Locked to `prefix_cache_entries = 1`** (helper calls evict active chat) | **8-slot Disk LRU** (`0 B` VRAM, `97.5%` hit, `11.5x` faster TTFT) |
| **Multimodal Vision (ViT-G/14)** | N/A (`mmproj` baked into `.pte`) | **Full 50-layer ViT-G/14** on demand (`0 B` decode VRAM, Turn-2 SHA-256 cache `0.000 ms`) | Permanently occupies `~1.55 GB` inside `model.pte` even for text-only coding | **On-Demand ViT-G/14 (`0 B` decode VRAM)** + **SHA-256 `VisionCache` (`0.000 ms`, `0 B` spike)** |
| **Speculative Decoding (`DFlash-2`)** | N/A | Optional (`11.88 GiB` off / `13.81 GiB` on headless 16 GB Mac mini) | Included (`30.9 tok/s` on M5 Max) | **Included + Fused (`TILES=4` FP32 `r8`)** — **`50.6 tok/s`** on M5 Max (`1.64x` faster) |
| **Cold Boot Time** | N/A | **`0.34–0.94 s`** (zero-copy `mmap`) | `21.1 s` (Python + PyTorch + ExecuTorch) | **`0.34 s`** (`62x` faster) |
| **4-Bit (`UD-Q4_K_XL` ~17.5 GB) Option** | N/A | N/A (weights exceed 16 GB) | `~19.5 GB` RSS (1 client, 1 prefix slot) | **Fits comfortably on 32 GB** (`~18.5–19.5 GB` with `0 B` idle vision, `115 MiB` idle KV, 8-slot disk LRU) |

---

## Quickstart & Install Instructions (Apple Silicon macOS)

### Option A: One-Command Turnkey Install (Downloads Weights from Hugging Face)

Requires `huggingface_hub` (`pip install -U huggingface_hub` or `brew install huggingface-cli`):

```bash
git clone https://github.com/ricfulop/Glimmer15-Blood.git
cd Glimmer15-Blood
./scripts/install.sh
```

What `scripts/install.sh` does automatically:
1. Detects your Mac's unified memory (`16 GB`, `32 GB`, or `64–128 GB`).
2. Downloads `Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf`, `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, and (on 32 GB+ Macs, or with `--with-dflash` on 16 GB) `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from [`ric-fulop/MIT-CBA-Glimmer15-Blood`](https://huggingface.co/ric-fulop/MIT-CBA-Glimmer15-Blood) into `~/models/glimmer15-blood`.
3. Verifies every downloaded file against [`SHA256SUMS`](SHA256SUMS), clears macOS quarantine on `bin/blood_cpp`, and runs `blood_cpp selfcheck` across all 15 GGML quantization kernels.

### Option B: Start the OpenAI-Compatible Metal Server

```bash
~/models/glimmer15-blood/scripts/start-server.sh
```

`start-server.sh` automatically selects `16gb`, `32gb`, or `128gb`, or you can override explicitly:

```bash
# Force 32 GB profile (DFlash-2 + 8-client continuous batching + 64K paged KV + 8-slot disk LRU)
~/models/glimmer15-blood/scripts/start-server.sh --profile 32gb

# Force 16 GB profile (11.88 GiB steady-state, on-demand vision, 64K paged KV, 8-slot disk LRU)
~/models/glimmer15-blood/scripts/start-server.sh --profile 16gb

# Force 128 GB profile (DFlash-2 + 8-client continuous batching + 256K paged KV)
~/models/glimmer15-blood/scripts/start-server.sh --profile 128gb

# Use a custom 4-bit GGUF on a 32 GB+ Mac (e.g., UD-Q4_K_XL or INT4-Q4_K)
~/models/glimmer15-blood/scripts/start-server.sh --model /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
```

### Verify Live & Run Native Blood RLM Agent

```bash
# End-to-end live check (/v1/models, streaming tok/s, ipython tool call, on-demand + cached vision)
python3 ~/models/glimmer15-blood/scripts/verify_live.py http://127.0.0.1:8000

# Live-KV multi-turn RLM loop (0 ms re-prefill between sandboxed ipython turns)
~/models/glimmer15-blood/bin/blood_cpp rlm \
  ~/models/glimmer15-blood/gguf/Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf \
  --dflash ~/models/glimmer15-blood/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --prompt prompt.txt --branches 1

# 4-branch parallel shared-prefix rollout with automated execution scoring
~/models/glimmer15-blood/bin/blood_cpp rlm \
  ~/models/glimmer15-blood/gguf/Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf \
  --prompt prompt.txt --branches 4 --temp 0.6
```

---

## All 10 Ported Blood + Metal Components & Their Benefits

Every subsystem of `muse-inference` was re-engineered in Blood (`9,775` lines across 28 `.blood` files), Metal (`3,754` lines across 9 `.metal` shaders), and Objective-C FFI (`309` lines), then tuned with a native Metal KDA judge ([`src/kda_bench.blood`](src/kda_bench.blood), [`docs/metal-kda-skill.md`](docs/metal-kda-skill.md)). See [`REPORT.md`](REPORT.md) for the complete architectural, KDA kernel, and benchmark report.

| # | Component Ported to Blood + Metal | Core Engineering Change | Concrete Benefit on 16 GB & 32 GB Macs |
|---|---|---|---|
| **1** | **Zero-Copy GGUF + Native Blood Binary** (`src/gguf_loader.blood`, `src/model.blood`, `src/main.blood`) | Replaced Python + PyTorch + ExecuTorch with a single **`1.45 MB`** binary using `newBufferWithBytesNoCopy` unified-memory mapping | Cuts cold boot **`21.1 s -> 0.34 s` (`62x`)** and eliminates **`~1.5–2.0 GB`** of Python/PyTorch/MLX runtime RSS |
| **2** | **All-15 GGML Quant Metal Kernels** (`src/kernels/matmul_dec.metal`, `matmul_pre.metal`, `iq_tables.metal`) | Native `simdgroup_matrix` kernels for all 15 GGML types (`Q2_K`..`Q8_0`, `IQ2_S`..`IQ4_NL`, `BF16`/`F16`/`F32`) across `r1`/`r8`/`r16`/prefill | Unlocks **`UD-Q2_K_XL` (`12.44 GB`)** on **16 GB Macs** and `UD-Q4_K_XL` on **32 GB+ Macs** with zero code changes |
| **3** | **Hybrid SWA FP16 Ring + Lazily Paged 256K Global INT4 KV** (`src/graph.blood`, `attn_prefix.metal`, `attn_tail.metal`, `ops.metal`) | 39 SWA layers capped to a fixed 2048-token FP16 ring; 13 Global layers compressed to asymmetric `q4_gs32_zpf16` (`80 B`/tok/head) and lazily paged in `4K`-token slabs | Shrinks 256K-cap boot KV from **`>1.23 GB` -> `114.5 MiB`** (`>1.1 GB` saved), enabling 256K context without upfront OOM |
| **4** | **On-Demand ViT-G/14 Vision Encoder** (`src/vision.blood`, `vision.metal`, `metal_bridge.m`) | Maps `mmproj` (`1.66 GB`) via macOS ImageIO + Lanczos-3 + 50-layer ViT only when an image arrives, then immediately unresidents & releases every Metal buffer via `defer` | Reclaims **`1.55+ GB`** of permanent VRAM during text/coding (**`0 B` decode leak** proven live) |
| **5** | **SHA-256 Vision Embedding Cache** (`src/vision.blood`, `src/server.blood`) | 16-slot host-RAM LRU keyed by `std.crypto.sha256(mmproj_path \|\| raw_bytes)` | Eliminates repeated ViT passes in multi-turn vision chats (**`374 ms` + `1.67 GB` peak -> `0.000 ms` + `0 B` GPU spike**) |
| **6** | **8-Slot Disk-Backed Prefix LRU Cache** (`src/server.blood`, `src/graph.blood`, `src/dflash.blood`) | Serializes live hybrid KV + DFlash context ring to compact `.glmkv`/`.dfkv` files honoring SWA ring headroom | Delivers **128 GB-class 8-slot prefix caching (`97.5%` hit, `15.3 ms` reload, `11.5x` TTFT speedup)** at **`0 B` extra VRAM** |
| **7** | **DFlash-2 Speculative Decoding + `TILES=4` FP32 `r8` + Fused `ingest+propose`** (`src/dflash.blood`, `dflash.metal`, `matmul_dec.metal`) | Shared `token_embd`/`lm_head`, 32-output/TG FP32 `r8` GEMM, and fused single-command-buffer context ingestion + draft proposal | Delivers **`50.6 tok/s`** live streaming decode (**`1.64x`** faster than stock `30.9 tok/s`) with **`128/128` bit-exact** greedy parity |
| **8** | **Multi-Client Continuous Batching (`--max-batch 8`)** (`src/server.blood`) | Non-blocking TCP accept coalescing with compile-time linear FD safety (`blood check`), solo DFlash-2 fast path + 2–8 client shared-prefix `r8` streaming batch loop | Unlocks **8 concurrent SSE streams** on a **32 GB Mac** in `14.13 GiB` (`39.0 tok/s` live SSE, **`97.0 tok/s`** `r8` peak) |
| **9** | **Native BPE Tokenizer, Chat Template & `<atem>` Tool Parser** (`src/tokenizer.blood`, `unicode_tables.blood`, `chat.blood`) | Pure Blood Unicode BPE + Glimmer 1.5 `reasoning_effort` (`low`/`medium`/`high`/`xhigh`) + streaming `<atem:function_calls>` parser | Zero external tokenizer/HTTP dependencies; drop-in OpenAI `/v1/chat/completions` compatibility |
| **10** | **Native Blood RLM Agent & Parallel Branch Controller** (`src/rlm.blood`, `blood_cpp rlm`) | Sandboxed `python3` execution via `std.sys.run_bytes`, zero-re-prefill live-KV tool turns, and `--branches 2..8` shared-prefix parallel rollouts with automated execution scoring | Eliminates Python agent harness overhead and runs 4–8 verified parallel rollouts inside **`~14.1 GiB`** on a **32 GB Mac** |

---

## Rebuilding from Source

Requires the Blood `0.0.22+` compiler and Xcode Command Line Tools on Apple Silicon:

```bash
BLOOD_TOOLCHAIN=0.0.22 blood check
BLOOD_TOOLCHAIN=0.0.22 blood test
BLOOD_TOOLCHAIN=0.0.22 blood build bcpp.main --release -o bin/blood_cpp
./bin/blood_cpp selfcheck
./bin/blood_cpp kda-bench ~/models/glimmer15-blood/gguf/Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf \
  --dflash ~/models/glimmer15-blood/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

## Connecting OpenAI-Compatible Clients

Point **Prime Agent**, **OpenResearch**, **OpenCode**, **T3 Code**, **VS Code**, **Cursor**, or `curl` at:

- **Base URL:** `http://127.0.0.1:8000/v1`
- **Model ID:** `muse-glimmer-1.5-30b-rlm`
- **API Key:** `local`

## Attribution & License

- **Base Model, DFlash-2 Drafter & Vision Projector:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (Meta).
- **Dynamic 2-bit XL GGUF Quantization:** [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF).
- **Hugging Face Self-Contained Bundle:** [`ric-fulop/MIT-CBA-Glimmer15-Blood`](https://huggingface.co/ric-fulop/MIT-CBA-Glimmer15-Blood).
- **Code & Scripts:** Apache-2.0 (see [`LICENSE`](LICENSE)).
