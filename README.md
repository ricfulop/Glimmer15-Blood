# Glimmer15-Blood

**A `1.6 MB` native Blood + Apple Metal 4 inference engine for Muse Glimmer 1.5 30B (Metal 4 Neural Accelerators + 16-node DDTree/Zero-Entropy/AdaSpark/GaaD DFlash-2 + `D-Cut` batched speculation + SAW-INT4 FWHT 256K paged KV + multimodal ViT-G/14 + 8-client continuous batching + native RLM agent) on Apple Silicon.**

- **Self-Contained GGUF Bundle & Model Card on Hugging Face:** [`ric-fulop/MIT-CBA-Glimmer15-Blood`](https://huggingface.co/ric-fulop/MIT-CBA-Glimmer15-Blood)
- **`1.64x` faster streaming decode & up to `1.76x` over baseline DFlash-2:** **`50.6 tok/s`** pure decode (`48.1 tok/s` end-to-end) vs. stock `muse-inference`'s `30.9 tok/s` (`27.7–29.4 tok/s` e2e), plus **`+25.5%` to `+55.1%`** faster greedy decode (`26.07 tok/s` vs. `16.81 tok/s` linear-7, **`128/128` bit-exact**) and **`1.76x`** faster stochastic `T=0.7` decode (`28.07 tok/s` vs. `15.92 tok/s`) via 16-node DDTree + Zero-Entropy (`ZE`/`MZE`) speculative decoding.
- **`2.50x` faster 1K prefill & `1.27x` faster ViT-G/14 vision on M5+ (Metal 4 Neural Accelerators, `BaseRT-M5` / arXiv:2607.19438):** Auto-detected on `MTLGPUFamilyApple10` (M5 & forward-compatible M6/Apple11+, with automatic Metal 3.2 fallback on M1–M4 or `GLIMMER_DISABLE_METAL4=1`). SLC-striped dequant-once + `mpp::tensor_ops::matmul2d` boosts 1K prefill **`67.6 -> 169.4 tok/s`** (`18.67 s -> 7.45 s`), M=512 prefill GEMMs **`3.59x–3.71x`** (`10.92–12.86 TFLOP/s`), and ViT-G/14 vision encoding **`2813 -> 2215 ms`** (`0 B` persistent VRAM).
- **`62x` faster cold server boot:** **`0.34 s`** (`0.94 s` cold filesystem cache) vs. stock's `21.1 s` via zero-copy `newBufferWithBytesNoCopy` unified-memory GGUF mapping.
- **`-4.8 GB` (`-24%`) lower memory & dedicated 16 GB Mac Edition:** **`10.24 GiB`** steady-state on **16 GB Macs** via the dedicated 16 GB Edition (`UD-IQ2_XXS` + `--prefill-chunk 128`, staying **`>400 MiB` below macOS's `10.67 GiB` Metal working-set limit** with zero swap thrashing), **`14.13 GiB`** full server on **24 GB / 32 GB / 64 GB / 128 GB Macs** (vs. stock's `19.94 GB` RSS) — with **full 50-layer ViT-G/14 vision (`0 B` persistent decode VRAM)**, **SHA-256 `VisionCache` (`0.000 ms` repeat turns)**, **256K lazily paged Global INT4 KV (`114.5 MiB` idle at boot)**, **8-slot disk prefix LRU (`0 B` extra VRAM)**, **8-client continuous batching**, and a **native Blood RLM agent**.
- **Zero Python / PyTorch / ExecuTorch runtime dependencies:** Single `1.6 MB` macOS `arm64` binary ([`bin/blood_cpp`](bin/blood_cpp)) compiled from `17,395` lines (`12,743` Blood + `4,306` Metal + `346` Obj-C FFI).
- **16-Node DDTree/PRESTO + Zero-Entropy + AdaSpark + Grammar-as-a-Drafter (`GaaD`) + `D-Cut` + SAW-INT4 FWHT (`arXiv:2604.12989`, `2604.19157`, `2607.14647`, `2607.22634`, `2610.05774`, `2611.28349`, `2612.25280`):** Runs on **every Apple Silicon Mac (M1–M6)**. Combines confidence-adaptive 16-node draft trees, Zero-Entropy (`--spec-mode ze`/`mze`) verification, prompt/history n-gram grafting + EMA adaptive width (**`2.66x`** vs. `r1`, **`+32.3%` tok/cycle** `8.06` vs. `6.09`, **`130/130` exact** on code edits), `<atem:function_calls>` + strict RFC 8259 JSON grammar drafting with `lm_head` skip (**`+10.1%` tool-call acceptance** `6.36 -> 7.00 tok/cycle`, **100% valid JSON**), `D-Cut` multi-client batched speculative decode (**`1.38x–1.75x` fewer GPU steps**), and register-only group-local 32-dim FWHT rotation on Global INT4 KV (**`>4x` lower outlier L2 MSE** at `~0%` overhead).
- **Metal KDA Kernel Optimizations (arXiv:2612.38337):** Native Blood GPU contract runner (`./bin/blood_cpp kda-bench`), **`34x–60x`** faster 2-stage parallel exact `dflash_topk16`, **`~3.1x`** faster Flash-SplitK `dflash_attn_swa`, **`2.24x–2.74x`** faster FP16-MMA `mul_mm_dec_r16h` DFlash-2 drafter GEMMs, and fused `post_norm_add_rms_norm` (-104 dispatches/pass) — verified with **`128/128` exact parity** and **`48/48` unit tests**.

---

## Performance Improvements vs. Stock `muse-inference`

Measured on **Apple M5 Max (128 GB Unified Memory)** against the official `muse-inference` stack and live verification suite (`verify_live.py` -> `ALL_LIVE_CHECKS_PASSED`):

| Metric | Stock `muse-inference` (`model.pte` 8da4w) | `Glimmer15-Blood` (`UD-Q2_K_XL` + DFlash-2) | Improvement vs. Stock |
|---|---:|---:|---|
| **Binary / Runtime Footprint** | Python + PyTorch + ExecuTorch + Helion | **`1.6 MB`** single native binary (`blood_cpp`) | Zero runtime dependencies |
| **Cold Server Boot** (`--mmproj --dflash --max-batch 8`) | `21.1 s` | **`0.34 s`** (`0.94 s` cold FS cache) | **`62x` faster** (`22x` cold FS) |
| **Steady-State Memory** (Full server: LLM + DFlash-2 + KV + 8-batch) | `19.94 GB` RSS | **`14.13 GiB`** (`10.24 GiB` 16 GB Edition) | **`-4.8 GB` (`-24%`)** |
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

> **Quantization Note:** Stock `muse-inference` uses Meta's `17.9 GB` `model.pte` (`8da4w`). For **24 GB+ Macs**, the default bundle ships Unsloth's `12.44 GB` `Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf` paired with Meta's `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.88 GB`) and `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`1.66 GB`). For **16 GB Macs**, the dedicated **16 GB Edition** (`./scripts/install-16gb.sh`) pairs Unsloth's **`10.00 GiB`** `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` with `--prefill-chunk 128` to stay safely below macOS's `10.67 GiB` Metal working-set limit (`10.24 GiB` total GPU alloc). `blood_cpp` natively compiles and verifies **all 17 GGML quantization formats** (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, plus `Q2_K`/`Q3_K` token embeddings), so 32 GB+ Mac users can also drop in any 4-bit checkpoint (such as `UD-Q4_K_XL` or `INT4-Q4_K`) via `--model` with zero recompilation.

### Metal 4 Neural Accelerators + 16-Node DDTree + Zero-Entropy (`ZE`/`MZE`) Benchmarks

Measured back-to-back on **Apple M5 Max** (30B `UD-Q2_K_XL` + DFlash-2 `Q4_K` + ViT-G/14) against the prior KDA Metal 3.2 baseline (`c317937`):

| Benchmark | Prior Baseline (`c317937` Metal 3.2 + DF7) | New (Metal 4 NAX + DDTree-16 + ZE/MZE) | Speedup / Parity |
|---|---:|---:|---|
| **Prefill GEMM `M=512` (`blk0.attn_q` Q4_K)** | `8.05 ms` (`3.47 TFLOP/s`) | **`2.17 ms` (`12.86 TFLOP/s`)** | **`3.71x`** (`rel_err = 3.04e-4`) |
| **Prefill GEMM `M=512` (`blk0.ffn_down` IQ3_S)** | `44.74 ms` (`3.04 TFLOP/s`) | **`12.47 ms` (`10.92 TFLOP/s`)** | **`3.59x`** (`rel_err = 2.74e-4`) |
| **End-to-End 1K Prefill (`1,262` tokens)** | `18.67 s` (`67.6 tok/s`) | **`7.45 s` (`169.4 tok/s`)** | **`2.50x`** (bit-deterministic `0.000e+00`) |
| **ViT-G/14 Vision Encode (`560x560` -> `400` toks)** | `2,813.1 ms` | **`2,214.8 ms`** | **`1.27x`** (`-598 ms`, `0 B` leak) |
| **Greedy Decode — General Prompt (`128` tok)** | `18.31 tok/s` (`mean_acc = 6.68`) | **`22.97 tok/s` (`mean_acc = 10.58`)** | **`+25.5%`** vs. DF7 (**`3.52x`** vs. `r1`), **`128/128` exact** |
| **Greedy Decode — Code Prompt (`128` tok)** | `16.81 tok/s` (`mean_acc = 5.77`) | **`26.07 tok/s` (`mean_acc = 10.58`)** | **`+55.1%`** vs. DF7 (**`3.79x`** vs. `r1`), **`128/128` exact** |
| **Stochastic `T=0.7` — Code Prompt (`128` tok)** | `15.92 tok/s` (`std`, `mean_acc = 5.08`) | **`28.07 tok/s` (`mze`, `mean_acc = 10.58`)** | **`1.76x`** vs. `std` DF7 (**`4.07x`** vs. `r1`) |

New CLI flags supported in `generate`, `serve`, and `rlm`:
- `--dflash-tree 16` (default `16`, `0` for linear chain) and `--dflash-draft 15` (auto-defaults to `15` when `tree > 8`, `7` otherwise).
- `--spec-mode ze|mze|std` (default `ze` — lossless Zero-Entropy verification; `mze` maximizes stochastic acceptance; `std` classic rejection sampling).
- `GLIMMER_DISABLE_METAL4=1` forces Metal 3.2 fallback for A/B testing (M1–M4 Macs auto-select Metal 3.2; M5/M6+ auto-enable Metal 4 NAX).

### Grammar-as-a-Drafter (`GaaD`), AdaSpark + `D-Cut`, and SAW-INT4 FWHT Pass

Measured on **Apple M5 Max** on top of the Metal 4 NAX + DDTree-16 baseline (`f016d6f`):

| Upgrade | Where | Measured Impact |
|---|---|---|
| **AdaSpark** (`arXiv:2610.05774`) | Prompt/history 5/4/3/2-gram grafting into DDTree-16 + online EMA width (`r16 <-> r8`) (`src/dflash.blood`) | Code-edit A/B: **`2.66x`** vs. `r1` (`130/130` bit-exact), **`+32.3%` tok/cycle** (`8.06` vs. `6.09`) & **`-15.4%` decode latency** vs. linear DFlash |
| **`D-Cut` Batched Speculation** (`arXiv:2607.14647`) | Burst suffix prefill + `W = 2..4` draft tokens/client packed into `r8`/`r16` verify in `serve` (`src/server.blood`, `src/graph.blood`, `attn_tail.metal`) | Concurrent SSE (`--max-batch 8`): **`1.75x` fewer GPU steps** (2-client: `223` vs. `~390`) & **`1.38x` fewer** (3-client: `282` vs. `~390`); bit-exact GPU test parity vs. `r1` |
| **Grammar-as-a-Drafter (`GaaD`)** (`arXiv:2611.28349`) | `<atem:function_calls>` + JSON schema drafter, RFC 8259 enforcement (`response_format: json_object`/`json_schema`), `lm_head` skip on forced spans (`src/grammar.blood`, `src/dflash.blood`, `src/server.blood`, `src/rlm.blood`) | Live `ipython` tool call: **`+10.1%` acceptance** (`6.36 -> 7.00 tok/cycle`, `10` vs. `11` cycles); **100% valid RFC 8259 JSON** (`json.loads` pass) |
| **SAW-INT4 Group-Local FWHT** (`arXiv:2604.19157`) | Register-only 32-dim FWHT (`I_4 ⊗ H_32 / √32`, 5 SIMD32 XOR butterflies, 0 B SMEM) on Global INT4 `Q` & `K` (`src/kernels/ops.metal`, `GLMKV002`) | **`>4x` lower L2 quantization MSE** on outlier Global INT4 keys at **`~0%` runtime cost** while preserving per-band RoPE FP16 scales & bit-exact `V` |

---

## 16 GB, 24 GB & 32 GB Mac Comparison: Stock vs. `Glimmer15-Blood`

| Capability / Resource | 16 GB Mac — Stock `muse-inference` | 16 GB Mac — `Glimmer15-Blood` **16 GB Edition** | 24 GB / 32 GB Mac — Stock (`serve-32gb.toml`) | 24 GB / 32 GB Mac — `Glimmer15-Blood` |
|---|---|---|---|---|
| **Runs 30B Locally?** | **No (OOM / swap thrash)** — `model.pte` alone is `17.9 GB` (`~19.9 GB` RSS); 16 GB Macs are relegated to remote thin clients | **Yes — zero swap thrash!** **`10.24 GiB`** (`10.26 GiB` M5) steady-state GPU alloc via `UD-IQ2_XXS` (`10.00 GiB`) + `--prefill-chunk 128` (**`>400 MiB` below macOS's `10.67 GiB` Metal working-set limit**) | **Tight on 32 GB / OOM on 24 GB** — `~19.0–19.5 GB` RSS leaves `~12 GB` on 32 GB | **Yes (huge headroom)** — **`14.13 GiB`** with `UD-Q2_K_XL` + DFlash-2 + 4-batch (24 GB) / 8-batch (32 GB) + paged KV + 8-slot disk LRU |
| **Max Context Window** | N/A | **32K** (`16.3 MiB` boot Global INT4 KV, `4,096` tail, lossless FP16 SWA ring; `10.35 GiB` at full 32K) | **128K** (static KV allocation) | **32K (24 GB) / 64K–256K (32 GB+)** (`114.5 MiB` idle KV at 256K cap; lazily paged in 4K slabs) |
| **Concurrent Clients / Agents** | N/A | `1` solo (`--max-batch 1`, `--prefill-chunk 128`) | **Locked to `concurrency = 1`** (no parallel `rlm.spawn_many`) | **Up to `4` (24 GB) / `8` (32 GB+) concurrent SSE streams / parallel RLM branches** |
| **Multi-Turn Prefix Cache** | N/A | **4-slot Disk LRU** (`0 B` VRAM, `97.5%` hit, `15.3 ms` reload) | **Locked to `prefix_cache_entries = 1`** (helper calls evict active chat) | **8-slot Disk LRU** (`0 B` VRAM, `97.5%` hit, `11.5x` faster TTFT) |
| **Multimodal Vision (ViT-G/14)** | N/A (`mmproj` baked into `.pte`) | Optional (`--with-mmproj`, on-demand `0 B` idle VRAM) | Permanently occupies `~1.55 GB` inside `model.pte` even for text-only coding | **On-Demand ViT-G/14 (`0 B` decode VRAM)** + **SHA-256 `VisionCache` (`0.000 ms`, `0 B` spike)** |
| **Speculative Decoding (`DFlash-2`)** | N/A | Off by default to stay under `10.67 GiB` (`--with-dflash` optional if raising `iogpu.wired_limit_mb`) | Included (`30.9 tok/s` on M5 Max) | **Included on 24 GB+ Macs** (`50.6 tok/s` on M5 Max, `1.64x` faster) |
| **Cold Boot Time** | N/A | **`0.34–0.94 s`** (zero-copy `mmap`) | `21.1 s` (Python + PyTorch + ExecuTorch) | **`0.34 s`** (`62x` faster) |
| **4-Bit (`UD-Q4_K_XL` ~17.5 GB) Option** | N/A | N/A (weights exceed 16 GB) | `~19.5 GB` RSS (1 client, 1 prefix slot) | **Fits comfortably on 32 GB** (`~18.5–19.5 GB` with `0 B` idle vision, `115 MiB` idle KV, 8-slot disk LRU) |

---

## Quickstart & Install Instructions (Apple Silicon macOS)

Zero Python, zero PyTorch, zero Unsloth, and zero `huggingface_hub` required — pick whichever workflow you prefer. Every option automatically detects your Mac's unified memory (**16 GB**, **24 GB**, **32 GB**, or **64–128 GB**), picks the right quantization and engine config, and exposes **both OpenAI (`/v1/*`) and Ollama (`/api/*`) APIs** simultaneously.

### Option 1: Native macOS Menu Bar App (`Glimmer15-Blood.dmg`, `2.1 MB`) — Zero Terminal

Download [`Glimmer15-Blood.dmg`](https://github.com/ricfulop/Glimmer15-Blood/releases/latest/download/Glimmer15-Blood.dmg) (also hosted on [Hugging Face](https://huggingface.co/ric-fulop/Glimmer15-Blood/resolve/main/Glimmer15-Blood.dmg)), drag **Glimmer15-Blood** into **Applications**, and launch it:
- Auto-detects Apple Silicon GPU, unified memory, and macOS Metal working-set limit (`10.67 GiB` on 16 GB Macs).
- One-click **Download & Start** with native progress bar and SHA-256 verification (pulls `UD-IQ2_XXS` for 16 GB Macs or `UD-Q2_K_XL` + DFlash-2 + Vision for 24 GB+ Macs).
- Live GPU memory gauge (`gpu_alloc / working_set`), **Ollama Auto-Discovery (port 11434)** toggle, **Launch at Login**, and one-click **Setup OpenCode**.

*(First launch note: the `.app` is ad-hoc signed; if macOS prompts, right-click → Open or run `xattr -dr com.apple.quarantine /Applications/Glimmer15-Blood.app`.)*

### Option 2: Homebrew + `brew services` (Closest to Ollama CLI)

```bash
brew install ricfulop/tap/glimmer15-blood

# Auto-downloads optimal quant for your Mac (16 / 24 / 32 / 128 GB) & starts OpenAI + Ollama APIs
glimmer15-blood up --ollama

# Auto-configure OpenCode (~/.config/opencode/opencode.json)
glimmer15-blood setup-opencode

# Check live GPU allocation, quant, and endpoints (or run as a background macOS service)
glimmer15-blood status
brew services start glimmer15-blood
```

### Option 3: Dedicated 16 GB Mac Edition (`10.24 GiB` GPU Footprint — Zero Swap Thrash)

On 16 GB Apple Silicon Macs, macOS caps the default Metal GPU working set (`recommendedMaxWorkingSetSize`) at **`10.67 GiB`** (`2/3` of RAM). Standard `12.44 GB` `UD-Q2_K_XL` weights exceed that ceiling and trigger Metal page-table thrashing on every token.

The **16 GB Edition** fixes this by combining:
1. Native Metal kernels for Unsloth's **`10.00 GiB`** `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` (`IQ2_XXS`, `IQ2_XS`, `Q3_K`/`Q2_K` embeddings).
2. An automatic low-memory engine diet (`--prefill-chunk 128` cuts activation scratch `189.8 -> 48.2 MiB`; slimmed `24 MB` M5 NAX scratch; `4K`-paged Global INT4 KV; lossless FP16 SWA ring; `4,096`-token single-turn generation).

Total GPU allocation is **`10.24 GiB` on M1–M4** (`10.26 GiB` on M5) at boot and **`10.35 GiB` at full 32K context** — staying **`>320–430 MiB` below `10.67 GiB`** with no `sudo sysctl` tweaks needed.

```bash
# One-line zero-Python install (uses hf CLI if present, else resumable curl)
curl -fsSL https://raw.githubusercontent.com/ricfulop/Glimmer15-Blood/main/scripts/install-16gb.sh | bash

# Launch 16 GB Edition server (add --ollama to also expose port 11434)
~/models/glimmer15-blood/scripts/start-server-16gb.sh --ollama
```

> Pass `--with-mmproj` to include on-demand ViT-G/14 vision (`0 B` idle VRAM).

### Option 4: Standard Shell Installer (Auto-Detects 16 / 24 / 32 / 64–128 GB)

```bash
git clone https://github.com/ricfulop/Glimmer15-Blood.git
cd Glimmer15-Blood
./scripts/install.sh
```

What `scripts/install.sh` does automatically:
1. Detects your Mac's unified memory (`16 GB`, `24 GB`, `32 GB`, or `64–128 GB`).
2. On **16 GB Macs**, installs the **16 GB Edition** (`Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf`, `10.00 GiB` from Unsloth); on **24 GB+ Macs**, downloads `Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf`, `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, and `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from [`ric-fulop/MIT-CBA-Glimmer15-Blood`](https://huggingface.co/ric-fulop/MIT-CBA-Glimmer15-Blood) into `~/models/glimmer15-blood` (using `hf` if installed, or built-in resumable `curl` with zero Python).
3. Verifies every downloaded file against [`SHA256SUMS`](SHA256SUMS), clears macOS quarantine on `bin/blood_cpp`, and runs `blood_cpp selfcheck` across all 17 GGML quantization kernels.

### Launching Manually & Ollama Auto-Discovery

```bash
# Auto-selects 16gb / 24gb / 32gb / 128gb (add --ollama for simultaneous port 11434 discovery)
~/models/glimmer15-blood/scripts/start-server.sh --ollama

# Or force a specific profile:
~/models/glimmer15-blood/scripts/start-server-16gb.sh                   # 16 GB Edition (10.24 GiB)
~/models/glimmer15-blood/scripts/start-server.sh --profile 24gb         # 24 GB (DFlash-2 + 4-batch)
~/models/glimmer15-blood/scripts/start-server.sh --profile 32gb         # 32 GB (DFlash-2 + 8-batch + 64K)
~/models/glimmer15-blood/scripts/start-server.sh --profile 128gb        # 64–128 GB (DFlash-2 + 8-batch + 256K)

# Custom 4-bit GGUF on 32 GB+ Macs (e.g., UD-Q4_K_XL or INT4-Q4_K)
~/models/glimmer15-blood/scripts/start-server.sh --model /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
```

Every running server exposes both:
- **OpenAI API (`http://127.0.0.1:8000/v1`)**: `GET /v1/models`, `POST /v1/chat/completions` (SSE + JSON, tools, reasoning, vision).
- **Ollama API (`http://127.0.0.1:8000/api/*` and optional `http://127.0.0.1:11434`)**: `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat` (NDJSON streaming + JSON, thinking, tools) — so **Open WebUI, Zed, Continue, Cline, Raycast, and Enchanted** auto-discover `muse-glimmer-1.5-30b-rlm:latest` while running 100% on our Blood + Metal 4 engine!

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

Every subsystem of `muse-inference` was re-engineered in Blood (`12,743` lines across 29 `.blood` files), Metal (`4,306` lines across 9 `.metal` shaders), and Objective-C FFI (`346` lines), then tuned with a native Metal KDA judge ([`src/kda_bench.blood`](src/kda_bench.blood), [`docs/metal-kda-skill.md`](docs/metal-kda-skill.md)), Metal 4 Neural Accelerator kernels, 16-node DDTree/Zero-Entropy/AdaSpark/GaaD speculative decoding, `D-Cut` batched speculation, and SAW-INT4 FWHT KV rotation. See [`REPORT.md`](REPORT.md) for the complete architectural, KDA kernel, and benchmark report.

| # | Component Ported to Blood + Metal | Core Engineering Change | Concrete Benefit on 16 GB & 32 GB Macs |
|---|---|---|---|
| **1** | **Zero-Copy GGUF + Native Blood Binary** (`src/gguf_loader.blood`, `src/model.blood`, `src/main.blood`) | Replaced Python + PyTorch + ExecuTorch with a single **`1.45 MB`** binary using `newBufferWithBytesNoCopy` unified-memory mapping | Cuts cold boot **`21.1 s -> 0.34 s` (`62x`)** and eliminates **`~1.5–2.0 GB`** of Python/PyTorch/MLX runtime RSS |
| **2** | **All-17 GGML Quant Metal Kernels** (`src/kernels/matmul_dec.metal`, `matmul_pre.metal`, `ops.metal`, `iq_tables.metal`) | Native `simdgroup_matrix` kernels for all 17 GGML types (`Q2_K`..`Q8_0`, `IQ2_XXS`/`IQ2_XS`/`IQ2_S`..`IQ4_NL`, `BF16`/`F16`/`F32`) across `r1`/`r8`/`r16`/prefill + `Q2_K`/`Q3_K` embeddings | Unlocks **`UD-IQ2_XXS` (`10.00 GiB`)** on **16 GB Macs** (`10.24 GiB` total), `UD-Q2_K_XL` on **24 GB+**, and `UD-Q4_K_XL` on **32 GB+ Macs** with zero code changes |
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

## Connecting OpenAI- or Ollama-Compatible Clients

- **OpenCode:** run `glimmer15-blood setup-opencode` (or click **Setup OpenCode** in the menu bar app).
- **OpenAI-compatible clients** (**Prime Agent**, **OpenResearch**, **OpenCode**, **T3 Code**, **VS Code**, **Cursor**, `curl`):
  - **Base URL:** `http://127.0.0.1:8000/v1`
  - **Model ID:** `muse-glimmer-1.5-30b-rlm`
  - **API Key:** `local`
- **Ollama-compatible clients** (**Open WebUI**, **Zed**, **Continue**, **Cline**, **Raycast**, **Enchanted**):
  - Start with `--ollama` (or enable **Ollama Auto-Discovery** in the menu bar app) -> auto-detected at `http://127.0.0.1:11434` as `muse-glimmer-1.5-30b-rlm:latest` (also available on `http://127.0.0.1:8000/api/*`).

## Attribution & License

- **Base Model, DFlash-2 Drafter & Vision Projector:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (Meta).
- **Dynamic 2-bit XL GGUF Quantization:** [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF).
- **Hugging Face Self-Contained Bundle:** [`ric-fulop/MIT-CBA-Glimmer15-Blood`](https://huggingface.co/ric-fulop/MIT-CBA-Glimmer15-Blood).
- **Code & Scripts:** Apache-2.0 (see [`LICENSE`](LICENSE)).
