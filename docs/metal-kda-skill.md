# Apple Silicon Metal KDA Skill (`Glimmer15-Blood`)

Empirically verified optimization laws from our Metal Kernel Design Agent (KDA, arXiv:2612.38337) pass on Apple Silicon GPUs (Metal 3.2, M5 Max) over quantized GGML LLM workloads (`Muse-Glimmer-1.5-30B-UD-Q2_K_XL` + `DFlash-2`).

## 1. Measurement & Roofline Rules
- **Measure GPU hardware time (`MTLCommandBuffer.GPUStartTime..GPUEndTime`)**, never host wall clock alone, via the native Blood judge (`./bin/blood_cpp kda-bench MODEL --dflash DFLASH`).
- **Always validate end-to-end with interleaved A-B-B-A paired benchmarks** against an untouched baseline binary to cancel macOS DVFS / thermal / battery clock drift.
- **Profile weight format distribution first:** In `UD-Q2_K_XL`, four formats cover `98.5%` of weights (`IQ3_S` 61.5%, `Q4_K` 21.3%, `IQ3_XXS` 9.9%, `IQ2_S` 5.8%).

## 2. Empirically Proven Wins on Apple Silicon Metal

### A. Hardware `simdgroup_matrix` + Precision Stratification (`r8` / `r16` / `r16h`)
- **Hardware MMA is mandatory for `N >= 8` rows:** Register-only scalar FMA regresses `lm_head r8/r1` from `2.82x` to `4.71x` due to register spills and ALU throughput limits.
- **Target 30B `r8` & `r16` MUST stay FP32 (`simdgroup_float8x8`):** `simdgroup_half8x8` (`rel_err ~ 2e-4`) drifts on greedy decoding around token ~12 across 52 layers and fails 16-agent parity (`scheduler_tests.blood`). FP32 `simdgroup_float8x8` achieves `rel_err ~ 5e-7` and **`128/128` exact bit-for-bit greedy parity** + **`38/38` `blood test`**.
- **DFlash-2 speculative drafter `r16h` (`simdgroup_half8x8 -> float8x8`) is 100% lossless & `2.24x–2.74x` faster:** Because target FP32 verification guarantees lossless output, `mul_mm_dec_r16h` (`S=4`, `128` threads, `TILES=4`, double-buffered `half4` SMEM = `5,120 B`, `3.2x` smaller than baseline's `16,384 B`) gives **`2.24x–2.74x`** faster DFlash-2 GEMMs with zero quality loss.
- **SMEM-minimal FP32 `r16` (`4,608 B`):** Reusing `smem.out[4][4][64]` across batch `0..7` and `8..15` shrinks target 16-agent `r16` SMEM from `16,384 B` to `4,608 B` (`3.55x` smaller -> 6 TGs = 24 SGs per 32 KB SMEM).

### B. Non-GEMM Bottlenecks & Operator Fusions
- **2-Stage Parallel Exact `dflash_topk16` (`34x–60x` faster, bit-exact):** Replace 1-TG-per-row 16-pass scans (`7` TGs over `202,048` logits) with `dflash_topk16_part` (`127` parts x `7` rows = `889` TGs, single DRAM pass into `6.4 KB` SMEM, O(1) `-INFINITY` masking) + `dflash_topk16_merge`. Measured **`5.93–10.32 ms -> 0.17–0.23 ms [PASS exact]`**.
- **Flash-SplitK `dflash_attn_swa` (`~3.1x` faster):** Launch `[(T+1)/2, H, 1]` with `128` threads (`4` SGs/TG): each TG processes 2 query tokens `(t0, t1)` reusing every `k_ring`/`v_ring` `half4` load 2x, 4 SGs split the 2048-token SWA ring in parallel with **zero inner-loop barriers**, split ring segments (eliminating `% swa_win`), native `exp2`, and a single final online-softmax merge barrier. Measured **`2.79 ms -> 0.86–0.97 ms/layer`**.
- **Low-register Norm/Residual Fusions:**
  - `post_norm_add_rms_norm` caches `n_embd/4/256 <= 7` `float4` values per thread in registers across all 3 passes, eliminating **104 dispatches + 104 GPU barriers + 104 hidden-state DRAM roundtrips** per 52-layer forward pass.
  - `DFlash.add_rms_norm` eliminates **10 dispatches + 10 barriers** per draft proposal across all 5 layers.

## 3. Empirically Rejected Pitfalls (Do NOT Repeat)
1. **Fusing `ffn_gate + ffn_up + swiglu` (`mul_mm_dec_swiglu`) regresses 8–16%:** Doubling live `simdgroup_matrix` accumulators (`4 -> 8` tiles = 64 FP32 regs/thread) + dual quant LUT state spills registers and halves occupancy, while only saving 0.14–1.1% intermediate DRAM vs 74–114 MB weight reads. Separate concurrent `ffn_gate` + `ffn_up` + lightweight `swiglu` is strictly faster (`r16: 3.63ms unfused vs 4.22ms fused`).
2. **256-elem super-block K-split causes 23% SG load imbalance on `n_in=6656`:** `6656 / 256 = 26` super-blocks across `S=8` SGs gives 2 SGs 4 super-blocks and 6 SGs 3 (`4 / 3.25 = 1.23x` tail stall). Always split by 32-elem blocks (`6656 / 32 = 208`, exact `26.0` blocks/SG!).
3. **Manual 4x unrolling / hoisting `wrow[4]` pointers hurts occupancy on complex IQ kernels:** Adds 8–12 live 32-bit registers and quadruples I-cache footprint inside `IQ3_S`/`IQ2_S` loops.
4. **Bit-shift/XOR sign extraction in `PreIQ3_S`/`PreIQ2_S` is slower than Metal `select`:** Apple GPU executes scalar `select` (`(signs & mask) ? -1.0f : 1.0f`) in 1 cycle, whereas `uint4` shift/AND/XOR emits 24 extra scalar ALU ops per 8 weights.
5. **Under-threading SMEM (`S=2` or `S=4` with `9–16 KB` SMEM):** Cuts resident SGs per 32 KB SMEM from 24 down to 4–12, regressing Q4_K GEMMs (`lm_head`, `attn_q`).

## 4. KDA Acceptance Gate
Every candidate kernel MUST pass all 5 gates:
1. `BLOOD_TOOLCHAIN=0.0.22 blood check` (0 errors, linear FD/resource safety)
2. `BLOOD_TOOLCHAIN=0.0.22 blood test` (`38/38` passed, including 16-agent parity)
3. `./bin/blood_cpp selfcheck` (all 15 GGML quant types x `r1`/`r8`/`r16`/`r16h`/prefill)
4. `./bin/blood_cpp kda-bench` (`rel_err <= 2e-3` on every real tensor + exact `df.topk16`)
5. Interleaved A-B-B-A 128-token greedy parity + `python3 scripts/verify_live.py` (`ALL_LIVE_CHECKS_PASSED`).
