# Strix Halo (`gfx1151`) & Radeon AI PRO R9700 (`gfx1201`) Test Notes

This document summarizes PopSieve validation, offline model analysis, and end-to-end speculative decoding benchmarks conducted on a dual-GPU Strix Halo + R9700 Linux workstation (`ROCm 7.2.3`, Clang 22, GCC 15.2).

---

## 1. Test Hardware

| Device | Architecture | Memory / Cache | Role |
| --- | --- | --- | --- |
| **AMD Radeon AI PRO R9700** | RDNA 4 (`gfx1201`, Wave32) | 32 GiB GDDR6 (~640 GB/s), 64 MiB Infinity Cache (L3) | Standalone discrete GPU tests (`Inkling-2-Mini` DFlash2 & DSpark) |
| **AMD Radeon 8060S (Strix Halo APU)** | RDNA 3.5 (`gfx1151`, Wave32) | 128 GiB LPDDR5X unified (108 GiB GPU), 32 MiB MALL | Standalone PopSieve HIP PoC, `Qwen3.8-27B` DFlash2, `gufo` DFlash2 |
| **AMD Ryzen AI Max+ 395 (Zen 5)** | x86-64 AVX2/AVX-512 | 16C/32T | PopSieve C99 reference & AVX2 CPU SIMD benchmarks |

---

## 2. Standalone PopSieve Silicon Benchmarks (`gfx1151` & Zen 5)

All C99 reference unit tests, Python GGUF/Hadamard tests, AVX2 CPU SIMD parity tests, and HIP GPU parity tests (`ARCH=gfx1151`) passed with **100% bit-exact parity** (1b/2b weights, 2–4b activations, `full`/`dyn_x`/`static_w`/`hybrid`, `Q8_0`/`F32`, `N=11`, `r=1..2`, OOB/zero/NaN/Inf, `K=173/16384`, Hadamard `K=2048/2304`).

### Strix Halo GPU (`gfx1151`, `bench_hip_gfx1151`)

**Inkling-2-Mini (`V = 201,024`, `K = 2,304`, `Q8_0 = 469.3 MiB`, `r = 2`, `M = 1,572`):**

| Config | S1 Bytes | `N = 1` S1 / S2 / Total (µs) | `N = 8` S1 / S2 / Total (µs) | S1 Eff BW (`N=1`) |
| --- | ---: | ---: | ---: | ---: |
| `1b / 3b@3s / full` | 56.0 MiB | 303.5 / 67.3 / **370.8** | 564.5 / 194.7 / **759.2** | 193.6 GB/s |
| `1b / 4b@6s / full` | 56.0 MiB | 306.6 / 67.2 / **373.7** | 622.7 / 195.1 / **817.9** | 191.7 GB/s |
| **`1b-Had / 3b@3s / full`** | **56.0 MiB** | **309.0 / 67.1 / 376.0** | **568.4 / 195.8 / 764.2** | **190.2 GB/s** |
| **`1b-Had / 4b@4s / full`** | **56.0 MiB** | **311.3 / 66.9 / 378.2** | **631.1 / 196.8 / 827.9** | **188.7 GB/s** |
| `1b / 3b@3s / 50% dyn_x` | 28.4 MiB | 137.6 / 59.5 / **197.2** | 397.7 / 194.3 / **592.0** | 216.4 GB/s |
| `2b / 4b@6s / 50% dyn_x` | 56.8 MiB | 304.7 / 66.9 / **371.6** | 566.7 / 195.9 / **762.7** | 195.4 GB/s |
| `2b / 4b@6s / full` | 112.1 MiB | 557.4 / 67.5 / **624.9** | 915.3 / 196.4 / **1111.7** | 210.8 GB/s |

**Qwen4-35B-A3B (`V = 248,320`, `K = 2,048`, `Q8_0 = 515.3 MiB`, `r = 2`, `M = 1,940`):**

| Config | S1 Bytes | `N = 1` S1 / S2 / Total (µs) | `N = 8` S1 / S2 / Total (µs) | S1 Eff BW (`N=1`) |
| --- | ---: | ---: | ---: | ---: |
| `1b / 3b@3s / full` | 61.6 MiB | 335.9 / 71.7 / **407.5** | 624.2 / 206.4 / **830.6** | 192.2 GB/s |
| **`1b-Had / 3b@3s / full`** | **61.6 MiB** | **339.4 / 71.9 / 411.3** | **629.8 / 206.6 / 836.4** | **190.2 GB/s** |
| **`1b-Had / 4b@4s / full`** | **61.6 MiB** | **342.0 / 71.8 / 413.8** | **701.2 / 207.3 / 908.5** | **188.8 GB/s** |
| `1b / 3b@3s / 50% dyn_x` | 31.3 MiB | 164.0 / 66.5 / **230.4** | 436.1 / 204.2 / **640.4** | 199.9 GB/s |
| `2b / 4b@6s / full` | 123.1 MiB | 628.8 / 71.7 / **700.5** | 1021.0 / 208.8 / **1229.8** | 205.3 GB/s |

- **In-LDS FWHT overhead on `gfx1151`:** **`+3.5 to +5.5 µs`** at `N = 1` and **`+3.9 to +5.6 µs` total** at `N = 8` (`<0.7 µs/row`).
- **`1b-Had / 3b@3s / full` vs `2b / 4b@6s / full`:** Runs **1.45×–1.47× faster** at `N = 8` and uses **half the VRAM**, while achieving higher real-activation recall (`99.5%` vs `97.5% R@16` on Inkling-2-Mini).
- **Zen 5 AVX2 CPU SIMD (`bench_cpu_simd`, `N = 1`):** `1b-Had / 3b@3s / full` runs in **`0.51 ms`** (`115.3 GB/s`) on Inkling-2-Mini and **`0.49 ms`** (`132.4 GB/s`) on Qwen4.

---

## 3. Offline Analyzer Across Local Production GGUFs (`popsieve_analyze.py --quick`)

| Model (`output.weight`) | 1b Index | Kurtosis (Unrot → Had) | `1b/3b@3s` Full `R@16` | `1b/3b@3s` Full `R@40` | `1b/3b@3s` `dyn_x` `R@16` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **NemoChonk-Nano-95B** (`262k × 3072`, `Q6_K`, 630 MiB) | 97.0 MiB (6.5×) | `1.23 → 0.22` | `99.7% → 100.0%` | `99.1% → 99.5%` | `99.2% → 100.0%` *(2560)* |
| **Qwen3.8-27B** (`248k × 5120`, `Q6_K`, 995 MiB) | 152.5 MiB (6.5×) | `0.57 → 0.19` | **`95.1% → 100.0%`** | **`88.0% → 97.1%`** *(98.3% @ 4b)* | **`85.2% → 92.7%`** *(2560)* |
| **Qwen3.8-Flash-Next** (`248k × 2560`, `Q8_0`, 644 MiB) | 76.7 MiB (8.4×) | `0.54 → 0.20` | `98.4% → 99.5%` | `97.8% → 99.3%` | `93.0% → 95.6%` *(1280)* |
| **Inkling-2-Mini** (`201k × 2304`, `Q8_0`, 469 MiB) | 56.0 MiB (8.4×) | `0.19 → 0.00` | `96.9%` *(real: `90.3% → 99.5%`)* | `90.4%` *(real: `85.3% → 98.1%`)* | `77.6%` *(real: `81.2% → 93.7%`)* |

---

## 4. End-to-End R9700 (`gfx1201`) Speculative Benchmarks — Inkling-2-Mini

Model: `Swift-Inkling-2-Mini-UD-Q4_K_XL.gguf` (16.4 GiB, NVFP4 experts on layers 0–19 + Q8_0 LM head `[201,024 × 2,304]`), running **100% resident on the single 32 GiB R9700** (`ROCR_VISIBLE_DEVICES=0`, `-fa on -ngl 999 -c 16384 -np 4 -kvu`). Prompts: `code`, `prose`, `json` (`384` tokens each, greedy `temp=0`), plus `code` probabilistic (`temp=0.7`), plus `np=4` concurrent (`4 × 384` tokens).

### 4.1 Inkling-2-Mini + DFlash2 (`Inkling-2-Mini-DFlash2-Q4_K_M.gguf`, `n_max=7`, `llama-halo-hybrid`)

| Config | VRAM | `code` (`np=1`) | `prose` (`np=1`) | `json` (`np=1`) | `temp=0.7` (`np=1`) | `np=4` Conc. | Greedy Acc | `temp=0.7` Acc | SHAs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `FULL_HEAD` *(avg of 2)* | 19,142 MiB | 47.25 t/s | 54.90 t/s | 50.10 t/s | 39.05 t/s | 71.70 t/s | `704/3081` (22.8%) | `187/1367` (13.7%) | Exact |
| `UNROT_K2` *(`M=1,564`)* | 19,199 MiB | 47.50 t/s | 56.40 t/s | 49.70 t/s | 39.30 t/s | 73.20 t/s | `695/3140` (22.1%) ↓ | `185/1381` (13.4%) ↓ | Exact |
| **`HAD_K2` *(avg of 2, `M=1,564`)*** | **19,199 MiB** | **48.60 t/s (+2.9%)** | **56.55 t/s (+3.0%)** | **50.65 t/s (+1.1%)** | **39.50 t/s (+1.2%)** | **73.80 t/s (+2.9%)** | **`704/3081` (22.8%)** | **`187/1367` (13.7%)** | **Exact** |
| **`HAD_K1` *(`M=782`, 2× fewer S2)*** | **19,199 MiB** | **48.70 t/s (+3.1%)** | **56.60 t/s (+3.1%)** | **50.40 t/s (+0.6%)** | **39.30 t/s (+0.6%)** | **72.90 t/s (+1.7%)** | **`703/3088` (22.8%)** | `186/1374` (13.5%) | **Exact** |
| `UNROT_K1` *(`M=782`)* | 19,199 MiB | 45.20 t/s | 54.40 t/s | 48.80 t/s | 38.80 t/s | 70.90 t/s | `686/3198` (21.5%) ↓ | `182/1402` (13.0%) ↓ | Exact |

### 4.2 Inkling-2-Mini + DSpark (`dspark-Inkling-2-Mini-Q8_0.gguf`, `n_max=7`, `llama-navi21-furnace` `38d6086`)

| Config | VRAM | `code` (`np=1`) | `prose` (`np=1`) | `json` (`np=1`) | `temp=0.7` (`np=1`) | `np=4` Conc. | Greedy Acc | `temp=0.7` Acc | SHAs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `FULL_HEAD` *(avg of 2)* | 20,692 MiB | 50.40 t/s | 63.95 t/s | 54.50 t/s | 53.85 t/s | 56.85 t/s | `612/1063` (57.6%) | `197/369` (53.4%) | Exact |
| `JOINT_UNROT` *(`1b + 2b`)* | 20,768 MiB | 49.40 t/s | 64.80 t/s | 53.90 t/s | 54.80 t/s | 53.10 t/s | `613/1061` (57.8%) | `198/367` (54.0%) | Exact |
| **`JOINT_HAD` *(avg of 2, `1b-Had + 2b`)*** | **20,768 MiB** | **51.75 t/s (+2.7%)** | **65.40 t/s (+2.3%)** | **56.30 t/s (+3.3%)** | **56.05 t/s (+4.1%)** | **58.90 t/s (+3.6%)** *(up to 60.1)* | **`613/1061` (57.8%)** | **`198/367` (54.0%)** | **Exact** |

---

## 5. End-to-End Strix Halo (`gfx1151`) Benchmark — `Qwen3.8-27B + DFlash2`

Model: `Qwen3.8-27B-UD-Q4_K_XL.gguf` + `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (`V = 248,320`, `K = 5,120`, `Q6_K` 995 MiB head, `n_max=7`, `llama-halo-hybrid` `exp/popsieve-hadamard`).

| Config | 1st-Call Table Build | `np=1` Greedy (`2×256` tok) | `np=1` `temp=0.7` (`256` tok) | `np=4` Conc. (`4×256` tok) | Greedy SHAs |
| --- | ---: | --- | --- | --- | --- |
| `FULL_HEAD` | — | 24.0 t/s (`357/1053 = 33.9%`) | 26.7 t/s (`187/461 = 40.6%`) | 47.5 t/s *(cold GPU)* | Exact |
| `UNROT_4096` *(`K=2`)* | ~312 ms | 24.7 t/s (`357/1053 = 33.9%`) | 27.7 t/s (`187/461 = 40.6%`) | 45.3 t/s (`29.7%`) | Exact |
| `UNROT_FULL_K1` *(`K=1`)* | ~294 ms | 24.7 t/s (`356/1060 = 33.6%`) ↓ | 27.7 t/s (`187/461 = 40.6%`) | 43.8 t/s (`29.8%`) | Exact |
| **`HAD_4096`** *(`K=2`)* | **~84 ms (3.7×)** | 24.7 t/s (`357/1053 = 33.9%`) | 27.6 t/s (`187/461 = 40.6%`) | **46.7 t/s** (`29.7%`) | Exact |
| **`HAD_FULL_K1`** *(`K=1`, `M=970`)* | **~85 ms (3.7×)** | **24.8 t/s** (`357/1053 = 33.9%`) | 27.6 t/s (`187/461 = 40.6%`) | **46.6 t/s** (`30.3%`) | Exact |
| **`HAD_2560_K2`** *(50% `K_eff`)* | **~87 ms (3.6×)** | 24.7 t/s (`357/1053 = 33.9%`) | 27.6 t/s (`187/461 = 40.6%`) | **46.9 t/s** (`31.1%`) | Exact |

---

## 6. Key Engineering Learnings

1. **Hadamard rotation turns 1-bit PopSieve from "nearly lossless" into exact-acceptance parity on outlier-heavy heads:**
   - On `Inkling-2-Mini + DFlash2`, unrotated `1b` (`UNROT_K2`) dropped acceptance (`695/3140` vs `704/3081`, slowing JSON below `FULL_HEAD`), whereas **`HAD_K2` matched `FULL_HEAD` identically on both greedy (`704/3081`) and `temp=0.7` (`187/1367`)** while winning across every single workload.
   - Even more striking at **`k_per_wave = 1`** (halving Stage-2 gather rows): unrotated `K=1` degraded acceptance and throughput on both `Inkling-2-Mini` (`-18` accepted tokens, `-7.7%` slower on code) and `Qwen3.8-27B` (`356/1060`, `43.8 t/s` at `np=4`), whereas **`HAD_K1` preserved full acceptance (`703/3088` on Inkling-2-Mini, `357/1053` exact on Qwen3.8-27B)** and stayed at peak throughput.
2. **Wave-local top-`r` without cross-wave pruning is essential for low-norm high-frequency tokens (observed in `gufo` PR #2745):**
   - Cross-wave pruning (e.g., narrowing `M = 1,564 → 256`) evicted low-norm / outlier-channel tokens such as ASCII space (`tok = 220`, `mean(|w|) = 0.01075` vs `~0.0169` typical), causing a `+16%–18%` decode slowdown on long-context Inkling-2-Mini despite `100.0%` Stage-1 wave-local Top-16 recall. Direct Stage-2 rescore of all `M` wave candidates completely eliminated the regression.
3. **R9700 64 MiB Infinity Cache (L3) is a natural sweet spot for `1b-Had`:**
   - Inkling-2-Mini's 1-bit table (`56.0 MiB`) fits **entirely inside the R9700's 64 MiB L3**, while DSpark's combined 1-bit `output.weight` + 2-bit `markov_w2` footprint (`~71 MiB`) sits right at the L3 knee (`+76 MiB` total VRAM overhead, leaving `>11 GiB` free on 32 GiB R9700).
4. **Cooperative 256-thread/row Hadamard build is 3.7× faster than 1-thread/row unrotated build:**
   - Switching one-time table construction to 1 workgroup (256 threads) per vocab row with cooperative dequantization, parallel in-LDS block-FWHT, and 8-wave `__ballot` sign packing cut the `Qwen3.8-27B` (`248k × 5,120 Q6_K`) build from `~312 ms` (unrotated 1-thread/row) down to **`~84 ms` (including 2-round Hadamard!)**.
5. **DSpark vs DFlash2 on Inkling-2-Mini (R9700):**
   - DSpark with `JOINT_HAD` (`1b-Had` `output.weight` + `2b` `markov_w2`) delivered much higher acceptance (`57.8%` greedy / `54.0%` `temp=0.7`) and single-user speed (`51.8–65.8 t/s`) than DFlash2 (`22.8%` / `13.7%`, `48.6–56.6 t/s`), while DFlash2 scaled slightly higher in aggregate `np=4` concurrency (`73.8` vs `60.1 t/s`) due to single-step block parallelism vs DSpark's sequential 7-step Markov chain.
6. **`llama.cpp` integration gotchas discovered & fixed during testing:**
   - **Padded vocabulary slicing:** `Inkling-2-Mini` pads `output.weight` from `200,058 → 201,024`; DFlash2 must slice `output` to `model.vocab.n_tokens()` before shortlisting/top-K so padded rows (`>= 200,058`) are never proposed.
   - **`dflash.selector_softcap_mode = after_correction`:** DFlash2 GGUFs using string `selector_softcap_mode` (rather than boolean `selector_softcap_after_correction`) apply softcapping post-selector, meaning the draft LM head has no pre-selector softcap and safely enables `GGML_HINT_DRAFT_HEAD`.
   - **NVFP4 merged MoE scales on looped layers:** `Swift-Inkling-2-Mini-UD-Q4_K_XL` uses per-expert `ffn_gate_up_exps.scale` on physical layers `0..19` and requires `post_arch_tensors` so looped layers `24..47` inherit the scales after the generic scale pass.
   - **Overlapping rolling-window conv views:** Speculative `n_rs_seq > 0` creates overlapping `ggml_view_4d` windows in `build_conv_state_store`, requiring stride-aware `ggml_nbytes(result)` validation in `ggml_new_tensor_impl`.

---

## 7. Production `gufo` RDNA 3.5 (`gfx1151`) Integration (`gufo-org/gufo#2764`)

Following the standalone PoC and `llama.cpp` validation above, we implemented Hadamard 1-bit shortlisting and sketch optimizations directly inside `gufo` on Strix Halo (`gfx1151`, `ROCm 7.2.3`) across three production model families — **Inkling-2-Mini (+ LFM3)**, **NemoChonk Nano 95B-A7B**, and **Qwen4-35B-A3B (+ Qwen3.8-Flash-Next)** — all verified 100% batch-invariant with **0 VGPR spills and 0 private scratch** across every new/modified kernel.

### 7.1 Runtime DFlash2 — Inkling-2-Mini & LFM3 (`v_dot8_i32_iu4` + Scalar-L1 Broadcast)

Replaced `gufo`'s DFlash2 Q2_K draft head copy (`144.2 MiB`), full-vocab logit buffer, and `hrows > 32` Q8_0 fallback with a Hadamard-rotated 1-bit index (`56.7 MiB`, **~140 MiB total VRAM saved** on Inkling-2-Mini; build time **`15.9 ms` vs `28.8 ms`**) scored against 4-bit symmetric-odd rotated queries (`kClipSigma = 3.0f`, exact RaBitQ least-squares scale `f`, and precomputed `int16 bias = 2·popcnt(bits) - E` for zero inner-loop popcount) using native RDNA 3.5 `v_dot8_i32_iu4` and `address_space(4)` scalar-L1 broadcast:

| Model (`V × E`, `M`) | Rows | PopSieve S1 | PopSieve Total (S1+S2+Top16) | Baseline (Q2_K / Q8_0) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Inkling-2-Mini** (`200,058 × 2304`, `M=588`) | 7 | 358 µs | **422 µs** | 885 µs | **2.10×** |
| **Inkling-2-Mini** (`200,058 × 2304`, `M=588`) | 14 | 463 µs | **573 µs** | 1,229 µs | **2.14×** |
| **Inkling-2-Mini** (`200,058 × 2304`, `M=588`) | 28 | 841 µs | **1,032 µs** | 2,017 µs | **1.95×** |
| **Inkling-2-Mini** (`200,058 × 2304`, `M=588`) | 56 | 1,651 µs | **2,022 µs** | 2,886 µs | **1.43×** |
| **LFM3** (`65,536 × 2048`, `M=512`) | 15 | 172 µs | **232 µs** | 355 µs | **1.53×** |
| **LFM3** (`65,536 × 2048`, `M=512`) | 30 | 345 µs | **477 µs** | 598 µs | **1.25×** |
| **LFM3** (`65,536 × 2048`, `M=512`) | 45 | 481 µs | **674 µs** | 822 µs | **1.22×** |
| **LFM3** (`65,536 × 2048`, `M=512`) | 60 | 632 µs | **892 µs** | 925 µs | **1.04×** |

- **End-to-end `inkling2_bench --draft --ctx 8192`:** `ctx 4096` propose time dropped from `2.63 ms → 2.18 ms` (**-17.1%**) with exact acceptance parity (`81/322 = 25.2%`); `inkling2_spec_test` passed 100% (`40/63 = 63.5%`, 0 verify/batch/propose mismatches).
- **Paired `gufo` server-phase check (`tests/functional/phases.py`, 2 alternating repeats, `ctx=32768`, `max_tokens=128`):** **0 slower phases** (`startup.weights`: `3518/3499 vs 3583/3533 ms`; `resume.predicted_ms`: `640/633 vs 647/654 ms`), `0` diverged text SHAs, identical acceptance (`107/107`, `114/115`, `114/115`).

#### Crucial Grid-Order A/B (`dim3(n_tiles, n_chunks)` vs `dim3(n_chunks, n_tiles)`)
When the 1-bit table exceeds Strix Halo's 32 MiB MALL (`56.7 MiB` on Inkling-2-Mini), launching **`dim3(n_tiles, n_chunks)`** co-schedules all row tiles of the *same* vocab chunk concurrently onto CUs so `view.first` hits in L2/MALL across tiles instead of streaming from DRAM `n_tiles` times:

| Inkling-2-Mini Rows (`kT=7`) | `dim3(n_tiles, n_chunks)` S1 / Total | `dim3(n_chunks, n_tiles)` S1 / Total | S1 Gain |
| --- | ---: | ---: | ---: |
| `rows = 14` (`n_tiles = 2`) | **479 / 580 µs** | 604 / 731 µs | **+26.1%** |
| `rows = 28` (`n_tiles = 4`) | **881 / 1,071 µs** | 1,095 / 1,308 µs | **+24.3%** |
| `rows = 56` (`n_tiles = 8`) | **1,730 / 2,082 µs** | 2,112 / 2,489 µs | **+22.1%** |

---

### 7.2 NemoChonk Nano 95B-A7B — Zero-Extra-VRAM MTP Shortlist (Reusing `ScreenMatrix::prefix`)

Deleted NemoChonk Nano's standalone `51.4 MB` (`49.0 MiB`) unrotated FP32-LUT `SignMatrix` (~740 lines removed) and reused the Hadamard-rotated 1-bit `ScreenMatrix::prefix` (`2,048` rotated dims) that NemoChonk's main head screener already builds at load time. Queries are quantized to 4-bit 15-level (`kDraftClipSigma = 2.9f`), scored via `v_dot8_i32_iu4` (`kT = 1/2/4/8/16`), and shortlisted with a deterministic 1,023-bin 32-group global top-`m` pass (`M = 1,024`) before exact Q8_0 Stage-2 rescoring:

- **Real `NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0.gguf` `output.weight` (`V = 262,144`, `K = 3,072`) recall:**
  - `M = 1,024`: **`R@1 = 100.0%`, `R@16 = 99.2%`, `R@64 = 94.5%`** (`M = 2,048`: `100.0% / 99.6% / 97.7%`) vs legacy unrotated FP32-LUT (`M = 2,048`): `68.8% / 50.4% / 45.9%`.
- **Cold-MALL latency (`Pop(1024)+S2` vs legacy `LUT(2048)+S2`):**

| Batch `N` | PopSieve S1 | Pop(1024) + S2 | Legacy LUT(2048) + S2 | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 373 µs | **394 µs** | ~421 µs *(S1 alone)* | — |
| 2 | 376 µs | **412 µs** | 482 µs | **1.17×** |
| 4 | 393 µs | **468 µs** | 828 µs | **1.77×** |
| 8 | 470 µs | **612 µs** | 1,659 µs | **2.71×** |
| 16 | 666 µs | **938 µs** | 3,212 µs | **3.42×** |

---

### 7.3 Qwen4-35B-A3B (`K=2048`) & Qwen3.8-Flash-Next (`K=2560`) — `head_sketch_estimate`

Optimized `gufo`'s existing two-code Hadamard sketch (`V = 248,320`, 100% bit-identical to baseline across all `N = 1..64`) via step-major 4-bit `Scratch::high` (keeps up to 14 query tiles = `896 B` contiguous in the 16 KiB scalar L1), `dim3(n_tiles, blocks)` L2/MALL tiling with native DFlash2 widths (`kT = 1, 2, 4, 7, 8, 14`), nontemporal `LoadOnce` (`__builtin_nontemporal_load`) on single-pass batches (`n_tiles == 1`), and 4-plane refinement (skipping the always-zero coarse bitplane `b = 0`):

| Shape | `N` | New Warm / Cold-MALL | Baseline Warm / Cold-MALL | Speedup (Warm / Cold) |
| --- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** (`K=2048`) | 1 | 335 / **367 µs** | 366 / 539 µs | 1.09× / **1.47×** |
| **Qwen4-35B-A3B** (`K=2048`) | 7 | **342 / 474 µs** | 441 / 617 µs | **1.29× / 1.30×** |
| **Qwen4-35B-A3B** (`K=2048`) | 14 | **432 / 591 µs** | 644 / 801 µs | **1.49× / 1.36×** |
| **Qwen4-35B-A3B** (`K=2048`) | 28 | **924 / 973 µs** | 1,163 / 1,255 µs | **1.26× / 1.29×** |
| **Qwen4-35B-A3B** (`K=2048`) | 56 | **1,798 / 1,781 µs** | 2,051 / 2,076 µs | **1.14× / 1.17×** |
| **Qwen3.8-Flash-Next** (`K=2560`) | 7 | **416 / 594 µs** | 577 / 733 µs | **1.39× / 1.23×** |
| **Qwen3.8-Flash-Next** (`K=2560`) | 14 | **537 / 744 µs** | 1,034 / 1,166 µs | **1.93× / 1.57×** |
| **Qwen3.8-Flash-Next** (`K=2560`) | 28 | **1,107 / 1,171 µs** | 1,795 / 1,913 µs | **1.62× / 1.63×** |
| **Qwen3.8-Flash-Next** (`K=2560`) | 56 | **2,153 / 2,166 µs** | 3,084 / 3,156 µs | **1.43× / 1.46×** |

---

### 7.4 Additional RDNA 3.5 Kernel & Numerical Hardening Lessons

1. **RDNA 3.5 128-byte MALL cache-line granularity defeats word-major early exit:** Attempting an 8-step early exit inside word-major `[step][256 rows]` layout on NemoChonk (`16%` survival) still fetched `~75%` of 128-byte MALL cache lines (`8` `uint4` rows/line) and regressed `N = 4..16` by `+150..+450 µs`. This independently confirms `docs/MI100-test.MD` §7: row-major Phase 2 is strictly required for `N <= 2` early exit to save bandwidth.
2. **Global deterministic histogram vs wave-local top-`r` on clustered vocab IDs:** When target tokens cluster inside contiguous low-ID blocks (`0..31` in one 32-lane wave), wave-local top-2 dropped clustered synthetic `R@1` to `81.2%` with zero `N = 1` speedup on NemoChonk. Keeping a global deterministic 1,023-bin 32-group top-`m` pass (or chunk-strided permutation `orig = local * n_chunks + chunk` as in DFlash2 PopSieve, which spreads contiguous token IDs across distinct chunks) prevents wave-local crowding while preserving 100% batch invariance.
3. **Dimensionless query step prevents `vf * vf` overflow in score/variance passes:** After RMS normalization, multiplying scores by `rms` inside `DraftScoreKernel` overflows `vf * vf` on large-magnitude inputs (`1e20..1e37`) when computing mean/variance for histogram bin edges. Setting dimensionless `q.step = active ? 1.0f : 0.0f` keeps scores `O(|prefix_scales|)` with identical per-row ranking and histogram proportions across `1e-38..1e37`.
4. **Pre-scale `ldexpf(±80)` *before* column-scale multiplication & guard `0 * Inf`:** When scaling raw inputs by per-column weights before FWHT, apply `ldexpf(±80)` to raw `in[i]` first so `v * columns[i]` cannot overflow/underflow. Guard `inv_norm > 0.0` before `v * inv_norm` (preventing `Inf * 0.0 = NaN`) and `isfinite(c_exact)` before BF16 rounding.
5. **Zero padded tail query slots in `PrepareKernel`:** Launching `PrepareKernel` over `padded` blocks and zeroing `t >= inputs` eliminates indeterminate-memory UB in unrolled `kT` score loops at zero inner-loop branch cost.
6. **Watch SGPR spills separately from VGPR spills on RDNA 3.5:** Trying `kT = 28` in `EstimateKernel` spilled `140` SGPRs and regressed sharply despite `0` VGPR spills; capping tiles at `kT = 7, 8, 14` kept `0` inner-loop SGPR spills and `0` VGPR/scratch spills.
7. **ROCm 7.2 `__half2` coalesced store:** Two back-to-back scalar `__half` stores to a packed `(d, dmin)` pair in `k_q8_to_q2k` hit an LLVM instruction-selection issue on ROCm 7.2 / `gfx1151`; emitting a single aligned `__half2` store via `__halves2half2(hd, hm)` resolved it cleanly.
