# AMD Instinct MI100 (`gfx908`, Wave64) Evaluation & Integration Notes

Hardware & environment:
- **Host:** 10× AMD Instinct MI100 (`gfx908:sramecc+:xnack-`, 32 GiB HBM2e, 120 CUs, native Wave64)
- **Models tested:**
  - **NemoChonk-Flash-422B-A24B-Preview MTP** (`output.weight` `Q8_0`, `[262,144 × 5,632]`, `1,496 MiB`; 1-bit index = `177 MiB`; 2-round `block=512` FWHT)
  - **GLM-5.3-Flash MTP** (`output.weight` `Q8_0`, `[154,880 × 4,096]`, `642.8 MiB`; 1-bit index = `76.2 MiB`; 1-round `block=4096` FWHT)
- **Production runtime:** Custom `llama.cpp` HIP fork (`ggml/src/ggml-cuda/mtp-shortlist.cu`), 10-GPU pipeline+TP serving (`-np 6`, `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic`, `--temp 0.7 --top-p 0.95 --top-k 40 --min-p 0.01`).

---

## 1. Key Findings & Takeaways

1. **Massive kurtosis collapse on NemoChonk MTP (`20.17 → 0.17`, ~119×):**
   - Unrotated NemoChonk MTP `output.weight` has heavy weight outliers (`excess kurtosis = 20.17`). PopSieve's 2-round `block=512` orthogonal FWHT drops kurtosis to `0.17` with zero extra VRAM in `sign_table` (`+66 KiB` metadata).
   - GLM-5.3 MTP `output.weight` is already well-behaved (`excess kurtosis = 0.22 → 0.16`), so Hadamard gives a smaller (still positive) tail-recall boost (`R@10: 99.2% → 100.0%`, `R@16: 98.7% → 100.0%`).

2. **Critical interaction: Do NOT pair Hadamard with `dynamic_x` word truncation (`K_eff < K`)!**
   - Unrotated `dynamic_x` (`K_eff = 2560`, 80/176 words) works because transformer activation energy is heavily concentrated in outlier channels (~80%+ of `||x||²` in top 80 words).
   - Hadamard spreads activation energy **uniformly across all `K` dimensions**. Running `dynamic_x` (`80/176` words) *after* Hadamard throws away ~55% of the rotated signal and degrades real end-to-end acceptance (`49.0% → 42.5%` single-stream, `51.2% → 50.3%` 6-stream).
   - Switching to **`energy_mode = full` (`max_active_words = 0`) whenever Hadamard is enabled** flips the result into a clear, decisive production win:
     - **Single-stream probabilistic (`temp=0.7`):** `69.40 → 71.76 t/s` (**+3.4%**), acceptance `48.13% → 50.60%` (**+2.47 pp**).
     - **6-stream concurrent probabilistic (`temp=0.7`):** `81.53 → 88.06 agg t/s` (**+8.0%**), acceptance `46.74% → 53.41%` (**+6.67 pp**).
     - **Greedy (`temp=0`):** acceptance `57.05% → 58.48%` (**+1.43 pp**), `79.56 → 77.85 t/s` (`+1.2 ms/rnd` for reading full `K` instead of `2560`).
   - **Recommendation for `popsieve` defaults / guidance:** When `use_hadamard = 1`, default `energy_mode` to `FULL` (or `max_words = 0`). Keep `DYNAMIC_X` only for unrotated indices.

3. **`3b@3s` + Hadamard strictly beats `4b@4s` on MI100:**
   - With Hadamard enabled, `4b@4s` adds essentially zero recall over `3b@3s` (`99.6%` vs `99.7%` `R@40` on NemoChonk) while adding `+20 µs` (`N=1`) to `+150 µs` (`N=6`) of popcount ALU latency.

4. **Wave64 `uint4` Stage-1 kernel is ~2× faster than scalar `popsieve_hip.hip` on MI100:**
   - `backends/hip/popsieve_hip.hip` uses 1 row/thread scalar `uint32_t` loads across 2–3 kernels (`fwht` + `prep` + `shortlist`), measuring **`400.3 µs` (`N=1`) / `1117.0 µs` (`N=6`)** on NemoChonk (`raw_dyn_r2`).
   - Our `llama.cpp` `mtp-shortlist.cu` fuses prep + Stage 1 into one Wave64 kernel with `uint4` loads (4 rows/thread = 256 rows/wave64, 0 VGPR spills), measuring **`202.4 µs` (`N=1`) / `611.1 µs` (`N=6`)** on the exact same `[262,144 × 5,632]` Q8_0 GGUF (**1.98× faster at `N=1`, 1.83× faster at `N=6`**).
   - Porting the Wave64 `uint4` 4-rows/thread layout + fused LDS bit-slicing back into `backends/hip/popsieve_hip.hip` is an easy ~2× MI100/CDNA speedup.

5. **GGUF loader fix (`python/popsieve_io.py`):**
   - NemoChonk MTP GGUF stores `output.weight` as 4D-padded `(1, 1, 262144, 5632)`. Squeezing leading singleton dimensions (`while len(row_major_shape) > 2 and row_major_shape[0] == 1`) allows `popsieve_analyze.py` to inspect it cleanly.

---

## 2. Standalone `popsieve` Verification & Recall Sweeps (`gfx908`)

- **`ctest` (C99 reference):** 2/2 PASS.
- **`backends/hip/bench_hip_gfx908`:** **100% bit-exact parity** vs C99 reference on MI100 across all modes (`1b`/`2b`, `2b–4b` acts, `full`/`dynamic_x`/`static_w`/`hybrid`, Hadamard `K=2048` 1-round & `K=2304` 2-round, `Q8_0`/`F32`, NaN/Inf/OOB).

### NemoChonk MTP (`[262,144 × 5,632]` Q8_0, `kurtosis: 20.17 → 0.17`)
*`popsieve_analyze.py` (`N=24` realistic probes) + standalone `popsieve_hip.hip` MI100 timings:*

| Config (`1b`, `3b@3s`) | `M` | `R@1` | `R@10` | `R@16` | `R@40` | `popsieve_hip` `N=1` | `popsieve_hip` `N=6` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw / dyn_x K=2560 / r=2` | 2048 | 100.0% | 95.4% | 94.8% | 87.8% | 400.3 µs | 1117.0 µs |
| `had / dyn_x K=2560 / r=2` | 2048 | 100.0% | 99.6% | 98.2% | 93.1% | 405.6 µs | 1090.8 µs |
| `had / dyn_x K=2560 / r=1` | 1024 | 100.0% | 94.6% | 92.2% | 82.3% | 332.3 µs | 939.5 µs |
| `had / full K=5632 / r=1` | 1024 | 100.0% | 99.6% | 98.4% | 95.1% | 437.3 µs | 1585.9 µs |
| `had / full K=5632 / r=2` | 2048 | **100.0%** | **100.0%** | **100.0%** | **99.7%** | 510.2 µs | 1750.2 µs |

### GLM-5.3 MTP (`[154,880 × 4,096]` Q8_0, `kurtosis: 0.22 → 0.16`)
| Config (`1b`, `3b@3s`) | `M` | `R@1` | `R@10` | `R@16` | `R@40` | `popsieve_hip` `N=1` | `popsieve_hip` `N=6` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw / full K=4096 / r=2` | 1210 | 100.0% | 99.2% | 98.7% | 96.4% | 314.0 µs | 956.0 µs |
| `had / full K=4096 / r=2` | 1210 | **100.0%** | **100.0%** | **100.0%** | **96.7%** | 322.4 µs | 951.3 µs |
| `had / full K=4096 / r=1` | 605 | 100.0% | 97.1% | 95.3% | 87.3% | 290.8 µs | 877.3 µs |
| `had / dyn_x K=2560 / r=2` | 1210 | 100.0% | 97.9% | — | — | 300.1 µs | 759.1 µs |

---

## 3. `llama.cpp` Integration Architecture (`mtp-shortlist.cu`)

To keep Stage 1 (`mtp_sign_bitslice3_wavetop_kernel`) at **0 VGPR spills** and preserve **HIP graph capture safety** (zero runtime allocations):
1. **Static metadata tensor (`mtp_hadamard_meta`):** Allocated once alongside `mtp_sign_table` on `model.dev_output()` (`GGML_TYPE_I32 [K, two_round ? 3 : 1]`, storing SplitMix64 `d1`, `perm`, `d2`; `16 KiB` for `K=4096`, `66 KiB` for `K=5632`).
2. **Load-time `mtp_sign_build_hadamard_kernel`:** 1 block (256 threads) per `slot` in `V_pad`, dequantizing `Q4_K`/`Q6_K`/`Q8_0` row into LDS, running in-LDS block-FWHT (`h_block = K & -K`, 2 rounds if `h_block < K`), computing `mean(|W'|)`, and packing 1-bit signs. Builds NemoChonk's `[262,144 × 5,632]` Q8_0 table in **`~116–136 ms`** on MI100 (**11–24 VGPRs, 48 SGPRs, 0 VGPR/SGPR spills**).
3. **Runtime `ggml_internal_mtp_hadamard_x`:** Graph-native GGML op (`grid = N, block = 256`, dynamic LDS = `(two_round ? 2*K : K) * 4` bytes; `44 KiB` for `K=5632`, `16 KiB` for `K=4096`). Uses warp-shuffle FWHT (`__shfl_xor`) for `h < min(h_block, WARP_SIZE)` (eliminating LDS bank conflicts and reducing 18 inter-stage barriers to 8 on Wave64 for `K=5632`) followed by cross-wave LDS butterflies (**~11 VGPRs, 28 SGPRs, 0 spills**). Output `x_rot` is allocated in GGML's standard compute buffer; Stage 1 reads `x_rot` while Stage 2 (`mtp_gather_gemv`) reads unmodified `W` and `x`.
4. **Controls:** `LLAMA_MTP_HADAMARD=1|0` (default `1`), `LLAMA_MTP_SHORTLIST_K=1|2` (default `2`), `LLAMA_MTP_SHORTLIST_MAX_K=...` (defaults to `0` / full `K` when Hadamard is active; `2560` / `4096` when unrotated).

### Direct GPU-1 Microbenchmark on Real NemoChonk MTP GGUF (`[262,144 × 5,632]` Q8_0)
*Token-aligned probes with 12× transformer activation outliers (`N=16` for recall; `N=1`/`N=6` non-graph-captured wall time):*

| Config (`mtp-shortlist.cu`) | `N=1` (no graph) | `N=6` (no graph) | `R@1` | `R@10` | `R@40` |
|---|---:|---:|---:|---:|---:|
| `raw_dyn_r2` (old default) | 202.4 µs | 611.1 µs | 93.8% | 91.9% | 81.4% |
| `raw_full_r2` | — | — | 93.8% | 93.8% | 91.6% |
| `had_dyn_r2` | 261.2 µs | 641.1 µs | 100.0% | 96.2% | 90.6% |
| `had_dyn_r1` | 253.0 µs | 573.2 µs | 100.0% | 86.9% | 75.9% |
| `had_full_r1` | 318.2 µs | 811.7 µs | 100.0% | 95.6% | 93.0% |
| **`had_full_r2` (new default)** | 327.6 µs | 881.2 µs | **100.0%** | **99.4%** | **98.8%** |

*(Note: ~40–50 µs of the non-graph `N=1` delta above is host-side HIP kernel launch overhead for the extra `mtp_hadamard_x` op; inside captured HIP graphs during server decode, step-time overhead for `had_dyn_r2` vs `raw_dyn_r2` is `< 0.1 ms/round` and `had_full_r2` adds only `~0.38 ms` of head work across 3 draft steps — slightly amplified in server greedy `ms/rnd` by trunk verify variance and fully offset in probabilistic decode by higher acceptance.)*

---

## 4. 10-GPU NemoChonk-422B End-to-End A/B Benchmarks

All runs use the exact production 10-GPU command line (`NemoChonk-Flash-422B-A24B-Preview-MXFP4-Q8_0` + `MTP-MXFP4-Q8_0` on `ROCm9` + BF16 `mmproj`, `-np 6`, `--spec-draft-n-max 3 --spec-draft-sampling probabilistic`, `--temp 0.7 --top-p 0.95 --top-k 40 --min-p 0.01`, HIP graphs enabled).

### Pass 1: 4-Config Sweep (Discovering the `Hadamard + dyn_x` Anti-Pattern)
*(2 greedy × 256 tok, 3 prob × 256 tok, 1 wave × 6 × 192 tok concurrent):*

| Config | Single-Stream (`SS`, 5 prompts) | `SS ms/rnd` | 6-Stream Concurrent (`C6`) | `C6` Draft Acc |
|---|---:|---:|---:|---:|
| `raw_dyn_r2` | 72.81 t/s (48.97% acc) | 33.61 ms | 85.19 agg t/s | 51.18% (692/1352) |
| `had_dyn_r2` *(anti-pattern)* | 66.61 t/s (42.54% acc) | 33.89 ms | 83.09 agg t/s | 50.29% (687/1366) |
| `had_dyn_r1` | 69.69 t/s (47.42% acc) | 34.45 ms | 91.15 agg t/s (+7.0%) | 52.60% (698/1327) |
| `had_full_r1` | 68.18 t/s (46.34% acc) | 34.66 ms | **92.08 agg t/s (+8.1%)** | **62.79% (746/1188)** |

### Pass 2: Large-Sample Production A/B (`raw_dyn_r2` vs New Default `had_full_r2`)
*(4 greedy × 256 tok = 1,024 tok; 6 prob single-stream × 256 tok = 1,536 tok; 2 waves × 6 × 192 tok = 2,304 tok concurrent; ~4,864 generated tokens/config):*

| Workload | `raw_dyn_r2` (Old Default) | `had_full_r2` (New Default) | Delta |
|---|---:|---:|---:|
| **Greedy (`temp=0`, 4×256)** | 79.56 t/s (`33.78 ms/rnd`, **57.05%** `643/1127`) | 77.85 t/s (`34.98 ms/rnd`, **58.48%** `648/1108`) | **+1.43 pp acc**, -2.1% t/s |
| **Prob Single-Stream (`temp=0.7`, 6×256)** | 69.40 t/s (`34.86 ms/rnd`, **48.13%** `901/1872`) | **71.76 t/s** (`34.73 ms/rnd`, **50.60%** `843/1666`) | **+2.47 pp acc, +3.4% t/s** |
| **Prob 6-Stream Concurrent (`2×6×192`)** | 81.53 agg t/s (**46.74%** `1332/2850`) | **88.06 agg t/s** (**53.41%** `1388/2599`) | **+6.67 pp acc, +8.0% agg t/s** |

### Bottom Line
On high-kurtosis heads like NemoChonk MTP (`kurtosis = 20.17`), **PopSieve Hadamard + full `K` (`r=2`)** delivers a **+3.4% single-stream** and **+8.0% 6-stream concurrent** real-world throughput win under probabilistic speculative decoding, driven directly by **+2.5 to +6.7 pp higher draft acceptance** (`R@40: 81.4% → 98.8%`).

---

## 5. Production Promotion & GLM-5.3-Flash Backport Update

Both MI100 forks now include PopSieve Hadamard (`LLAMA_MTP_HADAMARD=1`, defaulting to full `K` / `max_active_words = 0`) with full Tier 1–3 regression coverage (NemoChonk promoted to prod; GLM-5.3-Flash `build26` canary-validated):

1. **NemoChonk-Flash-422B (`nemochonk/rune` @ `2003f8d89`, promoted to prod):**
   - **Kernel hygiene:** 0 VGPR / 0 SGPR spills across all 4 new Hadamard kernels (`11–24` VGPRs, `28–48` SGPRs).
   - **Tier 1 + Tier 2 gate:** 5/5 stages PASS (including `K=4096` 1-round & `K=5632` 2-round CPU/GPU `x_rot` parity, `Q8_0`/`Q6_K`/`Q4_K`, `r=1`/`r=2`, zero/NaN rows, Hadamard `mtp_sign_scores`, and CPU rejection).
   - **Tier 3 10-GPU canary:** PASS — greedy exact match (`51.8 / 52.2 t/s`, `draft=45/150`), 2-stream burst (`57.0 agg t/s`), 6-stream burst (`63.0 agg t/s`), `4,433`-tok checkpoint (`1,212 t/s` prefill, `11`-tok reuse, `135` `nh` VMAs), zero fatal/trap/fusion-overlap log entries. Promoted and serving `HTTP 200`.

2. **GLM-5.3-Flash Backport (`glm53/build26` @ `cdf4947da`):**
   - **Kernel hygiene:** 0 VGPR / 0 SGPR spills across all 70 `gfx908` kernels in `mtp-shortlist.cu.o` (435 kernels across all custom `.cu.o` units; `15–24` VGPRs, `54–56` SGPRs for the 4 Hadamard kernels).
   - **Graph reuse & capture:** `llm_graph_params::allow_reuse` tracks both `mtp_sign_table` and `mtp_hadamard_meta` (`16 KiB` for `K=4096`, 1-round `block=4096` FWHT); zero runtime allocations during HIP graph capture.
   - **Tier 1 + Tier 2 gate:** 5/5 stages PASS (including `K=4096` & `K=5632` Hadamard parity tests; note `Q4_K` MMQ `Q8_1`-quantized reference vs exact FP32 gather can differ by `~0.14%` on large outlier dot products, so relative+abs tolerance is recommended for `Q4_K` parity tests).
   - **Tier 3 10-GPU canary:** PASS — greedy exact match (`23.2` cold / `48.9 t/s` warm), 2-stream burst (`37.7 agg t/s`), 6-stream burst (`92.0 agg t/s`), `7,322`-tok checkpoint (`2,090 t/s` prefill, `11`-tok reuse, `97` `nh` VMAs), zero fatal/trap/overlap/stall logs.

---

## 6. MI100 Wave64 Optimization Pass (`kR=6` + 3-Acc `v_bcnt` + Stateless Involution + Fused `prep_nxb`)

A deeper kernel and algorithmic audit revealed that MI100 `N=6` Stage 1 (`881.2 µs` on NemoChonk) was **VALU-bound** rather than HBM-bound: `N=6` fell into `kR=8` (+25% wasted work) and used a single shift-add accumulator (`~10–11` VALU ops) instead of 3 separate accumulators that LLVM fuses into `v_bcnt_u32_b32` (`6` VALU ops). In addition, `mtp_hadamard_meta` could be eliminated entirely via stateless `fmix32` signs + the in-place involution `P(b,i) = ((i - b) mod n_blks, i)`, and FWHT + RMS + 3-bit @ `2.4σ` bit-slicing could be fused into a single prep op (`ggml_internal_mtp_prep_hadamard_nxb`).

### Kernel Hygiene (`gfx908`)
- `mtp_prep_hadamard_nxb_kernel`: **20 VGPR / 54 SGPR / 0 spills** (lane-offset bank-conflict-free bit-slicing, `ldexpf(1.0f, ±80)` overflow/underflow guard, `1×K` LDS).
- `mtp_sign_bitslice3_wavetop_kernel<kR=6, r=2, prequant=true>`: **94 VGPR / 57 SGPR / 0 spills** (disassembly verified **72 fused `v_bcnt_u32_b32`**, fits 2 blocks/CU).
- **0 VGPR/SGPR spills** across all `155/155` GLM-5.3 `mtp-shortlist.cu.o` kernels and all new NemoChonk PopSieve kernels (`0` VGPR spills across all `202/202` NemoChonk `mtp-shortlist.cu.o` kernels).

### GPU-1 Microbenchmark Results (MI100, Real `Q8_0` MTP Heads, `60` Aligned + 12× Outlier Probes)

| Model / Config | `N=1` S1(+prep) / Total | `N=6` S1(+prep) / Total | `R@1` | `R@10` | `R@16` | `R@40` |
|---|---:|---:|---:|---:|---:|---:|
| **NemoChonk** `[5632, 262144]` (`full_mul_mat`: `2048` / `1904 µs`) | | | | | | |
| `raw_dyn_r2` (drops 55% of `K`) | `150.6` / `201.2 µs` | `496.1` / `651.6 µs` | 98.3% | 98.2% | 97.8% | 96.1% |
| `had_full_r2` *(v1, `kR=8` F32)* | — / `327.6 µs` | — / `881.2 µs` | 100.0% | 99.8% | 99.9% | 99.8% |
| **`had_preq_full_r2` *(v2 default, `2.4σ`)*** | **`271.0` / `306.8 µs`** | **`502.7` / `654.1 µs` (-227 µs, 1.35×)** | **100.0%** | **99.8%** | **99.9%** | **99.9%** |
| `had_preq_full_r1` | `258.9` / `296.9 µs` | `488.8` / `575.0 µs` | 100.0% | 98.2% | 97.9% | 96.1% |
| **GLM-5.3** `[4096, 154880]` (`full_mul_mat`: `1192` / `984 µs`) | | | | | | |
| `raw_dyn_r2` | `120.2` / `155.5 µs` | `305.0` / `405.8 µs` | 100.0% | 100.0% | 99.9% | 99.5% |
| `had_f32_full_r2` *(F32 path)* | `147.7` / `184.0 µs` | `312.0` / `414.5 µs` | 100.0% | 100.0% | 99.9% | 99.6% |
| **`had_preq_full_r2` *(v2 default, `2.4σ`)*** | **`143.4` / `176.2 µs`** | **`235.6` / `335.5 µs` (-79 µs vs F32, -70 µs vs raw)** | **100.0%** | **100.0%** | **99.9%** | **99.7%** |
| `had_preq_full_r1` | `136.9` / `171.7 µs` | `227.2` / `280.9 µs` | 100.0% | 99.3% | 98.5% | 95.9% |

---

## 7. Two-Pass Row-Major Early-Exit Experiment (MI100, `f = 0.50`)

Because Hadamard rotation equalizes energy across all `K` words, static/dynamic word truncation drops signal, but a **conservative two-pass early exit** splits the rotated sign table into word-major Phase 1 (`[n_w1, V_pad]`, `f = 0.50`) + **row-major** Phase 2 (`[V_pad, n_w2]`). Phase 1 scores all 256 rows/wave over the first half of `K`, compacts survivors above wave-local `mean + z·std` via Wave64 `__ballot` into LDS, and runs 16-lane cooperative `uint4` row-major Phase 2 ONLY for survivors:

| Model / Config | `N=1` Stage 1 | `N=6` Stage 1 | Survival % | `R@1 / R@10 / R@16 / R@40` |
|---|---:|---:|---:|---|
| **NemoChonk** (`W1=88, W2=88`) | | | | |
| `full_k_baseline` | `187.3 µs` | **`490.2 µs`** | `100.0%` | `100.0 / 99.8 / 99.9 / 99.9%` |
| `2pass_p25 (z=0.67)` | **`119.4 µs` (1.57×)** | `598.5 µs` | `25.4%` | `100.0 / 99.8 / 99.9 / 99.9%` *(0.0% loss)* |
| `2pass_p15 (z=1.04)` | **`106.3 µs` (1.76×)** | **`468.0 µs` (1.05×)** | `12.2%` | `100.0 / 99.8 / 99.9 / 99.9%` *(0.0% loss)* |
| **GLM-5.3** (`W1=64, W2=64`) | | | | |
| `full_k_baseline` | `81.3 µs` | **`237.4 µs`** | `100.0%` | `100.0 / 100.0 / 99.9 / 99.6%` |
| `2pass_p25 (z=0.67)` | **`66.5 µs` (1.22×)** | `260.4 µs` | `25.0%` | `100.0 / 100.0 / 99.9 / 99.6%` *(0.0% loss)* |
| `2pass_p15 (z=1.04)` | **`59.2 µs` (1.37×)** | **`217.7 µs` (1.09×)** | `13.1%` | `100.0 / 100.0 / 99.9 / 99.6%` *(0.0% loss)* |

**Key takeaway:** Row-major Phase-2 early exit yields a clean **1.37–1.76× Stage-1 speedup at `N=1`** with **0.0% recall loss** down to `p_keep = 12%`, whereas at `N=6` per-query Phase 2 loses batch weight reuse unless `N × p_keep < 1` (`p_keep < 16.7%`). Full-`K` word-major remains optimal for multi-stream batches (`N >= 4`), while two-pass early exit is an attractive optional `N <= 2` fast path.

---

## 8. Multi-Stream `N = 1..8` Follow-Up: Three Options Compared (`qmask` vs. `N`-Adaptive `3b/2b/1b` vs. Dual-Mode Split)

To resolve the `N = 6` two-pass crossover (`N × p_keep > 1` breaks batch weight reuse), we prototyped and benchmarked three architectures head-to-head on MI100 (`gfx908`, GPU 1, **0 VGPR/SGPR spills**, `occupancy = 2`) under realistic hard-entropy probes (`w_main = 0.36`, 5-component mixture, `w_noise = 0.88`, `9×` channel outliers):

1. **Option 1 (`qmask` shared-row union two-pass):** Phase 1 (`f = 0.50`) builds a per-row 6-bit query bitmask `qmask` across the batch and scores Phase 2 only for `(row, active_queries)` via `v_ffbl_b32` (`__ffs`).
2. **Option 2 (`N`-Adaptive Activation Precision on existing word-major table — 0 extra VRAM, 0 layout change):**
   - `N <= 2`: **`3-bit @ 2.40σ`** (HBM2e-bound; 3-bit is free and maximizes recall).
   - `N >= 3`, probabilistic (`k_top > 1`): **`2-bit @ 1.96σ`** (optimal Gaussian Lloyd-Max uniform 2-bit clip; 64 acc VGPRs up to `kR = 8`, fused `v_bcnt_u32_b32`).
   - `N >= 3`, pure greedy (`k_top == 1`): **`1-bit` XNOR-POPCNT** (32 acc VGPRs up to `kR = 8`, hits MI100 HBM2e roof).
3. **Option 3 (Dual-mode split table):** Single `V_pad × n_words` budget split into `W1` word-major (`f ≈ 0.45–0.50`) + `W2` row-major (`N <= 2` runs two-pass early exit; `N >= 4` full-scans `W1` + `W2`).

### Stage-1 (`Prep + Shortlist`) Latency on MI100 (GPU 1)

| Shape | `N` | Baseline `3b@2.4σ` | Option 2 Prob (`3b→2b@1.96σ`) | Option 2 Greedy (`3b→1b`) | Option 3 Dual-Mode (`2b` at `N>=4`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **NemoChonk `[5632, 262144]`** | `1` | 233.3 µs | 226.7 µs (1.03×) | 226.7 µs (1.03×) | **149.5 µs (1.56×)** |
| | `2` | 235.4 µs | 235.2 µs (1.00×) | 235.2 µs (1.00×) | **192.3 µs (1.22×)** |
| | `4` | 378.5 µs | **250.9 µs (1.51×)** | **239.8 µs (1.58×)** | 422.1 µs (0.90× — slower!) |
| | `6` | 531.5 µs | **386.4 µs (1.38×)** | **239.1 µs (2.22×)** | 482.9 µs (1.10×) |
| | `8` | 595.9 µs | **459.2 µs (1.30×)** | **252.5 µs (2.36×)** | 655.4 µs (0.91× — slower!) |
| **GLM-5.3 `[4096, 154880]`** | `1` | 116.3 µs | 112.6 µs (1.03×) | 112.6 µs (1.03×) | **81.6 µs (1.43×)** |
| | `2` | 118.5 µs | 118.1 µs (1.00×) | 118.1 µs (1.00×) | **107.6 µs (1.10×)** |
| | `4` | 158.4 µs | **128.3 µs (1.23×)** | **107.5 µs (1.47×)** | 202.0 µs (0.78× — slower!) |
| | `6` | 239.3 µs | **159.6 µs (1.50×)** | **120.5 µs (1.99×)** | 269.8 µs (0.89× — slower!) |
| | `8` | 315.4 µs | **202.9 µs (1.55×)** | **129.2 µs (2.44×)** | 347.3 µs (0.91× — slower!) |

### Hard-Probe Recall (`R@1 / R@10 / R@16 / R@40`)

| Shape | `3-bit @ 2.40σ` | `2-bit @ 1.96σ` | `1-bit` XNOR-POPCNT |
| --- | ---: | ---: | ---: |
| **NemoChonk `[5632, 262144]`** | `100.0 / 99.8 / 99.3 / 99.0%` | `100.0 / 99.2 / 99.0 / 98.8%` | `100.0 / 98.8 / 98.0 / 96.1%` |
| **GLM-5.3 `[4096, 154880]`** | `100.0 / 99.8 / 99.7 / 97.8%` | `100.0 / 99.8 / 99.9 / 96.7%` | `100.0 / 98.3 / 97.9 / 91.1%` |

### Key Architectural Takeaways
1. **Opposite bottlenecks at `N <= 2` vs `N >= 4`:** At `N = 1..2`, Stage 1 is 100% HBM2e-bound (`3b`, `2b`, and `1b` take identical wall time within ~3% run-to-run jitter — keeping `3b @ 2.40σ` is free). At `N >= 4`, Stage 1 flips VALU-bound (`1.5×` at `N=4`, up to **`2.4×` at `N=6..8`** on `v_bcnt_u32_b32` throughput), so dropping from `3b → 2b @ 1.96σ` (probabilistic) or `1b` XNOR (pure greedy) delivers **`1.23–2.44×`** faster Stage 1 with zero VRAM overhead and zero table layout change.
2. **Why Option 3 (row-major `W2` full-scan) loses at `N >= 4`:** In word-major layout, all 64 lanes of a wavefront read the **same** `s_nxb[w]` word via uniform scalar broadcast (0 LDS bank conflicts, zero inter-lane reductions). In row-major `W2`, sub-warp lanes process different `w` offsets of the same row, causing divergent per-lane VGPR LDS reads, extra horizontal `__shfl_down` reductions per `(row, query)`, and an extra `s_p1` LDS round-trip — regressing `N = 4..8` by **`+74` to `+196 µs`** relative to Option 2 `2b` across both shapes (`+97` to `+196 µs` on NemoChonk, `+74` to `+144 µs` on GLM-5.3).
3. **Why Option 1 (`qmask`) loses to Option 2 at `N = 6`:** Even with `int16_t` Phase-1 accumulators (maintaining occupancy 2) and bitmask union reuse, the union of 6 independent `p_keep = 12–20%` survivors activates `1 - (1 - p)^6 = 54–74%` of rows, which is Pareto-dominated by Option 2's uniform word-major `2b`/`1b` sweep (`386.4 / 239.1 µs` on NemoChonk).
4. **Production winner:** **Option 2 (`N`-adaptive `3b @ 2.40σ` / `2b @ 1.96σ` / `1b`)** — shipped in both `llama.cpp-nemochonk` and `glm53`, and exposed upstream via `popsieve_adaptive_shortlist_params(index, batch_n, greedy)` plus `act_bits = 1` HIP support and `1.96f` 2-bit Hadamard defaults.
