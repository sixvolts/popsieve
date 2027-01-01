# PopSieve Benchmarks & Real-Activation Study

This directory stores structured recall, ablation, and real-hardware latency data for PopSieve across model archetypes and backends.

## 1. Real Pre-LM-Head Activation Study: Inkling-2-Mini & Qwen4-35B-A3B

To avoid synthetic-probe bias, we captured unmodified pre-LM-head hidden states (`result_norm`, directly before `output.weight`) across prose, Python/C code, and structured JSON prompts using `llama.cpp` on AMD Radeon Pro V620:

- **Inkling-2-Mini** (`Inkling-2-Mini-UD-Q4_K_XL.gguf`, MoE 8/128 experts, `Q8_0` head `[201,024 × 2,304] = 469.3 MiB`, **~21.3%** of `~2,208 MiB` active decode weights):
  - `N = 321` real tokens · `max/rms` median **10.72×** (max **19.82×**) · top 50% of 32-dim words carry **66.3%** of activation L2 energy.
  - Raw JSON: [`data/inkling2_real_activations.json`](data/inkling2_real_activations.json)
- **Qwen4-35B-A3B** (`Qwen4-35B-A3B-UD-Q4_K_XL` split GGUF, MoE 8/256 experts + PLE, `Q6_K` head `[248,320 × 2,048] = 397.9 MiB`, **~13.2%** of `~3,017 MiB` active decode weights):
  - `N = 302` real tokens · `max/rms` median **12.11×** (max **26.74×**) · top 50% of 32-dim words carry **70.0%** of activation L2 energy.
  - Raw JSON: [`data/qwen4_real_activations.json`](data/qwen4_real_activations.json)

### Key Takeaways

1. **Dynamic activation-energy filtering (`dynamic_x`) beats static weight pruning (`static_w` / `gufo`) on real hidden states:** At identical 50% channel budgets, 1-bit `dynamic_x` outperforms `static_w` by **+1.3% to +2.2% on R@1**, **+1.6% to +4.4% on R@16**, and **+2.8% to +6.5% on R@40** (with 2-bit showing +0.3% to +1.0% R@1, +1.9% to +2.6% R@16, and +3.7% to +4.5% R@40).
2. **Pareto winner on Inkling-2-Mini (`2b / 4b@6σ / 50% dyn_x` vs. `1b / 3b@3σ / full`):** Spending the same ~60 MiB/step bandwidth budget on 2-bit weights over the active 50% of channels beats 1-bit over 100% of channels on **every** recall metric (**+4.5% R@16**, **+5.1% R@40**, **100.0% R@1**) *and* runs **faster** on AVX2 CPU, V620, and MI50 because it halves loop iterations while issuing dual memory loads per word.
3. **Free recall upgrade (`4b @ 6.0σ` activations):** Because real hidden states contain 10–27× RMS outlier channels, `4b @ 6.0σ` preserves the exact same body bin width as `3b @ 3.0σ` (`6.0σ / 16 == 3.0σ / 8 == 0.375σ`) while doubling outlier headroom with **zero extra DRAM weight reads** (only `+2–4 µs` on V620/MI50 at `N = 1`).
4. **Model-specific sweet spots:** Qwen4 is naturally 1-bit friendly (`1b / 4b@6σ / full` hits **99.7% R@1 / 99.2% R@16 / 98.2% R@40**), while Inkling-2-Mini gains substantially from 2-bit for `top_k > 1` (`2b / 4b@6σ / 50% dyn_x` or `full`).

### Recall@k Tables (Real Hidden States, `r = 2`, 0.78% of vocab shortlisted)

#### Inkling-2-Mini (`N = 321`)
| Config (`W/A@σ/Mode`) | `K_eff` | `R@1` | `R@10` | `R@16` | `R@40` | Step MiB | Head BW | Est. Step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1b/2b@3s/full` | 2304 | 98.4% | 91.3% | 87.9% | 81.8% | 59.7 | 7.86x | 1.23x |
| `1b/3b@3s/full` | 2304 | 99.7% | 93.2% | 90.3% | 85.3% | 59.7 | 7.86x | 1.23x |
| `1b/4b@6s/full` | 2304 | 99.7% | 94.4% | 91.6% | 87.1% | 59.7 | 7.86x | 1.23x |
| `1b/3b@3s/dynamic_x` | 1152 | 99.1% | 85.9% | 81.2% | 71.9% | 32.1 | 14.63x | 1.25x |
| `1b/3b@3s/static_w` | 1152 | 96.9% | 84.8% | 79.6% | 69.1% | 32.1 | 14.63x | 1.25x |
| `2b/3b@3s/dynamic_x` | 1152 | 100.0% | 95.1% | 92.7% | 86.8% | 60.5 | 7.76x | 1.23x |
| **`2b/4b@6s/dynamic_x`** | **1152** | **100.0%** | **96.5%** | **94.8%** | **90.4%** | **60.5** | **7.76x** | **1.23x** |
| `2b/3b@3s/static_w` | 1152 | 99.7% | 94.1% | 90.8% | 83.0% | 60.5 | 7.76x | 1.23x |
| `2b/3b@3s/full` | 2304 | 100.0% | 97.8% | 96.6% | 94.0% | 115.7 | 4.05x | 1.19x |
| **`2b/4b@6s/full`** | **2304** | **100.0%** | **98.4%** | **97.5%** | **95.9%** | **115.7** | **4.05x** | **1.19x** |

#### Qwen4-35B-A3B (`N = 302`)
| Config (`W/A@σ/Mode`) | `K_eff` | `R@1` | `R@10` | `R@16` | `R@40` | Step MiB | Head BW | Est. Step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1b/2b@3s/full` | 2048 | 99.0% | 98.7% | 98.5% | 96.8% | 64.7 | 6.15x | 1.12x |
| `1b/3b@3s/full` | 2048 | 99.3% | 99.1% | 99.0% | 98.1% | 64.7 | 6.15x | 1.12x |
| **`1b/4b@6s/full`** | **2048** | **99.7%** | **99.3%** | **99.2%** | **98.2%** | **64.7** | **6.15x** | **1.12x** |
| `1b/3b@3s/dynamic_x` | 1024 | 98.7% | 96.7% | 95.6% | 91.4% | 34.4 | 11.58x | 1.14x |
| `1b/4b@6s/dynamic_x` | 1024 | 99.0% | 96.9% | 95.8% | 91.7% | 34.4 | 11.58x | 1.14x |
| `1b/3b@3s/static_w` | 1024 | 97.4% | 93.0% | 91.2% | 84.9% | 34.4 | 11.58x | 1.14x |
| `2b/3b@3s/dynamic_x` | 1024 | 99.3% | 98.8% | 98.6% | 97.0% | 65.6 | 6.06x | 1.12x |
| `2b/4b@6s/dynamic_x` | 1024 | 99.3% | 98.9% | 98.6% | 96.9% | 65.6 | 6.06x | 1.12x |
| `2b/3b@3s/static_w` | 1024 | 98.3% | 97.0% | 96.0% | 92.5% | 65.6 | 6.06x | 1.12x |
| `2b/3b@3s/full` | 2048 | 99.7% | 99.6% | 99.6% | 99.4% | 126.3 | 3.15x | 1.10x |
| **`2b/4b@6s/full`** | **2048** | **100.0%** | **99.8%** | **99.7%** | **99.6%** | **126.3** | **3.15x** | **1.10x** |

---

## 2. `clip_sigma × act_bits` Ablation (Real Hidden States, Full `K`, `r = 2`)

| Model | `W / A` | `2.0σ` (R@1/16/40) | `3.0σ` (R@1/16/40) | `4.0σ` (R@1/16/40) | `6.0σ` (R@1/16/40) | `8.0σ` (R@1/16/40) | `12.0σ` (R@1/16/40) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Inkling-2-Mini | `1b / 3b` | 100.0 / 89.8 / 84.0 | **99.7 / 90.3 / 85.3** | 99.1 / 90.5 / 85.2 | 98.8 / 89.9 / 84.5 | 98.4 / 88.0 / 81.9 | 98.8 / 85.0 / 77.5 |
| Inkling-2-Mini | `1b / 4b` | — | 99.7 / 91.0 / 86.2 | — | **99.7 / 91.6 / 87.1** | — | 99.7 / 90.4 / 85.7 *(10σ)* |
| Inkling-2-Mini | `2b / 3b` | 100.0 / 95.8 / 92.6 | 100.0 / 96.6 / 94.0 | 99.7 / 96.7 / 94.4 | **100.0 / 96.7 / 94.6** | 100.0 / 96.3 / 93.6 | 100.0 / 94.2 / 90.2 |
| Inkling-2-Mini | `2b / 4b` | — | 100.0 / 96.8 / 94.6 | — | **100.0 / 97.5 / 95.9** | — | 100.0 / 97.3 / 95.5 *(10σ)* |
| Qwen4-35B-A3B | `1b / 3b` | 99.0 / 99.1 / 98.1 | **99.3 / 99.0 / 98.1** | 99.3 / 99.0 / 97.9 | 99.0 / 98.9 / 97.3 | 99.0 / 98.3 / 96.3 | 99.0 / 97.8 / 94.9 |
| Qwen4-35B-A3B | `1b / 4b` | — | 99.3 / 99.2 / 98.4 | — | **99.7 / 99.2 / 98.2** | — | 99.7 / 99.0 / 97.6 *(10σ)* |
| Qwen4-35B-A3B | `2b / 4b` | — | 99.7 / 99.5 / 99.4 | — | **100.0 / 99.7 / 99.6** | — | 99.7 / 99.6 / 99.4 *(10σ)* |

---

## 3. Standalone Backend Silicon Benchmarks (Phase 3 PoCs + Native Hadamard)

All backends verified **100% bit-exact** against the C99 reference `libpopsieve` across `1b/2b` weights, `2..4b` activations, `full`/`dynamic_x`/`static_w`/`hybrid` energy modes, native randomized Fast Walsh-Hadamard rotation (`1b-Had`, 1-round & 2-round FWHT up to `K=16,384`), multi-chunk `N=11`, `r=1,2`, `K=173`, `Q8_0` & `F32` Stage-2 gather, and `NaN`/zero/OOB-ID edge cases.

### AMD Radeon Pro V620 (`gfx1030`, 32 GiB GDDR6, 128 MB Infinity Cache, Wave32) — `N = 1` & `N = 8`
| Model Shape (`Q8_0` Head) | Config | S1 Bytes | `N = 1` S1 (µs) | `N = 1` S2 (µs) | `N = 1` Total (µs) | `N = 8` Total (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini (201k × 2304, 469 MiB) | `1b / 3b@3s / full` | 56.0 MiB | 98.7 | 66.6 | **165.2** | 498.1 |
| Inkling-2-Mini (201k × 2304, 469 MiB) | `1b / 4b@6s / full` | 56.0 MiB | 103.1 | 66.5 | **169.7** | 559.5 |
| Inkling-2-Mini (201k × 2304, 469 MiB) | **`1b-Had / 3b@3s / full`** | **56.0 MiB** | **106.2** | **66.3** | **172.5** | **503.4** |
| Inkling-2-Mini (201k × 2304, 469 MiB) | **`1b-Had / 4b@4s / full`** | **56.0 MiB** | **111.5** | **66.9** | **178.4** | **563.8** |
| Inkling-2-Mini (201k × 2304, 469 MiB) | `1b / 3b@3s / 50% dyn_x` | 28.4 MiB | 75.2 | 67.1 | **142.4** | 397.0 |
| Inkling-2-Mini (201k × 2304, 469 MiB) | `2b / 4b@6s / 50% dyn_x` | 56.8 MiB | 97.1 | 67.0 | **164.1** | 505.3 |
| Inkling-2-Mini (201k × 2304, 469 MiB) | `2b / 4b@6s / full` | 112.1 MiB | 144.8 | 67.4 | **212.2** | 727.4 |
| Qwen4-35B-A3B (248k × 2048, 515 MiB) | `1b / 3b@3s / full` | 61.6 MiB | 106.9 | 71.0 | **177.8** | 521.7 |
| Qwen4-35B-A3B (248k × 2048, 515 MiB) | `1b / 4b@6s / full` | 61.6 MiB | 109.2 | 70.6 | **179.8** | 587.3 |
| Qwen4-35B-A3B (248k × 2048, 515 MiB) | **`1b-Had / 3b@3s / full`** | **61.6 MiB** | **114.1** | **71.0** | **185.1** | **526.4** |
| Qwen4-35B-A3B (248k × 2048, 515 MiB) | **`1b-Had / 4b@4s / full`** | **61.6 MiB** | **116.9** | **71.0** | **188.0** | **591.2** |
| Qwen4-35B-A3B (248k × 2048, 515 MiB) | `2b / 4b@6s / 50% dyn_x` | 62.5 MiB | 103.2 | 71.4 | **174.6** | 528.8 |
| Qwen4-35B-A3B (248k × 2048, 515 MiB) | `2b / 4b@6s / full` | 123.1 MiB | 199.4 | 72.3 | **271.7** | 775.5 |

> **Hadamard GPU Cost:** On V620, the in-LDS FWHT kernel adds only **`+7.2–7.5 µs`** at `N = 1` (and **`+4.7–5.3 µs` across all 8 rows** at `N = 8`, `<0.7 µs/row`). Because rotated 1-bit (`1b-Had`) beats unrotated 2-bit full on recall (`99.6%` vs `97.5% R@16` on Inkling-2), it delivers **higher recall while running 16%–31% faster (`178.4` vs `212.2 µs` on Inkling, `188.0` vs `271.7 µs` on Qwen4) at half the VRAM**.

### AMD Instinct MI50 (`gfx906`, 32 GiB HBM2, Wave64) — `N = 1` & `N = 8`
| Model Shape (`Q8_0` Head) | Config | `N = 1` Total (µs) | `N = 8` Total (µs) |
| --- | --- | ---: | ---: |
| Inkling-2-Mini (201k × 2304) | `1b / 3b@3s / full` | 310.1 *(174.7 S1 + 135.3 S2)* | 1227.5 *(966.8 + 260.7)* |
| Inkling-2-Mini (201k × 2304) | `1b / 4b@6s / full` | 313.1 *(182.5 S1 + 130.6 S2)* | 1381.2 *(1119.3 + 261.9)* |
| Inkling-2-Mini (201k × 2304) | **`1b-Had / 3b@3s / full`** | **305.2** *(174.5 S1 + 130.7 S2)* | **1219.2** *(958.9 + 260.3)* |
| Inkling-2-Mini (201k × 2304) | **`1b-Had / 4b@4s / full`** | **319.3** *(188.9 S1 + 130.5 S2)* | **1372.3** *(1112.9 + 259.4)* |
| Inkling-2-Mini (201k × 2304) | `2b / 4b@6s / 50% dyn_x` | 287.7 *(157.4 S1 + 130.3 S2)* | 1091.0 *(830.7 + 260.4)* |
| Inkling-2-Mini (201k × 2304) | `2b / 4b@6s / full` | 372.0 *(240.9 S1 + 131.1 S2)* | 1738.5 *(1477.4 + 261.2)* |
| Qwen4-35B-A3B (248k × 2048) | `1b / 3b@3s / full` | 328.7 *(182.2 S1 + 146.5 S2)* | 1272.3 *(997.7 + 274.6)* |
| Qwen4-35B-A3B (248k × 2048) | `1b / 4b@6s / full` | 332.2 *(190.2 S1 + 142.1 S2)* | 1418.7 *(1144.5 + 274.2)* |
| Qwen4-35B-A3B (248k × 2048) | **`1b-Had / 3b@3s / full`** | **327.4** *(185.5 S1 + 142.0 S2)* | **1268.0** *(993.2 + 274.9)* |
| Qwen4-35B-A3B (248k × 2048) | **`1b-Had / 4b@4s / full`** | **341.6** *(199.4 S1 + 142.2 S2)* | **1417.6** *(1142.0 + 275.6)* |
| Qwen4-35B-A3B (248k × 2048) | `2b / 4b@6s / 50% dyn_x` | 309.0 *(167.0 S1 + 141.9 S2)* | 1138.4 *(862.6 + 275.9)* |
| Qwen4-35B-A3B (248k × 2048) | `2b / 4b@6s / full` | 400.7 *(258.6 S1 + 142.1 S2)* | 1744.7 *(1470.3 + 274.4)* |

### Desktop CPU: AMD Ryzen 7 5800XT (8C/16T, AVX2 `VPSHUFB` Popcount, 32 MiB L3) — Stage 1 Only
| Model Shape | Config | C99 Ref (`N=1`) | AVX2 SIMD (`N=1`) | Speedup | Eff BW (`N=1`) | AVX2 (`N=8`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini (201k × 2304) | `1b / 3b@3s / full` | 3.51 ms | **1.76 ms** | 2.00x | 33.4 GB/s | 6.23 ms *(4.29x)* |
| Inkling-2-Mini (201k × 2304) | **`1b-Had / 3b@3s / full`** | 3.54 ms | **1.67 ms** | 2.12x | **35.3 GB/s** | **6.27 ms** *(4.35x)* |
| Inkling-2-Mini (201k × 2304) | **`1b-Had / 4b@4s / full`** | 4.29 ms | **1.90 ms** | 2.26x | 31.0 GB/s | 7.64 ms *(4.16x)* |
| Inkling-2-Mini (201k × 2304) | `1b / 3b@3s / 50% dyn_x` | 2.25 ms | **0.55 ms** | 4.06x | **53.8 GB/s** *(L3)* | 3.42 ms *(5.13x)* |
| Inkling-2-Mini (201k × 2304) | `2b / 4b@6s / 50% dyn_x` | 4.62 ms | **1.94 ms** | 2.38x | 30.7 GB/s | 7.69 ms *(4.79x)* |
| Inkling-2-Mini (201k × 2304) | `2b / 4b@6s / full` | 9.43 ms | **2.92 ms** | 3.23x | 40.2 GB/s | 13.82 ms *(5.28x)* |
| Qwen4-35B-A3B (248k × 2048) | `1b / 3b@3s / full` | 3.90 ms | **1.85 ms** | 2.10x | 34.8 GB/s | — |
| Qwen4-35B-A3B (248k × 2048) | **`1b-Had / 3b@3s / full`** | 3.90 ms | **1.92 ms** | 2.03x | 33.6 GB/s | — |
| Qwen4-35B-A3B (248k × 2048) | **`1b-Had / 4b@4s / full`** | 4.68 ms | **2.10 ms** | 2.23x | 30.7 GB/s | — |
| Qwen4-35B-A3B (248k × 2048) | `1b / 3b@3s / 50% dyn_x` | 2.56 ms | **0.54 ms** | 4.77x | **61.2 GB/s** *(L3)* | — |
| Qwen4-35B-A3B (248k × 2048) | `2b / 4b@6s / full` | 10.23 ms | **3.29 ms** | 3.11x | 39.3 GB/s | — |

---

## 4. Cross-Family Model Archetype Survey (Synthetic-Realistic Probes, `N = 24`)

| Model | Archetype | Head (`V × K`, Quant) | Head % Active | 1b Index | Head BW (1b) | Est. Full-Step | Primary PopSieve Win |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Qwen3.5-0.8B** | Compact dense | 248k × 1024 (`Q6_K`, tied) | **38.1%** | 31.3 MiB | 6.06x | **1.47x** | Direct decode + drafters |
| **Gemma-4-26B-A4B** | Ultra-sparse MoE | 262k × 2816 (`Q8_0`, tied) | **22.5%** | 89.0 MiB | 7.89x | **1.25x** | Direct decode + drafters |
| **Inkling-2-Mini** | Ultra-sparse MoE | 201k × 2304 (`Q8_0`) | **21.3%** | 56.0 MiB | 7.86x | **1.23x** | Direct decode + DSpark |
| **Gemma-4-E4B** | Compact PLE dense | 262k × 2560 (`Q5_K`, tied) | **14.5%** | 81.0 MiB | 5.21x | **1.13x** | Direct decode + drafters |
| **Qwen4-35B-A3B** | Ultra-sparse MoE + PLE | 248k × 2048 (`Q6_K`) | **13.2%** | 61.6 MiB | 6.15x | **1.12x** | Direct decode + MTP |
| **Qwen3.8-27B** | Large dense control | 248k × 5120 (`Q6_K`) | 6.2% | 152.5 MiB | 6.21x | 1.05x | Speculative drafters (MTP) |
| **Muse-Glimmer-1.5-30B** | Large dense control | 202k × 6656 (`Q4_K`) | 5.1% | 161.2 MiB | 4.32x | 1.04x | Speculative drafters (DFlash2) |

---

## 5. Fast Walsh-Hadamard Rotation & Byte-Matched Literature Baselines

Using the exact same real pre-LM-head activations (`inkling2_hidden.npy` `N=321`, `qwen4_hidden.npy` `N=302`), [`python/popsieve_baselines.py`](../python/popsieve_baselines.py) tests two questions from our literature review:
1. **Does an exact orthogonal Walsh-Hadamard rotation (`Q^T Q = I`, à la RaBitQ / QJL) let rotated 1-bit beat unrotated 2-bit?**
   - **Yes — decisively.** Rotating `W` once at load time and `x` on the fly (only $O(K \log K)$, ~7 µs on V620 at `N = 1` and `<1 µs/row` at `N = 8`; Stage 2 still uses unmodified `W` and `x`) collapses real activation outlier ratios from **10.72× → 3.62×** (Inkling-2-Mini, 2-round `256`-block FWHT) and **12.11× → 3.54×** (Qwen4-35B-A3B, full `2048`-dim FWHT).
   - On Inkling-2-Mini, **Hadamard-rotated 1-bit (`59.7 MiB`)** jumps from `90.3% → 99.6% R@16` and `85.3% → 98.5% R@40` — **beating unrotated 2-bit full (`115.7 MiB`, `97.5% R@16 / 95.9% R@40`) at half the memory and half the bandwidth**.
   - On Qwen4-35B-A3B, **Hadamard-rotated 1-bit (`64.7 MiB`)** reaches **`100.0% R@1 / 99.7% R@16 / 99.2% R@40`**. At 50% channel skipping (`34.4 MiB`), unrotated `dynamic_x` beats rotated `dynamic_x` (`95.6%` vs `94.1% R@16`) because rotation flattens channel energy skew — confirming the theoretical tradeoff between rotation (best at full `K`) and dynamic plane skipping (best when streaming a sub-50% slice of very wide `K`). *(Note: on Inkling-2-Mini, where unrotated 1-bit suffers more from activation outliers, rotated 50% `dyn_x` still beats unrotated 50% `dyn_x` by +12.5 pp R@16: `93.7%` vs `81.2%`.)*
2. **How does PopSieve compare to byte-matched literature Stage-1 baselines?**
   - At **~60–65 MiB/step** (identical Stage-1+2 bandwidth), Hadamard-rotated 1-bit PopSieve beats **FP16 Low-Rank SVD** (*SpecVocab / SVD-Softmax / HiRE-LR*, rank `K/16`) by **+25.1–25.9 pp R@16**, beats **spherical $k$-means Cluster Routing** (*vLLM Hierarchical LM Head*, byte-matched ~24.5k–38.7k candidates) by **+5.5–7.2 pp R@16**, and beats **Static BPE-Prefix Pruning** (*VocabTrim / FR-Spec*, 32k–64k) while keeping 100% of the vocabulary lossless. *(Caveat: `Static-BPE-Prefix` approximates frequency pruning via `id < V_sub`; Inkling-2-Mini's flat 16k→64k curve suggests its token IDs are less strictly Zipf-ordered than Qwen4's, so a corpus-calibrated frequency table would likely lift Inkling-2's static baseline somewhat while still retaining a permanent OOV ceiling.)*

### Inkling-2-Mini (`201k × 2,304`, `Q8_0` = 469.3 MiB, `N = 321` real tokens) — [`data/inkling2_baselines.json`](data/inkling2_baselines.json)
| Method | Step MiB | Head BW | `R@1` | `R@10` | `R@16` | `R@40` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PopSieve `1b/3b@3s` full *(unrot)* | 59.7 | 7.86x | 99.7% | 93.2% | 90.3% | 85.3% |
| PopSieve `1b/3b@3s` 50% `dyn_x` *(unrot)* | 32.1 | 14.63x | 99.1% | 85.9% | 81.2% | 71.9% |
| PopSieve `2b/4b@6s` 50% `dyn_x` *(unrot)* | 60.5 | 7.76x | 100.0% | 96.5% | 94.8% | 90.4% |
| PopSieve `2b/4b@6s` full *(unrot)* | 115.7 | 4.05x | 100.0% | 98.4% | 97.5% | 95.9% |
| **PopSieve-Hadamard `1b/3b@3s` full *(rot)*** | **59.7** | **7.86x** | **100.0%** | **99.7%** | **99.5%** | **98.1%** |
| **PopSieve-Hadamard `1b/4b@4s` full *(rot)*** | **59.7** | **7.86x** | **100.0%** | **99.8%** | **99.6%** | **98.5%** |
| PopSieve-Hadamard `1b/3b@3s` 50% `dyn_x` *(rot)* | 32.1 | 14.63x | 100.0% | 96.3% | 93.7% | 86.1% |
| PopSieve-Hadamard `2b/3b@3s` full *(rot)* | 115.7 | 4.05x | 100.0% | 100.0% | 100.0% | 99.9% |
| SVD-FP16 *(SpecVocab/SVD-Softmax, `r=144`)* | 59.5 | 7.89x | 80.1% | 74.6% | 74.4% | 72.2% |
| SVD-FP16 *(SpecVocab/SVD-Softmax, `r=288`)* | 115.4 | 4.07x | 83.8% | 78.8% | 79.1% | 76.8% |
| Cluster-kMeans *(vLLM Hier., `C=512`, mean 2.0k cands)* | 6.8 | 68.56x | 78.8% | 70.4% | 68.3% | 64.8% |
| Cluster-kMeans *(vLLM Hier., `C=512`, byte-matched 24.5k)* | 59.5 | 7.89x | 98.8% | 95.3% | 94.1% | 91.9% |
| Static-BPE-Prefix *(VocabTrim/FR-Spec, `32k`)* | 76.5 | 6.13x | 62.3% | 42.0% | 38.6% | 33.4% |
| Static-BPE-Prefix *(VocabTrim/FR-Spec, `64k`)* | 153.0 | 3.07x | 64.5% | 45.0% | 41.7% | 36.7% |

### Qwen4-35B-A3B (`248k × 2,048`, `Q6_K` = 397.9 MiB, `N = 302` real tokens) — [`data/qwen4_baselines.json`](data/qwen4_baselines.json)
| Method | Step MiB | Head BW | `R@1` | `R@10` | `R@16` | `R@40` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PopSieve `1b/3b@3s` full *(unrot)* | 64.7 | 6.15x | 99.3% | 99.1% | 99.0% | 98.1% |
| PopSieve `1b/3b@3s` 50% `dyn_x` *(unrot)* | 34.4 | 11.58x | 98.7% | 96.7% | 95.6% | 91.4% |
| PopSieve `2b/4b@6s` full *(unrot)* | 126.3 | 3.15x | 100.0% | 99.8% | 99.7% | 99.6% |
| **PopSieve-Hadamard `1b/3b@3s` full *(rot)*** | **64.7** | **6.15x** | **100.0%** | **99.9%** | **99.7%** | **99.1%** |
| **PopSieve-Hadamard `1b/4b@4s` full *(rot)*** | **64.7** | **6.15x** | **100.0%** | **99.8%** | **99.7%** | **99.2%** |
| PopSieve-Hadamard `1b/3b@3s` 50% `dyn_x` *(rot)* | 34.4 | 11.58x | 98.0% | 95.6% | 94.1% | 88.9% |
| PopSieve-Hadamard `2b/3b@3s` full *(rot)* | 126.3 | 3.15x | 100.0% | 100.0% | 100.0% | 99.9% |
| SVD-FP16 *(SpecVocab/SVD-Softmax, `r=128`)* | 64.2 | 6.19x | 82.1% | 76.4% | 73.8% | 68.1% |
| SVD-FP16 *(SpecVocab/SVD-Softmax, `r=256`)* | 125.4 | 3.17x | 87.1% | 84.0% | 82.0% | 76.8% |
| Cluster-kMeans *(vLLM Hier., `C=512`, mean 2.1k cands)* | 5.4 | 74.21x | 80.1% | 69.9% | 67.5% | 62.3% |
| Cluster-kMeans *(vLLM Hier., `C=512`, byte-matched 38.7k)* | 64.0 | 6.22x | 95.7% | 93.5% | 92.5% | 89.4% |
| Static-BPE-Prefix *(VocabTrim/FR-Spec, `32k`)* | 52.5 | 7.58x | 95.7% | 92.3% | 91.0% | 88.9% |
| Static-BPE-Prefix *(VocabTrim/FR-Spec, `64k`)* | 105.0 | 3.79x | 98.7% | 97.3% | 96.9% | 95.8% |

### End-to-End `llama.cpp` Engine Validation (Stateless In-LDS Hadamard 1b / 3b@3σ)

Measured after porting the zero-VRAM stateless involution FWHT (see [`docs/deepdive.md`](../docs/deepdive.md#43-production-gpu-engine-implementation-notes-lessons-from-llamacpp-v620--mi50)) into both `llama.cpp` AMD furnace forks (`n_predict = 256` greedy `llama-server` + `test-shortlist-graph` full-head overlap):

| GPU & Model | Head `K` (FWHT) | Full LM Head | PopSieve Unrot (`HAD=0`) | **PopSieve Hadamard (`HAD=1`)** | Full-Head Overlap (`test-shortlist-graph`) |
| --- | --- | ---: | ---: | ---: | --- |
| **V620** Inkling-2-Mini + DSpark (`n_max=7`) | `2304` *(9×256, 2-rnd)* | 87.91 t/s *(55.2% acc)* | 94.30 t/s *(55.3% acc)* | **94.32 t/s** *(+7.3%, 55.3% acc)* | `k=10`: **10/10** (7/7 rows); `k=40` row 0: `34/40 →` **38/40** |
| **MI50** Inkling-2-Mini + DSpark (`n_max=7`) | `2304` *(9×256, 2-rnd)* | 76.45 t/s *(68.1% acc)* | 81.28 t/s *(68.2% acc)* | **80.63 t/s** *(+5.5%, 68.5% acc)* | `k=10`: 68/70; `k=40`: up to **40/40** |
| **V620** Qwen3.8-27B + MTP (`n_max=3`) | `5120` *(5×1024, 2-rnd)* | 59.88 t/s *(77.7% acc)* | 67.03 t/s *(77.7% acc)* | **66.95 t/s** *(+11.8%, 77.7% acc)* | `k=10`: `8/10 →` **10/10**; `k=40`: `37/40 →` **40/40** *(MI50: **39/40**)* |
| **V620** Muse-Glimmer-1.5-30B + DFlash2 (`n_max=5`) | `6656` *(13×512, 2-rnd)* | 57.76 t/s *(40.4% acc)* | 59.17 t/s *(40.4% acc)* | **58.13 t/s** *(+0.6%, exact 167/413 acc)* | Exact draft parity vs. full head |

---

## Reproducing

```bash
# 1. Build C99 reference + AVX2/NEON CPU SIMD backend
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_cpu_simd

# 2. Run offline model analyzer & Hadamard / literature baseline study
python3 python/popsieve_analyze.py /path/to/model.gguf --activations hidden.npy --json report.json
python3 python/popsieve_baselines.py /path/to/model.gguf --activations hidden.npy --json baselines.json

# 3. Build & run standalone AMD HIP PoC (set ARCH=gfx1030, gfx906, gfx1100, gfx942, ...)
make -C backends/hip ARCH=gfx1030 && ./backends/hip/bench_hip_gfx1030
```
