# PopSieve

**Training-free, hardware-portable vocabulary shortlisting via bit-sliced `XOR + POPCNT` and exact Stage-2 reranking.**

PopSieve accelerates large-vocabulary language model output projections (`LM heads`) without retraining, fine-tuning, or pruning the vocabulary. At load time, it packs any existing FP16, BF16, FP8, or quantized LM head into a compact 1-bit (or 2-bit) sign index. At runtime, a pure bitwise pre-filter eliminates >99% of vocabulary rows in sub-millisecond time, and an exact second stage computes true logits over only the surviving shortlist.

Analogy: Imagine trying to find the sharpest photo of a red sports car in a folder of 250,000 RAW 4K images. Instead of loading all 250,000 RAW files from disk, you scan 250,000 tiny 1-bit thumbnails to rule out 248,500 photos of oceans and trees, and then open only the 1,500 promising RAW files in full resolution to pick the exact winner.

Originally prototyped for speculative decoding draft heads (**MTP**, **DFlash1**, **DFlash2**, **DSpark**) in `llama.cpp` on AMD GPUs, PopSieve is designed as a standalone, engine-agnostic and processor-agnostic technique—along with a portable PoC and cross-model study to find where it helps most.

PopSieve is a direct descendant of gufo-org/gufo's 1-bit sign shortlist (SignScoresChunkTopKernel + Q8GatherLogits). The core architecture is the same; PopSieve generalizes how Stage 1 computes scores, which dimensions it reads, and what models and hardware it can target. PopSieve differs by using XOR + POPCNT instead of FP16 lookup tables, using dynamic activation skipping instead of static column truncation and Row scaling + joint additive heads.

![PopSieve Two-Stage Architecture](docs/assets/popsieve-architecture.png)

---

## The Problem

Modern LLMs ship with 128k–262k token vocabularies and wide hidden states (`K = 2,048–8,192`), making a single LM-head projection **0.3–3+ GiB** of memory reads per step just to keep the top 1–64 tokens and discard the other 99.97%.

- **Speculative drafters** (MTP, DFlash1/2, DSpark, Eagle3) spend **50–80% of draft latency** in the LM head.
- **Sparse MoEs and small dense models** can spend **15–40% of total decode bandwidth** in the LM head.
- **Static vocab pruning (`d2t`)** permanently drops tail tokens, while **heavier head quantization** degrades logit calibration across the board.

## The Core Idea

1. **Load-time index (zero training):** Pack the signs of the LM-head weights `W [V, K]` into wave-interleaved 1-bit planes plus one mean-magnitude scale per row (~4.4x smaller vs. `Q4_K`, ~8.4x vs. `Q8_0`, ~15.9x vs. `FP16/BF16`). Optionally pack 2-bit tables for outlier-heavy heads or additive residual heads (such as DSpark's Markov head).
2. **Stage 1 — Bit-sliced shortlist:** Quantize activation `x` into symmetric odd 3-bit integers (`{-7, -5, -3, -1, +1, +3, +5, +7}`), optionally filter to the highest-energy activation channels, score every vocab row with pure integer `XOR + POPCNT`, and select the top `r` rows per 256-row wave (`M ~ 1,000–2,000` candidates at `r = 2` for `V = 128k–256k`, <0.8% of `V`).
3. **Stage 2 — Exact rerank:** Run exact dot products over **only** the `M` shortlisted rows using the unmodified original LM-head weights (`Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `FP16`, etc.) to emit exact top-`k` logits and token IDs.
4. **Exactness & clean fallback:**
   - **Speculative decoding** is mathematically lossless—the target model still verifies every drafted token against its full distribution.
   - **Direct target decoding** produces exact logits for all shortlisted tokens under greedy (`k = 1`) and pure top-`k` sampling (subject to Stage-1 recall), and automatically falls back to the full LM head whenever full-vocabulary normalization or penalties are required (`top_p`, `min_p`, `n_probs`, full-vocab grammars/penalties, or large `k`).

See **[docs/deepdive.md](docs/deepdive.md)** for the full mathematical formulation, memory layout, comparison to `gufo`'s original 1-bit shortlist, joint additive heads, 1-bit vs. 2-bit weight sketches, hardware mappings, and engine contract.

### Quick Intuition (4-Number Example)

Think of the full LM head as a giant folder of **250,000 4K RAW photos** and PopSieve's 1-bit index as **tiny black-and-white thumbnails** generated once when you load the model.

Suppose a single vocabulary token's weight row has 4 numbers: `W_v = [+0.82, -0.14, -1.35, +0.49]`:
- **Sign bits (`1` for ≥ 0, `0` for < 0):** `1 0 0 1` — just **4 bits** instead of 64 bits (FP16) or 32 bits (Q8_0).
- **One row scale (`alpha_v` = mean magnitude):** `(0.82 + 0.14 + 1.35 + 0.49) / 4 = 0.70` — one `float32` shared across the entire 2,048–8,192 element row.

At runtime, the incoming activation `x` is bucketed on the fly into 3-bit signed levels (`-7` to `+7`), and PopSieve checks whether each token's signs agree with `x` using integer **`XOR + POPCNT`** (32 dimensions per instruction, zero floating-point multiplies). That rough thumbnail pass eliminates >99% of tokens; **Stage 2** then pulls the unmodified, full-precision weights for only the ~1,000–2,000 surviving candidates to compute exact logits.

If a particular model's weights have heavy outliers where 1-bit thumbnails miss too many candidates, PopSieve's **2-bit mode** adds a second "large vs. small" bit per weight (`{-3, -1, +1, +3}`), keeping the same bitwise `XOR + AND + POPCNT` core while staying ~2.2x–7.9x smaller than the original head.

---

## Portability

Stage 1 needs no vendor matrix cores—only integer `XOR`, `POPCNT`, and local reductions—making it portable across:

- **GPUs:** AMD ROCm/HIP (`v_bcnt_u32_b32`), NVIDIA CUDA (`__popc`), Apple Metal (`popcount`), Vulkan (`bitCount`)
- **CPUs:** x86-64 (AVX-512 `VPOPCNTDQ` / AVX2), ARM64 (NEON `cnt` / SVE)
- **Engines:** `llama.cpp`, `gufo`, `vLLM`, `SGLang`, `MLX`, or custom runtimes via a minimal 3-op (+ optional joint op) interface.

---

## Early Prototype Highlights

Measured in our initial `llama.cpp` AMD HIP prototype on Radeon Pro V620 (`gfx1030`, 512 GB/s GDDR6) with lossless target verification:

| Workload | Metric | Baseline | With PopSieve | Gain |
| --- | --- | ---: | ---: | ---: |
| **Inkling-2-Mini + DSpark** (`n_max=7`, joint 1b+2b) | Draft step latency | 5.40 ms/rnd *(Full head)* | **2.82 ms/rnd** | **1.92x** |
| **Inkling-2-Mini + DSpark** (`llama-server`, `np=1`) | End-to-end (prose / code / JSON) | 66.0 / 75.8 / 73.4 t/s *(Full head)* | **70.2 / 80.2 / 74.2 t/s** | **+1.1% to +6.4%** |
| **Inkling-2-Mini + DSpark** (`llama-server`, `np=8`) | End-to-end (prose / code / JSON) | 141.6 / 142.6 / 150.0 t/s *(Full head)* | **148.7 / 143.7 / 163.5 t/s** | **+0.8% to +9.0%** |
| **Qwen4-35B-A3B + MTP** (`V=248k`) | Draft step (`N=1` / `N=8`) | 1.72 / 2.83 ms *(Full head)*¹ | **0.69 / 1.27 ms** | **~2.5x / ~2.2x** |
| **Qwen3.8-27B + MTP** (`V=248k`) | Draft step (`N=1` / `N=8`) | 3.11 / 4.10 ms *(Full head)*¹ | **1.16 / 1.54 ms** | **~2.7x / ~2.7x** |
| **Muse-Glimmer-1.5-30B + DFlash2** (`Q4_K`, `K=6656`, `n_max=5`) | End-to-end (`np=1` / `np=8`) | Full head | **up to 184.6 t/s** *(JSON `np=8`)* | **+1.5% to +4.8%** |

*¹ Full LM-head MTP baselines were measured in the initial 1-bit FP16-LUT prototype commit; the 3-bit bit-sliced PopSieve kernel adds a further 1.16x–1.59x speedup over that v1 LUT shortlist (see [docs/deepdive.md](docs/deepdive.md#7-detailed-prototype-measurements) for the full breakdown).*

---

## Quick Start (Reference C99 Library & Model Analyzer)

Requires a C99 compiler (`gcc`/`clang`), `cmake`, and Python 3 + `numpy` (no `gguf`, `safetensors`, or `torch` packages required):

```bash
# 1. Build portable C99 reference library (libpopsieve.so / libpopsieve.a) and run tests
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
python3 tests/test_python.py

# 2. Analyze any local GGUF (single or split) or Safetensors LM head
python3 python/popsieve_analyze.py --quick /path/to/model.gguf
python3 python/popsieve_analyze.py --quick --hadamard /path/to/model.gguf --activations hidden_states.npy
```

---

## Roadmap

- [x] High-level overview (`README.md`) & technical deep dive ([`docs/deepdive.md`](docs/deepdive.md))
- [x] **Portable Reference & Simulator (`include/`, `reference/`, `python/`):** C99 reference library (`F32`/`F16`/`BF16`/`Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_K`) with native orthogonal Fast Walsh-Hadamard rotation (`use_hadamard`), unit tests, and zero-dependency GGUF/Safetensors recall@k + bandwidth analyzer across 1b/2b weights and 1b–4b activations
- [x] **Multi-Backend PoCs (`backends/`):** Standalone **x86-64 AVX2 / ARM64 NEON CPU SIMD** and **AMD ROCm/HIP** (`gfx1030` & `gfx906`) bit-exact PoCs (including in-LDS GPU FWHT) & microbenchmarks *(CUDA / Metal / Vulkan ports planned)*
- [x] **Cross-Model, Hadamard & Literature Baseline Study ([`benchmarks/`](benchmarks/README.md)):** Real pre-LM-head activation analysis on Inkling-2-Mini & Qwen4-35B-A3B, native Hadamard 1-bit (`99.6–99.7% R@16` at half the VRAM & 16–31% faster than 2-bit full), byte-matched literature baselines (SVD-Softmax, Cluster Routing, Static Pruning), 7-model archetype survey, and CPU/GPU silicon timings

---

## Acknowledgments & License

PopSieve builds on the 1-bit sign-shortlist + exact Stage-2 rerank concept pioneered in [`gufo-org/gufo`](https://github.com/gufo-org/gufo) (including energy-selected sign dimensions and 2-bit sketch insights on Inkling 2), generalizing it with symmetric odd bit-sliced activations, dynamic activation-energy plane skipping, joint additive head scoring, and engine/processor portability.

Licensed under the MIT License — see [LICENSE](LICENSE).
