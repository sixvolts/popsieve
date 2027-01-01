# PopSieve Technical Deep Dive

This document details the mathematical formulation, memory layout, algorithmic extensions, hardware mappings, exact-fallback invariants, and planned experiment matrix behind **PopSieve**.

![PopSieve Two-Stage Architecture](assets/popsieve-architecture.png)

> **Prototype vs. Generalized Design:** Sections 2–6 describe the generalized PopSieve architecture alongside exact details from our initial `llama.cpp` AMD HIP prototype. Currently, the prototype implements `Q4_K`/`Q6_K`/`Q8_0` base heads (`K <= 8192`, `V >= 32768`), `BF16`/`F16`/`Q8_0` DSpark Markov heads (`R <= 1024`), `F32` activations, fused Stage-2 `F32` bias, and post-gather `logit_scale`/`softcap`. The standalone PopSieve specification generalizes this to `FP16`/`BF16`/`FP8` base heads, `F16` activations, fused epilogues, and automatic 1-bit vs. 2-bit weight sketch selection.

---

## 1. Bandwidth Motivation

For an output projection $z = W x$ with vocabulary size $V$ and hidden dimension $K$, a decode step with small batch size $N \in [1, 16]$ is almost purely memory-bandwidth bound. Every step reads the full $V \times K$ weight matrix. Using consistent binary units (`GiB` / `MiB`) and including the `+1` `float32` per-row scale plane in the 1-bit index:

| Model Family | Vocab ($V$) | Hidden ($K$) | Full Head (`Q4_K` / `Q8_0` / `BF16`) | 1-bit Index Size | Stage-1 Compression |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 / Qwen3.8 / Qwen4 | 248,320 | 2,048–5,120 | 0.27–0.67 / 0.50–1.26 / 0.95–2.37 GiB | 62–153 MiB | ~4.4x–15.9x |
| Gemma 4 | 262,144 | 2,560–5,376 | 0.35–0.74 / 0.66–1.40 / 1.25–2.62 GiB | 81–169 MiB | ~4.4x–15.9x |
| Muse-Glimmer 1.5 | 152k–256k | 6,656 | 0.53–0.89 / 1.00–1.69 / 1.88–3.17 GiB | 121–204 MiB | ~4.5x–15.9x |
| Inkling 2 / DeepSeek / Llama 3 | 128k–200k | 2,048–7,168 | 0.14–0.75 / 0.26–1.42 / 0.49–2.67 GiB | 32–172 MiB | ~4.4x–15.9x |

*Byte-for-byte 1-bit compression ratios (including the `float32` row scale plane, 1.004–1.016 bits/weight): **~4.43x–4.48x** vs. `Q4_K` (4.5 bpw), **~8.37x–8.46x** vs. `Q8_0` (8.5 bpw), and **~15.75x–15.93x** vs. `FP16`/`BF16` (16 bpw).*

When dynamic activation-energy plane skipping streams $K_{\text{eff}} = 2560$ dims (for $k \le 10$) or $K_{\text{eff}} = 4096$ dims (for $k > 10$, e.g. DFlash2) out of $K = 5120\text{--}6656$, Stage-1 memory traffic drops an additional **1.6x–2.6x** (to **~77–126 MiB** total). Stage 2 then reads only $M \approx 1{,}000\text{--}2{,}000$ rows (<0.8% of $V$): **~2.7–10.1 MiB** for `Q4_K`/`Q8_0` (`K = 2560–5120`) or **~19–25 MiB** for `BF16` (`K = 5120–6656`).

### 1.2 Lineage: Comparison to `gufo-org/gufo`'s Original 1-Bit Shortlist

PopSieve builds directly on the load-time 1-bit sign shortlist + exact Stage-2 rerank concept pioneered in [`gufo-org/gufo`](https://github.com/gufo-org/gufo) (`SignScoresChunkTopKernel` + `Q8GatherLogits` for NemoChonk-Nano, `nemochonk_mega_batch.hip` multi-row reuse, and the Inkling 2 Mini 2-bit sketch findings). It generalizes that foundation along five axes:

| Axis | Original `gufo` Concept | PopSieve |
| --- | --- | --- |
| **Stage-1 scoring primitive** | 1-bit weights × FP16 activations via **shared-memory nibble LUTs** | 1-bit (or 2-bit) weights × **3-bit symmetric odd bit-sliced activations** via pure integer **`XOR + POPCNT`** |
| **Dimension skipping** | **Static at load time:** permanently drops the lowest-energy 50% of weight columns (`kSignDims = 1536` of `3072`) | **Dynamic per micro-batch:** stores all words word-major (`[n_words + 1, V_pad]`) and streams only the top-$w_{\max}$ activation-energy words at runtime |
| **Row magnitude scaling** | Pure sign match (assumes relatively uniform row norms) | Stores per-row `alpha_v = mean(\|W_v\|)` with exact centering before scaling, preserving ranking across uneven row norms and enabling calibrated base logits |
| **Memory layout & diversity** | Contiguous chunks + adjacent-pair 8-byte loads | **Wave-interleaved** (`slot = wave * 256 + local`) for coalesced 128-bit loads *and* stratified BPE token diversity across waves with no global sort |
| **Scope & head types** | NemoChonk `Q8_0`/`Q6_K` draft head in HIP | Format-, engine-, and hardware-portable; adds **joint 1b+2b additive heads** (DSpark Markov delta), mixed per-row `top_k`, and automatic exact fallback |

**Tradeoff:** Retaining all sign words plus `alpha_v` uses ~2x the index memory of a static 50%-pruned sign table (e.g., ~100 MiB vs. ~50 MiB for `V=256k, K=3072`), in exchange for following non-stationary activation spikes dynamically and widening $K_{\text{eff}}$ on the fly for larger `top_k` requests without rebuilding the index. Static column pruning can still be enabled when VRAM is strictly constrained (and is included as an ablation mode in the PopSieve analyzer).

---

## 2. Mathematical Formulation

### 2.1 Load-Time 1-Bit Weight Index

Given an unmodified LM head $W \in \mathbb{R}^{V \times K}$ (stored in any floating-point or block-quantized format), PopSieve constructs two load-time arrays with zero training:

1. **Binary sign matrix** $S \in \{-1, +1\}^{V \times K}$, packed 32 dims per `uint32_t` word:

   ```math
   S_{v, j} = \begin{cases} +1 & \text{if } W_{v,j} \ge 0 \quad (\text{bit } = 1) \\ -1 & \text{if } W_{v,j} < 0 \quad (\text{bit } = 0) \end{cases}
   ```

2. **Per-row mean-magnitude scale** $\alpha_v \in \mathbb{R}_{\ge 0}$:

   ```math
   \alpha_v = \frac{1}{K} \sum_{j=0}^{K-1} |W_{v, j}|
   ```

Under the standard XNOR-Net / binary-sketch approximation $\hat{W}_{v,j} = \alpha_v S_{v,j}$, the approximate logit for row $v$ and query $x \in \mathbb{R}^K$ is:

```math
\hat{z}_v = \alpha_v \sum_{j=0}^{K-1} S_{v,j} x_j
```

> **Why keep $\alpha_v$?** LM-head rows have widely varying norms (frequent tokens, punctuation, and rare/unused tokens differ in $\|W_v\|_1$ by 2–5x). Dropping $\alpha_v$ collapses Top-1 recall on many checkpoints; multiplying by a single `float32` $\alpha_v$ per row costs only **0.5%–1.6%** extra memory (1.56% at $K = 2048$, 1.25% at $K = 2560$, <1% for $K > 3200$) and restores calibrated ranking.

### 2.2 Symmetric Odd $b$-Bit Bit-Sliced Activations

Earlier 1-bit shortlist prototypes used small lookup tables (e.g., 4-bit nibble FP16 LUTs in shared memory) to accumulate $\sum_j S_{v,j} x_j$. On modern GPUs, LUT gathers suffer from shared-memory bank conflicts, register pressure, and non-trivial setup overhead per row.

PopSieve replaces LUTs with **symmetric odd $b$-bit bit-sliced quantization** of $x$ (default $b = 3$, configurable $b \in \{1, 2, 3, 4\}$):

1. Compute the activation RMS and clip threshold:

   ```math
   \text{rms}(x) = \sqrt{\frac{1}{K} \sum_{j=0}^{K-1} x_j^2}, \qquad c = 3 \cdot \text{rms}(x)
   ```

2. Map each $x_j \in [-c, +c]$ uniformly to the $2^b$ symmetric odd integers $\mathcal{Q}_b = \{-(2^b - 1), \dots, -3, -1, +1, +3, \dots, +(2^b - 1)\}$ (for $b = 3$: $\{-7, -5, -3, -1, +1, +3, +5, +7\}$). Let:

   ```math
   u_j = \text{clamp}\!\left(\left\lfloor \frac{\text{clamp}(x_j, -c, c) + c}{2c} \cdot 2^b \right\rfloor,\; 0,\; 2^b - 1\right) \in \{0, \dots, 2^b - 1\}
   ```

   Then the quantized odd value decomposes cleanly into $b$ binary bitplanes with **zero zero-point offset**:

   ```math
   q_j = 2 u_j - (2^b - 1) = \sum_{p=0}^{b-1} 2^p \, (2 u_{j,p} - 1)
   ```

   where $u_{j,p} \in \{0, 1\}$ is bit $p$ of $u_j$, so $b_{j,p} = (2 u_{j,p} - 1) \in \{-1, +1\}$.

3. **Pure `XOR + POPCNT` inner product:**
   For any binary bitplane $p \in \{0, \dots, b-1\}$ and 32-element word $w$, let $W_{v,w}$ be the 32-bit sign word of row $v$ and store the **pre-inverted** activation bitplane $\tilde{X}_{p,w} = \neg X_{p,w}$ in shared/LDS/L1 cache once per query. The number of matching signs (`+1 * +1` or `-1 * -1`) in word $w$ is:

   ```math
   m_{v,p,w} = \text{popcnt}\!\left(W_{v,w} \oplus \tilde{X}_{p,w}\right)
   ```

   Summing over all $n_w$ active words ($K_{\text{eff}} = 32 n_w$ dimensions):

   ```math
   \text{acc}_v = \sum_{j \in \text{active}} S_{v,j} q_j = 2 \sum_{p=0}^{b-1} 2^p \sum_{w \in \text{active}} \text{popcnt}\!\left(W_{v,w} \oplus \tilde{X}_{p,w}\right) - (2^b - 1) K_{\text{eff}}
   ```

   Notice that the centering constant $-(2^b - 1) K_{\text{eff}}$ **must be subtracted before multiplying by $\alpha_v$** because $\alpha_v$ varies per row; keeping the exact centered integer accumulator $\text{acc}_v$ preserves unbiased score calibration across rows of different norms.

4. **Calibrated approximate logit (for joint additive scoring):**
   When calibrated approximate logits are required (e.g., to combine with an additive head in Section 4.1), PopSieve evaluates all planes ($K_{\text{eff}} = K$, no plane skipping so logit magnitude stays unbiased) and multiplies by the activation bin half-width $\Delta_x = c / 2^b$:

   ```math
   \Delta_x = \frac{c}{2^b}, \qquad \hat{z}_v = \alpha_v \cdot \Delta_x \cdot \text{acc}_v
   ```

   *(For pure Stage-1 ranking on a single head, $\Delta_x > 0$ is a query constant and can be factored out.)*

> **Why $b = 3$ is the sweet spot:** Going from $b = 1$ (2 levels) to $b = 3$ (8 odd levels) eliminates nearly all activation quantization noise while adding only 2 extra ALU `XOR + POPCNT` instructions per 32-bit weight word—**zero extra HBM/GDDR6 weight reads**, since $W_{v,w}$ is loaded once into a register and tested against $\tilde{X}_{0,w}, \tilde{X}_{1,w}, \tilde{X}_{2,w}$ from LDS/L1.

---

## 3. Memory Layout & Dynamic Activation-Energy Plane Skipping

### 3.1 Wave-Interleaved, Word-Major Index Layout

Let $R_w = 256$ rows per tile/wave group (matching 4x Wave64 or 8x Wave32 on GPU, or a cache-friendly SIMD block on CPU), $n_{\text{waves}} = \lceil V / R_w \rceil$, $V_{\text{pad}} = n_{\text{waves}} \cdot R_w$, and $n_{\text{words}} = \lceil K / 32 \rceil$.

Vocabulary rows are permuted into interleaved slots:

```math
\text{slot } s = \text{wave} \cdot R_w + \text{local} \quad \Longleftrightarrow \quad \text{orig\_row} = \text{local} \cdot n_{\text{waves}} + \text{wave}
```

And stored **word-major** in a single contiguous `uint32_t` array of row-major shape **`[n_words + 1, V_pad]`** *(ggml column-major `ne = [V_pad, n_words + 1]`)*.
- Words `0 .. n_words - 1`: `table[w * V_pad + s]` holds the 32 weight sign bits for slot $s$, word $w$.
- Word `n_words`: `table[n_words * V_pad + s]` holds `bitcast<int32>(alpha[orig_row])`.
- Padding slots (`orig_row >= V`) are zeroed at index build time; at runtime, any slot with `orig_row >= V_limit` is masked to $-\infty$ during top-$r$ selection.

**Why this layout matters:**
1. **Coalesced vectorized reads:** Adjacent lanes read contiguous `uint4` / `uint32` vectors within `table[w * V_pad + wave * R_w + ...]`, achieving 100% cache-line utilization.
2. **Stratified global diversity without global sort:** Striding `orig_row` across `n_waves` spreads clustered BPE token IDs (ASCII, CJK, code, special tokens) evenly across waves, so taking the top $r \in \{1, 2\}$ candidates per 256-row wave produces a shortlist of $M = r \cdot n_{\text{waves}}$ candidates (~1,000–2,000 at $r = 2$ for $V = 128\text{k}\text{--}256\text{k}$) with zero inter-block synchronization.
3. **O(1) plane skipping:** Because words are the outer dimension, skipping a low-energy 32-dim word $w$ skips the entire contiguous plane `table[w * V_pad + ...]` with zero wasted DRAM traffic.

### 3.2 Dynamic Per-Batch Activation-Energy Plane Skipping

Earlier 1-bit shortlist designs ranked columns statically at load time by weight energy ($\sum_v W_{v,j}^2$) and permanently dropped half the columns. Because transformer hidden states are non-stationary across tokens and domains, a channel with modest average weight variance can carry a large activation spike on a given token.

PopSieve instead ranks **32-dim activation words dynamically per micro-batch** (chunked up to $N_{\text{chunk}} = 8$ queries so active words remain tailored to each micro-batch):

1. Compute **per-row normalized** word energy so no single high-norm query dominates selection:

   ```math
   E_w = \sum_{n=0}^{N_{\text{chunk}}-1} \frac{\sum_{j=32w}^{32w+31} x_{n,j}^2}{\sum_{j=0}^{K-1} x_{n,j}^2}
   ```

2. If $n_{\text{words}} > w_{\max}$, select the top $w_{\max}$ words by $E_w$ into a small shared-memory index table `active_words[w_max]`.
3. Stream **only** those $w_{\max}$ planes from the sign index.

In our `llama.cpp` prototype:
- Default cap $w_{\max} = 80$ words ($K_{\text{eff}} = 2560$ dims) for MTP / DFlash1 ($k \le 10$).
- Default cap $w_{\max} = 128$ words ($K_{\text{eff}} = 4096$ dims) for DFlash2 selector lattices ($k > 10$, e.g. top-16 candidate lattices).
- For models with $K \le 2560$ (or calibrated DSpark base scores), all words are active (100% of dims read).

---

## 4. Extensions: Joint Additive Heads & 2-Bit Weight Sketches

### 4.1 Joint Additive Head Scoring (DSpark Markov Heads)

Some speculative architectures do not compute logits from a single matrix multiply. In **DSpark** (e.g., Inkling-2-Mini), each block position $t$ computes:

```math
z^{(t)} = \underbrace{W_{\text{out}} x^{(t)}}_{\text{base logits (once per block)}} + \underbrace{M_2 h^{(t)} + b}_{\text{Markov step correction}}
```

Because $M_2 h^{(t)}$ shifts token rankings substantially between Markov steps, shortlisting on $W_{\text{out}} x^{(t)}$ alone yields poor recall.

PopSieve solves this with **joint bitwise scoring**:
1. **Base pass (once per block):** Run calibrated Stage 1 on `W_out` (all words active, $K_{\text{eff}} = K$) to emit calibrated `FP16` approximate base logits $\hat{z}_{\text{base}}^{(t)}[s]$ in wave-interleaved slot order.
2. **Load-time 2-bit Markov table:** Pack `M_2` (rank $R \ll K$, e.g. $R = 256\text{--}512$, prototype up to $R = 1024$) into a **2-bit symmetric odd** $\{-3, -1, +1, +3\}$ sign ($S$) + high-magnitude ($H$) table aligned to the **exact same** `V_pad` interleaved slot order. With threshold $\tau_v = 1.23 \cdot \frac{1}{R}\sum_{j=0}^{R-1} |M_2[v,j]|$ (the Gaussian Lloyd-Max ratio $0.9816 / \sqrt{2/\pi} \approx 1.2302$), let $\text{hi\_cnt}_v = |\{j : |M_2[v,j]| > \tau_v\}|$ and use the **L1-norm-preserving** per-row scale:

   ```math
   \beta_v = \frac{\sum_{j=0}^{R-1} |M_{2}[v, j]|}{R + 2 \cdot \text{hi\_cnt}_v}
   ```

   Store $\beta_v$, $\text{hi\_cnt}_v$, and the pre-permuted `F32` bias $b[s]$ aligned to `V_pad`.
3. **2-bit `XOR + AND + POPCNT` scoring:** For each activation bitplane $p$ with pre-inverted word $\tilde{h}_{p,w}$, let $a = S_{v,w} \oplus \tilde{h}_{p,w}$. Since a high-magnitude weight contributes $3 = 1 + 2$, the exact centered 2-bit accumulator is:

   ```math
   \text{acc}_v^{(2\text{b})} = 2 \sum_{p=0}^{b-1} 2^p \sum_{w} \Big(\text{popcnt}(a) + 2 \cdot \text{popcnt}(a \land H_{v,w})\Big) - (2^b - 1)\big(R + 2 \cdot \text{hi\_cnt}_v\big)
   ```

   This costs $b$ XORs, $b$ ANDs, and $2b$ POPCNTs per 32-dim word.
4. **Per-step joint shortlist & Stage-2 exact gather:** Score $\hat{z}_{\text{base}}^{(t)}[s] + \beta_v \Delta_h \text{acc}_v^{(2\text{b})} + b[s]$ in registers, select top-$r$ per wave, and evaluate exact $W_{\text{out}}[\text{id}] \cdot x^{(t)} + M_2[\text{id}] \cdot h^{(t)} + b[\text{id}]$ over only the $M$ shortlisted IDs.

On V620 (Inkling-2-Mini + DSpark, `n_max=7`), this cuts draft latency from **5.40 ms/round to 2.82 ms/round (1.92x)** with identical `85/245` accepted tokens and **+0.8% to +9.0%** end-to-end server throughput across prose, code, and JSON at `np=1` and `np=8`.

### 4.2 Adaptive 2-Bit Weight Sketches & Orthogonal Hadamard Rotation

Experiments in [`gufo-org/gufo`](https://github.com/gufo-org/gufo) showed that while 1-bit weights achieve very high Top-1 recall on models like NemoChonk, high-kurtosis / outlier-heavy LM heads (such as Inkling 2) can see unrotated 1-bit Top-16 recall dip substantially. PopSieve provides **two** complementary solutions:

1. **Orthogonal Randomized Walsh-Hadamard Rotation (`use_hadamard = 1`, recommended option for full-`K` 1-bit; defaults to `0` in the C API for backwards compatibility):**
   Because an orthogonal matrix $Q^\top Q = I$ preserves inner products exactly ($(Q w_v)^\top (Q x) = w_v^\top x$), rotating the weights **once at load time** ($W' = W Q^\top$) and rotating incoming activations on the fly ($x' = Q x$) spreads extreme outlier channels uniformly across all $K$ coordinates without changing a single logit—and **Stage 2 still reads unmodified `W` and `x`**.
   - **Block-FWHT construction:** For power-of-2 $K \le 8192$ (e.g., `2048`, `4096`), $Q = H_K D_1$ (random $\pm 1$ Rademacher diagonal followed by normalized Fast Walsh-Hadamard Transform). For non-power-of-2 even $K$ (e.g., `2304 = 9 × 256`) or $K > 8192$ (capped to `block <= 8192` so each FWHT block fits in 32 KiB GPU LDS), PopSieve runs a **2-round** transform $Q = H_{\text{blk}} D_2 P H_{\text{blk}} D_1$ with a deterministic permutation $P$ between rounds so energy mixes globally across all blocks.
   - **Measured impact:** Collapses real hidden-state `max/rms` outlier ratios from `10.72× → 3.62×` (Inkling-2-Mini) and `12.11× → 3.54×` (Qwen4-35B-A3B), lifting 1-bit `R@16` on Inkling-2-Mini from `90.3% → 99.6%` (`R@40`: `85.3% → 98.5%`)—**beating unrotated 2-bit full at half the VRAM and bandwidth**, for only `~7 µs` on V620 and `<15 µs` on CPU.
   - **Tradeoff with plane skipping:** Because Hadamard rotation flattens channel energy skew, it pairs best with **full-`K` 1-bit**; when aggressively streaming a sub-50% slice of a very wide `K` (`dynamic_x`), unrotated plane skipping preserves natural channel energy concentration.

2. **2-Bit Weight Sketches (`weight_bits = 2`):**
   A 2-bit symmetric odd weight sketch $\{-3, -1, +1, +3\}$ reuses the **exact same** two-plane `XOR + AND + POPCNT` identity from Section 4.1:
   - Memory footprint is ~2x the 1-bit index: still **~2.2x** smaller than `Q4_K`, **~4.2x** smaller than `Q8_0`, and **~7.9x** smaller than `FP16`/`BF16`.
   - Combining `weight_bits = 2` with `use_hadamard = 1` pushes full-`K` recall to **100.0% R@16 / 99.9% R@40** when ultra-strict large-`k` recall is needed.

### 4.3 Production GPU Engine Implementation Notes (Lessons from `llama.cpp` V620 & MI50)

Porting Hadamard PopSieve into production `llama.cpp` inference engines (`gfx1030` Wave32 and `gfx906` Wave64 with canonical and GCN-repacked weights) surfaced six high-leverage design patterns for CUDA, Metal, Vulkan, vLLM, SGLang, or MLX implementations:

1. **Zero-VRAM, table-free 2-round FWHT (stateless hash + in-place involution):**
   The portable C99 reference stores explicit `d1[K]`, `perm[K]`, `d2[K]` arrays for arbitrary seeded permutations, but a GPU engine can eliminate **all** rotation metadata and secondary scratch buffers:
   - Generate Rademacher $\pm 1$ signs on the fly with a stateless MurmurHash3 `fmix32` integer hash (`0` bytes persistent VRAM, `0` extra graph tensors).
   - For non-power-of-2 even $K = n_{\text{blks}} \cdot B \le 8192$ ($B = K \mathbin{\&} -K$, e.g. `2304 = 9 × 256`, `5120 = 5 × 1024`, `6656 = 13 × 512`), replace Fisher-Yates with the exact **in-place involution**:

     ```math
     P(b, i) = \big((i - b) \bmod n_{\text{blks}},\; i\big)
     ```

     Guarding swaps with `if (b < b2) swap(s[c], s[c2])` makes every pair single-writer and race-free inside a **single** $\le 32\text{ KiB}$ LDS buffer (`s[K]` for $K \le 8192$), while exchanging $\lfloor B / n_{\text{blks}} \rfloor$ or $\lceil B / n_{\text{blks}} \rceil$ elements between every pair of blocks (virtually identical `10.72× → 3.64×` outlier collapse on real Inkling-2-Mini activations vs. `3.62×` for Fisher-Yates). *(Note: for exotic widths where $n_{\text{blks}} > B$, e.g. $K = 1056 = 33 \times 32$, each block maps into $B$ distinct block indices while remaining strictly orthogonal $Q^\top Q = I$.)*
   - Fuse `1.0f / sqrtf((float) B)` into the final butterfly stage (`h == B / 2`) to eliminate a separate LDS rescaling pass and `__syncthreads()`.
2. **Disable default word-skipping (`max_active_words = 0`) when Hadamard is active:**
   Because orthogonal FWHT deliberately delocalizes activation energy uniformly across all $K$ coordinates, leaving a default `dynamic_x` word cap (`80`/`128` words) active on wide-$K$ models (`K > 2560`) discards 20–50% of rotated signal energy. Treat **Hadamard + full $K$** and **unrotated + `dynamic_x` plane skipping** as mutually exclusive defaults (unless overridden explicitly). On Qwen3.8-27B (`K = 5120`), removing the default cap under Hadamard lifted top-40 full-head overlap from `37/40` (unrotated or capped-Hadamard on V620; `34/40` capped-Hadamard on MI50) to **`40/40`** on V620 (`39/40` on MI50) and top-10 from `8/10` to **`10/10`**.
3. **Hadamard makes `3b @ 3σ` activations optimal again:**
   Unrotated activations needed `4b @ 6σ` solely to survive `11–27×` RMS outlier spikes. Once Hadamard collapses `max/rms` to `~3.5×` (sub-Gaussian), `3b @ 3σ` already reaches `10/10` top-10 (`9.7/10` avg on MI50 Inkling-2) and `38–40/40` top-40 overlap on real models while saving **25% bitplane LDS** (`25.25` vs `33.25 KiB` total Stage-1 LDS at `K = 8192, N = 8`) and **25% Stage-1 ALU** over 4-bit—preserving 2-block/CU occupancy at batched `N = 8`.
4. **Dedicated `rotate_x` launch + tiled scratch pool (`<= 64` rows) beats in-kernel rotation:**
   Adding `s_x[K]` ($\le 32\text{ KiB}$) inside the Stage-1 scoring kernel breaks 2-block/CU occupancy at wide $K$ (e.g. $K \ge 5120$) and redundantly rotates `x` on every block in the grid (~100–250× duplicate work). Launching a dedicated 1-block-per-row `rotate_x` kernel into a **tiled pool buffer** (`rot_tile = min(N, 64)`, $\le 2\text{ MiB}$ even at $K = 8192$) rotates each row once, caps peak VRAM for large $N$, keeps Stage-1 peak occupancy, and adds ~0% measurable end-to-end latency overhead.
5. **FP32 overflow/underflow guard & non-finite sanitization inside FWHT:**
   A single `NaN`/`Inf` entry in `x` poisons all $K$ outputs during an unguarded butterfly, and extreme finite inputs $> \text{FLT\_MAX} / B$ can overflow to $\infty - \infty = \text{NaN}$. Pre-checking `max_abs` (rescaling nonzero `max_abs` outside $[10^{-20}, 10^{30}]$, ideally with exact power-of-2 `ldexpf(1.0f, ±64)`) and zeroing non-finite inputs before Round 1 keeps normal rows bit-exact and prevents internal butterfly `NaN`s on adversarial activations.
6. **Graph-reuse & multi-consumer consistency:**
   In graph-caching engines (`llama.cpp`, CUDA/HIP Graphs), `use_hadamard` must be part of the graph-reuse key (`allow_reuse()` / graph hash) and propagated identically to **every** consumer of the sign table (both `shortlist` and DSpark's calibrated `dspark_approx_base` / `base_approx`), while leaving auxiliary unrotated heads (such as DSpark's 2-bit Markov `w2`) untouched.

---

## 5. Stage 2: Exact Gather-GEMV & Fallback Invariants

### 5.1 Stage-2 Gather-GEMV

Stage 2 takes `CandidateIDs[N, M]` (`M ~ 1,000–2,000`) and evaluates exact inner products against the **unmodified original weights** `W` (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `FP8`, etc.):
- Multiple candidates per block (4–8 warps/wavefronts per block, one candidate per warp) cooperatively compute `W[id, :] · x[n, :]` for each query `n = blockIdx.y`.
- Optional bias, logit scale, and softcapping (`tanh`) are applied before the final top-$k$ reduction.
- **Per-row mixed $k$:** In batched serving (`N > 1`), different active slots often request different `top_k` (e.g., slot 0 greedy `k=1`, slot 1 `k=10`, slot 2 `k=40`). Stage 2 runs a single Stage-2 top-$k$ reduction with $k_{\max} = \max_{n} k_n$ and slices each output row cleanly to its exact $k_n$.

### 5.2 Exactness & Automatic Fallback Rules

PopSieve must **never** silently alter semantics when full-vocabulary logits are required. An engine integration should gate PopSieve on all of the following:

1. **Sampler eligibility (active rows only):** Every *active* output row in the batch must be either greedy (`k = 1`) or pure `top_k` with $1 \le k \le k_{\text{cap}}$ (e.g., $k_{\text{cap}} = 64$). Idle slots must **not** disable PopSieve for active slots.
2. **No full-vocabulary post-processors:** Automatically fall back to the full LM head if any active row requests:
   - Probability-truncating samplers requiring full-vocab softmax (`top_p`, `min_p`, `typical_p`, `xtc`, `mirostat`, `top_n_sigma`),
   - Token-level logprobs (`n_probs > 0`) or raw full-vocab logits (`want_raw_logits`),
   - Full-vocab logit biases, repeat/DRY penalties, or constrained grammars applied before top-$k$.
3. **No unindexed dynamic weight adapters:** Automatically fall back if dynamic LoRA adapters, Hadamard transforms, or unabsorbed external weight scales apply to `W` (unless folded into the index).
4. **Zero-output catch-up batches:** When a speculative draft catch-up batch requests `0` output logits, skip **both** the full LM head and PopSieve entirely.

---

## 6. Hardware Portability & Minimal Engine Contract

### 6.1 Portable Hardware Primitives

| Processor / API | Stage-1 Bitwise Primitive | Shared / Fast Memory | Wave / Tile Reduction |
| --- | --- | --- | --- |
| **AMD ROCm / HIP** (GCN, RDNA, CDNA) | `v_xor_b32` + `v_bcnt_u32_b32` (`__popc`); RDNA 3.5 also supports native 4-bit `v_dot8_i32_iu4` | 64 KiB LDS (pre-inverted $\tilde{X}$) or 16 KiB scalar L1 (`address_space(4)`) | `__shfl_xor` / DPP `XorLane` (Wave32 / Wave64) |
| **NVIDIA CUDA** | `^` + `__popc` (or `LOP3` + `POPC`) | Shared memory / L1 | `__shfl_xor_sync` (Warp32) |
| **Apple Metal** | `^` + `popcount()` | Threadgroup memory | `simd_shuffle_xor` (SIMD32) |
| **Vulkan Compute** | `^` + `bitCount()` | `shared` workgroup memory | `subgroupShuffleXor` |
| **x86-64 CPU** | AVX-512 `VPOPCNTDQ` / AVX2 `VPSHUFB` | L1d cache (32–48 KiB) | Register/tile top-$r$ |
| **ARM64 CPU** | NEON `veorq_u8` + `vcntq_u8` / SVE | L1d cache | Register/tile top-$r$ |

### 6.2 Minimal Engine Integration Contract

To make PopSieve easy to drop into `llama.cpp`, `gufo`, `vLLM`, `SGLang`, `MLX`, or custom engines, the standalone C99 library (`include/popsieve.h`) exposes a minimal 4-operation interface (`popsieve_index` stores `V`, `V_limit`, `V_pad`, `K`, `weight_bits`, and `tile_rows` metadata):

```c
// 1. Load-time index build (1-bit or 2-bit weight sketch, optional orthogonal Hadamard rotation)
popsieve_status popsieve_build_index(
    const popsieve_tensor * W,          // [V, K] original weights
    const popsieve_config * cfg,        // weight_bits (1|2), tile_rows (256), use_hadamard (0|1), hadamard_seed, ...
    popsieve_index        * out_index); // wave-interleaved [n_words + 1, V_pad] table + row scales + FWHT params

// 2. Stage 1: Bit-sliced XOR+POPCNT shortlist (applies FWHT to X automatically if index->use_hadamard)
popsieve_status popsieve_shortlist(
    const popsieve_index            * index,
    const popsieve_tensor           * X,       // [N, K] F32/F16/BF16 activations (unmodified)
    const popsieve_shortlist_params * params,  // act_bits (3|4), clip_sigma, r_per_wave (2), max_words, energy_mode
    popsieve_tensor                 * out_ids, // [N, M] I32 candidate token IDs
    void                          * stream);

// 2b. Helper: Apply the index's deterministic orthogonal FWHT rotation to [n_rows, K] F32 vectors
popsieve_status popsieve_hadamard_apply(
    const popsieve_index * index,
    const float          * in_vec,      // [n_rows, K] F32 (may alias out_vec for in-place)
    float                * out_vec,     // [n_rows, K] F32 rotated output
    int32_t                n_rows);

// 3. Stage 2: Exact gather-GEMV rerank + per-row top-k
popsieve_status popsieve_gather_rerank(
    const popsieve_tensor * W,          // unmodified original weights
    const popsieve_tensor * X,          // [N, K] activations
    const popsieve_tensor * cand_ids,   // [N, M] I32 candidates from Stage 1
    const int32_t       * row_k,      // [N] optional per-row requested k_n (1 <= k_n <= k_max)
    int32_t               k_max,      // output column width (= max_n row_k[n])
    const popsieve_epilog * epilog,     // optional logit_scale, softcap, bias
    popsieve_tensor       * out_logits, // [N, k_max] F32 exact sorted logits
    popsieve_tensor       * out_ids,    // [N, k_max] I32 exact sorted token IDs
    void                * stream);

// 4. Optional: Joint additive head shortlist (DSpark / residual Markov heads)
//    Use popsieve_joint_shortlist_calibrated() to apply each index's empirical score_gain
//    (~1.57x for 1-bit base, ~1.17x for 2-bit delta) so base + delta + exact F32 bias sum on the same logit scale.
popsieve_status popsieve_joint_shortlist(
    const popsieve_tensor           * approx_base, // [N, V_pad] F16/F32 calibrated base scores (K_eff == K)
    const popsieve_index            * delta_index, // 1b/2b sign+mag table + hi_cnt + scales (aligned to V_pad)
    const popsieve_tensor           * H,           // [N, R] F32/F16/BF16 residual head input
    const float                   * bias_perm,   // [V_pad] optional pre-permuted F32 bias
    const popsieve_shortlist_params * params,      // act_bits, r_per_wave, max_words, energy_mode, ...
    popsieve_tensor                 * out_ids,     // [N, M] I32 candidate token IDs
    void                          * stream);
```

### Engineering Notes (MI100 / Wave64 & Stateless Rotation)
- **Stateless involution FWHT:** Using MurmurHash3 `fmix32` signs and the exact in-place involution $P(b, i) = ((i - b) \bmod n_{\text{blks}}, i)$ eliminates rotation metadata VRAM (`0 B`), keeps LDS at $K \times 4\text{ B} + 32\text{ B}$ ($\le 32.1\text{ KiB}$ up to $K = 8192$), fuses $1/\sqrt{\text{block}}$ into the final butterfly, and guards extreme magnitudes via exact power-of-2 `ldexpf(1.0f, ±80)`.
- **Tighter clips under Hadamard (`2.4σ` for 3-bit, `1.96σ` for 2-bit):** Once FWHT Gaussianizes activation coordinates, clipping 3-bit symmetric-odd quantization at $2.4\sigma$ (`-21.9%` MSE) and 2-bit symmetric-odd quantization at $1.96\sigma$ (threshold $\pm 0.98\sigma$, matching Gaussian Lloyd-Max $0.9816\sigma$) maximizes recall at zero runtime cost.
- **`N`-adaptive activation precision (`3b → 2b @ 1.96σ / 1b`):** On high-BW GPUs (e.g., MI100 HBM2e), `N <= 2` is HBM-bound (so `3b @ 2.4σ` is free), while `N >= 3` flips VALU-bound (`v_bcnt_u32_b32` throughput). Stepping down on the same word-major table to **`2-bit @ 1.96σ`** for probabilistic batches (`100% R@1`, `99.0–99.9% R@16`, `1.23–1.55x` faster Stage 1) and **`1-bit` XNOR-POPCNT** for pure greedy batches (`100% R@1`, `1.47–2.44x` faster Stage 1) requires 0 extra VRAM and preserves uniform scalar LDS broadcast across all lanes (whereas row-major split tables regress `N >= 4` due to divergent per-lane LDS reads). Exposed via `popsieve_adaptive_shortlist_params(index, batch_n, greedy)`.
- **Wave64 `kR = 6/8` + per-bitplane `v_bcnt_u32_b32` fusion:** Keeping separate popcount accumulators per `(row, query, bitplane)` on CDNA/GCN Wave64 (`3b: kR <= 6`, `2b: kR <= 8`, `1b: kR <= 8`) compiles directly to fused `v_bcnt_u32_b32` at `0` spills and full 2 blocks/CU occupancy — cutting MI100 `N=6` total `S1+S2+S3` latency on NemoChonk `[5632, 262144]` from `881 → 654 µs` (`3b`), and `Prep+Stage 1` from `532 → 386 µs` (`2b @ 1.96σ`) and `532 → 239 µs` (`1b` XNOR).
- **Joint additive gain calibration:** Raw 1-bit (`mean(|w|)`) and 2-bit (`sum(|w|)/(K + 2·hi_cnt)`) estimates underestimate exact dot products by $\sim 2/\pi \approx 0.637\times$ and $\sim 0.861\times$ respectively relative to exact F32 `bias`. `popsieve_build_index` records the exact empirical multiplier `score_gain = sum(||w||^2) / sum(w_hat · w)` ($\sim 1.57\times$ 1-bit, $\sim 1.16\times$ 2-bit) so `popsieve_joint_shortlist_calibrated` aligns all additive terms on the same scale.
- **Two-pass row-major early exit (`f = 0.50`):** Splitting the rotated table into word-major Phase 1 + row-major Phase 2 with Wave64 `__ballot` compaction delivers `1.37–1.76x` faster Stage 1 at `N=1` (`187 → 106 µs` on NemoChonk, `0.0%` recall loss down to `p_keep = 12%`), while full-`K` word-major with `N`-adaptive `2b/1b` dominates `N >= 4` (full MI100 comparison in [docs/MI100-test.MD](MI100-test.MD#8-multi-stream-n--18-follow-up-three-options-compared-qmask-vs-n-adaptive-3b2b1b-vs-dual-mode-split)).

### Engineering Notes (RDNA 3.5 / Wave32 & Production `gufo` Integration)
- **Native 4-bit `v_dot8_i32_iu4` + scalar-L1 broadcast:** On RDNA 3.5 (`gfx1151`/`gfx1150`), unpacking 1-bit sign words to 4-bit `0/1` nibbles `(bits[w] >> g) & 0x11111111u` and scoring against 4-bit symmetric-odd rotated queries (`clip_sigma = 2.9–3.0`) via `v_dot8_i32_iu4` with `address_space(4)` scalar-L1 query broadcast and precomputed `int16 bias = 2·popcnt(bits) - E` (zero inner-loop popcount) runs with `0` VGPR/scratch spills across all batch sizes.
- **`dim3(n_tiles, n_chunks)` grid ordering for L2/MALL reuse:** When the 1-bit table exceeds cache (`56.7 MiB` vs Strix Halo's `32 MiB` MALL), placing `n_tiles` in `blockIdx.x` co-schedules concurrent row tiles of the same vocab chunk so `view.first` hits in L2/MALL across tiles (**+22–26% Stage-1 speedup** at `N = 14..56` on Inkling-2-Mini, and **1.26–1.93× warm / 1.23–1.63× cold** at `N = 7..28` combined with step-major queries, native `kT = 7, 14` tiles, and 4-plane refinement on Qwen4/Qwen3.8 `head_sketch_estimate`). Single-pass batches (`n_tiles == 1`) additionally use nontemporal loads (`__builtin_nontemporal_load`) to avoid polluting MALL, contributing to **`1.47×` cold-MALL** overall at `N = 1` on Qwen4 `K = 2048`.
- **Cache-line granularity vs word-major early exit:** Attempting early exit inside a word-major `[step][256 rows]` layout at `16%` survival still touches `~75%` of 128-byte RDNA 3.5 MALL lines (`8` `uint4` rows/line), confirming that row-major Phase 2 is required for `N <= 2` early exit.
- **Reusing existing Hadamard head screeners & clustered vocab IDs:** In engines that already maintain a Hadamard-rotated 1-bit head screener (`gufo`'s `ScreenMatrix::prefix` on NemoChonk Nano), reusing it for MTP drafting saves `49.0 MiB` (`51.4 MB`) of redundant sign-table VRAM while jumping real `output.weight` `R@1` from `68.8% → 100.0%` (`R@16`: `50.4% → 99.2%`). Either chunk-strided permutation (`orig = local * n_chunks + chunk`) or a deterministic global 1,023-bin histogram prevents wave-local crowding on clustered low-ID tokens.
- **Numerical & compiler hardening:** Keep query scale dimensionless (`step = 1.0f`) in score/variance passes to prevent `vf*vf` overflow on `1e20..1e37` inputs, apply `ldexpf(±80)` pre-scaling *before* per-column weight multiplication, zero padded tail query slots in `PrepareKernel`, and inspect SGPR spills separately from VGPR spills (`kT = 28` spilled 140 SGPRs on `gfx1151`, whereas `kT = 7/8/14` had `0` inner-loop spills). See [docs/R9700-test.MD](R9700-test.MD#7-production-gufo-rdna-35-gfx1151-integration-gufo-orggufo2764) for full tables.

---

## 7. Detailed Prototype Measurements

Measured on AMD Radeon Pro V620 (`gfx1030`, 32 GB GDDR6, 512 GB/s) and verified for parity on AMD Instinct MI50 (`gfx906`, 32 GB HBM2, 1024 GB/s) in `llama.cpp`:

### Full LM Head vs. PopSieve (Direct Head-to-Head)

| Model & Head | Quant / Dims | Mode | Full LM Head | PopSieve | Gain / Notes |
| --- | --- | --- | ---: | ---: | --- |
| Inkling-2-Mini + DSpark | `Q8_0` head + `BF16` Markov | Draft round (`n_max=7`) | 5.40 ms | **2.82 ms** | **1.92x**, identical 85/245 accepted |
| Inkling-2-Mini + DSpark | `Q8_0` head + `BF16` Markov | Draft round (`n_max=3`) | 3.63 ms | **2.02 ms** | **1.80x**, identical 51/105 accepted |
| Inkling-2-Mini + DSpark | `llama-server` (`np=1`) | Prose / Code / JSON | 66.0 / 75.8 / 73.4 t/s | **70.2 / 80.2 / 74.2 t/s** | **+6.4% / +5.7% / +1.1%**, exact SHA parity on prose/code/temp=0.7 |
| Inkling-2-Mini + DSpark | `llama-server` (`np=8`) | Prose / Code / JSON | 141.6 / 142.6 / 150.0 t/s | **148.7 / 143.7 / 163.5 t/s** | **+5.0% / +0.8% / +9.0%** |
| Muse-Glimmer-1.5-30B + DFlash2 | `Q4_K`, `K=6656`, `n_max=5` | `llama-server` (`np=1`/`8`) | Full head | **up to 184.6 t/s** *(JSON `np=8`)* | **+1.5% to +4.8%** across prose/code/JSON |

### MTP Progression: Full LM Head → v1 FP16-LUT Shortlist → v2 Bit-Sliced 3-Bit PopSieve

| Model & Head | Metric | Full LM Head¹ | v1 FP16-LUT Shortlist² | v2 3-Bit PopSieve² | Total vs. Full / v2 vs. v1 |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B + MTP (`V=248k`) | MTP step (`N=1` / `N=8`) | 1.72 / 2.83 ms | 867 / 1535 us | **687 / 1272 us** | **~2.50x / ~2.22x** *(1.26x / 1.21x vs. v1)* |
| Qwen3.8-27B + MTP (`V=248k`) | MTP step (`N=1` / `N=8`) | 3.11 / 4.10 ms | 1345 / 2442 us | **1161 / 1538 us** | **~2.68x / ~2.67x** *(1.16x / 1.59x vs. v1)* |

*¹ Full LM-head MTP baselines are from the initial v1 shortlist commit (`193ba2798`, where Qwen4 `N=8` v1 LUT measured 1.65 ms vs. 1535 us in `5584ed072`); head-to-head re-runs in a single harness will live in `benchmarks/`.*
*² Measured side-by-side in commit `5584ed072`. In the same commit, enabling `kv_unified` multi-sequence catch-up batching alongside v2 3-bit PopSieve reduced unequal `np=8` catch-up latency from 3296 → 1597 us (Qwen4, 2.06x) and 9134 → 3532 us (Qwen3.8, 2.59x).*

### Production `gufo` RDNA 3.5 (`gfx1151`, Strix Halo) Integration (`gufo-org/gufo#2764`)

| Model & Path | Metric | Baseline | With PopSieve / Sketch Opts | Gain / Notes |
| --- | --- | ---: | ---: | --- |
| **Inkling-2-Mini** DFlash2 (`200k × 2304`) | S1+S2+Top16 (`rows = 7 / 14 / 28 / 56`) | 885 / 1229 / 2017 / 2886 µs | **422 / 573 / 1032 / 2022 µs** | **2.10× / 2.14× / 1.95× / 1.43×**, ~140 MiB VRAM saved, `-17.1%` ctx-4k propose |
| **LFM3** DFlash2 (`65k × 2048`) | S1+S2+Top16 (`rows = 15 / 30 / 45 / 60`) | 355 / 598 / 822 / 925 µs | **232 / 477 / 674 / 892 µs** | **1.53× / 1.25× / 1.22× / 1.04×** |
| **NemoChonk Nano 95B** MTP (`262k × 3072`) | Cold-MALL S1+S2 (`N = 2 / 4 / 8 / 16`) | 482 / 828 / 1659 / 3212 µs | **412 / 468 / 612 / 938 µs** | **1.17×–3.42×**, `-49.0 MiB` VRAM, real `R@1 68.8% → 100.0%`, `R@16 50.4% → 99.2%` |
| **Qwen4-35B-A3B** (`248k × 2048`) | `head_sketch_estimate` (`N = 1 / 7 / 14 / 28`, cold) | 539 / 617 / 801 / 1255 µs | **367 / 474 / 591 / 973 µs** | **1.29×–1.47×** (100% bit-exact) |
| **Qwen3.8-Flash-Next** (`248k × 2560`) | `head_sketch_estimate` (`N = 7 / 14 / 28 / 56`, cold) | 733 / 1166 / 1913 / 3156 µs | **594 / 744 / 1171 / 2166 µs** | **1.23×–1.63×** (`1.93×` warm at `N=14`, 100% bit-exact) |

---

## 8. Cross-Model Experiment Matrix

To systematically answer **"which models and hardware regimes does PopSieve help most?"**, the repository will run an offline simulator + live benchmark sweep across four axes:

### Axis 1: Model Archetypes
1. **Speculative draft heads:** 1-layer MTP (Qwen3.5/3.8, Qwen4, DeepSeek), block-diffusion DFlash1/DFlash2 (Gemma 4, Muse-Glimmer), Markov-head DSpark (Inkling 2, Gemma 4), Eagle3, small standalone draft models.
2. **Ultra-sparse MoEs:** High $V \cdot K / \text{active\_body\_bytes}$ ratio (e.g., 26B–100B total / 2B–4B active with 250k vocab) for direct target decoding under greedy / pure top-$k$.
3. **Compact dense models (0.5B–8B) with 128k–262k vocab:** Where the LM head alone is 20–45% of model weights (e.g., Qwen3.5-0.8B, Gemma4-E4B, Llama-3.2-1B/3B).
4. **Large dense target models (27B–70B):** Expected small standalone gain (body dominates), serving as the lower-bound control group where PopSieve should focus on speculative drafters rather than the target head.

### Axis 2: Bit-Budget & Energy Ablations
- Weight sketch precision: `1-bit` sign vs. `2-bit` `{-3, -1, +1, +3}`.
- Activation precision: `b = 1, 2, 3, 4` symmetric odd bit-slicing, clipping at $2.5\sigma, 3.0\sigma, 3.5\sigma$.
- Channel filtering: full $K$, static weight-energy top-$K_{\text{eff}}$, dynamic per-row-normalized activation-energy top-$K_{\text{eff}}$, and hybrid weight × activation energy.
- Shortlist size: `r_per_wave` $\in \{1, 2, 4\}$ (`M ~ 0.4%–1.6%` of $V$) vs. `recall@1`, `recall@10`, `recall@16`, `recall@40`, and end-to-end speculative acceptance rate.

### Axis 3: LM-Head Quantization Formats
- `F16` / `BF16` / `FP8` / `Q8_0` / `Q6_K` / `Q4_K` — measuring both bandwidth reduction ratio and Stage-2 gather efficiency per format.

### Axis 4: Hardware Regimes
- High-BW discrete GPUs (`MI50`, `V620`, RDNA3/4, NVIDIA RTX/Datacenter), unified-memory APUs / Apple Silicon, and CPU SIMD (`AVX-512`, `AVX2`, `NEON`).
