#include "popsieve_hip.h"

#include <hip/hip_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#define POPSIEVE_HIP_TILE_ROWS  256
#define POPSIEVE_HIP_MAX_CHUNK  8
#define POPSIEVE_HIP_MAX_WORDS  512 /* Supports K up to 16,384 */

#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__) || defined(__GFX13__)
#  define POPSIEVE_DEV_WARP_SIZE 32
#else
#  define POPSIEVE_DEV_WARP_SIZE 64
#endif

static inline __device__ float hip_fp16_bits_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

static inline __device__ __host__ float hip_hadamard_sign(uint64_t seed, int32_t round, int32_t j) {
    uint32_t s_mix = (round == 0) ? (uint32_t)(seed & 0xFFFFFFFFu) : (uint32_t)(seed >> 32);
    uint32_t h = (uint32_t)j ^ s_mix ^ (round == 0 ? 0x504F5053u : 0x49455645u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return (h & 1u) ? 1.0f : -1.0f;
}

template <typename T>
static inline __device__ T ps_shfl_xor(T v, int offset) {
    return __shfl_xor(v, offset, POPSIEVE_DEV_WARP_SIZE);
}

/* Device helper: orthogonal block-FWHT inside s_x[K] with warp-shuffle early stages
 * and 1/sqrt(block_sz) fused into the final butterfly stage.
 */
static inline __device__ void hip_fwht_blocks_lds(float * s_x, int K, int h_block, int tid) {
    const int lane = tid & (POPSIEVE_DEV_WARP_SIZE - 1);
    const int wave = tid / POPSIEVE_DEV_WARP_SIZE;
    const int h_warp_lim = (h_block < POPSIEVE_DEV_WARP_SIZE) ? h_block : POPSIEVE_DEV_WARP_SIZE;
    const float inv_sqrt = 1.0f / sqrtf((float)h_block);
    const bool scale_in_warp = (h_block <= POPSIEVE_DEV_WARP_SIZE);

    for (int base = wave * POPSIEVE_DEV_WARP_SIZE; base < K; base += 256) {
        const int idx = base + lane;
        float v = (idx < K) ? s_x[idx] : 0.0f;
        #pragma unroll
        for (int h = 1; h < POPSIEVE_DEV_WARP_SIZE; h <<= 1) {
            if (h < h_warp_lim) {
                const float peer = ps_shfl_xor(v, h);
                v = ((lane & h) == 0) ? (v + peer) : (peer - v);
            }
        }
        if (idx < K) {
            s_x[idx] = scale_in_warp ? (v * inv_sqrt) : v;
        }
    }
    __syncthreads();

    const int n_pairs = K >> 1;
    const int h_last  = h_block >> 1;
    for (int h = POPSIEVE_DEV_WARP_SIZE; h < h_block; h <<= 1) {
        const int mask = h - 1;
        const bool is_last = (h == h_last);
        for (int p = tid; p < n_pairs; p += 256) {
            const int i0 = ((p & ~mask) << 1) | (p & mask);
            const int i1 = i0 | h;
            const float u = s_x[i0];
            const float v = s_x[i1];
            if (is_last) {
                s_x[i0] = (u + v) * inv_sqrt;
                s_x[i1] = (u - v) * inv_sqrt;
            } else {
                s_x[i0] = u + v;
                s_x[i1] = u - v;
            }
        }
        __syncthreads();
    }
}

/* Kernel 0a: Single-pass stateless in-place involution block-FWHT in LDS (grid=(n_chunk), block=(256)).
 * Uses 0 bytes of metadata VRAM, 1*K*4 dynamic LDS (<= 32 KiB for K <= 8192), warp-shuffle early stages,
 * exact involution P(b,i) = ((i - b) mod n_blks, i), and exact power-of-2 ldexpf(1.0f, +/-80) overflow guard.
 */
__global__ __launch_bounds__(256, 2) void k_popsieve_fwht_stateless(
    const float * __restrict__ in_x,
    float       * __restrict__ out_x,
    int32_t                    K,
    int32_t                    h_block,
    int32_t                    two_round,
    uint64_t                   seed) {
    constexpr int kWavesPerBlk = 256 / POPSIEVE_DEV_WARP_SIZE;
    extern __shared__ float s_x[];
    __shared__ float s_red[kWavesPerBlk];
    __shared__ int   s_bad[kWavesPerBlk];

    const int c    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (POPSIEVE_DEV_WARP_SIZE - 1);
    const int wave = tid / POPSIEVE_DEV_WARP_SIZE;
    const float * src_row = in_x  + (size_t)c * (size_t)K;
    float       * dst_row = out_x + (size_t)c * (size_t)K;

    float ma  = 0.0f;
    int   bad = 0;
    for (int j = tid; j < K; j += 256) {
        const float v = src_row[j];
        if (!isfinite(v)) {
            bad = 1;
        } else {
            ma = fmaxf(ma, fabsf(v));
        }
    }
    #pragma unroll
    for (int off = POPSIEVE_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
        ma   = fmaxf(ma, ps_shfl_xor(ma, off));
        bad |= ps_shfl_xor(bad, off);
    }
    if (lane == 0) {
        s_red[wave] = ma;
        s_bad[wave] = bad;
    }
    __syncthreads();
    float max_abs = 0.0f;
    int   any_bad = 0;
    #pragma unroll
    for (int w = 0; w < kWavesPerBlk; ++w) {
        max_abs  = fmaxf(max_abs, s_red[w]);
        any_bad |= s_bad[w];
    }
    if (any_bad) {
        for (int j = tid; j < K; j += 256) dst_row[j] = NAN;
        return;
    }
    if (!(max_abs > 0.0f)) {
        for (int j = tid; j < K; j += 256) dst_row[j] = 0.0f;
        return;
    }
    const float scale_dn = (max_abs > 1e16f) ? ldexpf(1.0f, -80) : ((max_abs < 1e-16f) ? ldexpf(1.0f,  80) : 1.0f);
    const float scale_up = (max_abs > 1e16f) ? ldexpf(1.0f,  80) : ((max_abs < 1e-16f) ? ldexpf(1.0f, -80) : 1.0f);

    for (int j = tid; j < K; j += 256) {
        s_x[j] = (src_row[j] * scale_dn) * hip_hadamard_sign(seed, 0, j);
    }
    __syncthreads();

    hip_fwht_blocks_lds(s_x, K, h_block, tid);
    if (two_round) {
        const int h_shift = __ffs(h_block) - 1;
        const int n_blks  = K >> h_shift;
        const int mask_i  = h_block - 1;
        for (int j = tid; j < K; j += 256) {
            const int b = j >> h_shift;
            const int i = j & mask_i;
            int b2 = (i - b) % n_blks;
            if (b2 < 0) b2 += n_blks;
            if (b < b2) {
                const int j2 = (b2 << h_shift) + i;
                const float v0 = s_x[j];
                const float v1 = s_x[j2];
                s_x[j]  = v1 * hip_hadamard_sign(seed, 1, j);
                s_x[j2] = v0 * hip_hadamard_sign(seed, 1, j2);
            } else if (b == b2) {
                s_x[j] *= hip_hadamard_sign(seed, 1, j);
            }
        }
        __syncthreads();
        hip_fwht_blocks_lds(s_x, K, h_block, tid);
    }

    for (int j = tid; j < K; j += 256) {
        dst_row[j] = s_x[j] * scale_up;
    }
}

/* Kernel 0b: General fallback block-FWHT in LDS for caller-supplied custom d1/perm/d2 or K > 8192.
 * grid=(n_chunk, K/block), block=(256), dynamic LDS = block * sizeof(float).
 * Supports exact ldexpf(1.0f, +/-80) overflow/underflow scaling and non-finite row propagation.
 *   mode == 0: 1-round (compute scale_dn & scale_up from in_x, apply both)
 *   mode == 1: 2-round pass 1 (compute scale_dn & scale_up from in_x, apply scale_dn, save scale_up to row_scales[c])
 *   mode == 2: 2-round pass 2 (read scale_up from row_scales[c], apply scale_up on output)
 */
__global__ void k_popsieve_fwht_pass(
    const float   * __restrict__ in_x,
    float         * __restrict__ out_x,
    const float   * __restrict__ d_signs,
    const int32_t * __restrict__ perm,
    int32_t                      K,
    int32_t                      block_sz,
    int32_t                      scale_mode,
    float         * __restrict__ row_scales) {
    constexpr int kWavesPerBlk = 256 / POPSIEVE_DEV_WARP_SIZE;
    extern __shared__ float s_x[];
    __shared__ float s_red[kWavesPerBlk];
    __shared__ int   s_bad[kWavesPerBlk];
    const int c    = (int)blockIdx.x;
    const int blk  = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (POPSIEVE_DEV_WARP_SIZE - 1);
    const int wave = tid / POPSIEVE_DEV_WARP_SIZE;
    const int base = blk * block_sz;
    const float * src_row = in_x  + (size_t)c * (size_t)K;
    float       * dst_row = out_x + (size_t)c * (size_t)K;

    float scale_dn = 1.0f;
    float scale_up = 1.0f;
    if (scale_mode == 0 || scale_mode == 1) {
        float ma  = 0.0f;
        int   bad = 0;
        for (int j = tid; j < K; j += 256) {
            const float v = src_row[j];
            if (!isfinite(v)) bad = 1;
            else ma = fmaxf(ma, fabsf(v));
        }
        #pragma unroll
        for (int off = POPSIEVE_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
            ma   = fmaxf(ma, ps_shfl_xor(ma, off));
            bad |= ps_shfl_xor(bad, off);
        }
        if (lane == 0) { s_red[wave] = ma; s_bad[wave] = bad; }
        __syncthreads();
        float max_abs = 0.0f;
        int   any_bad = 0;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlk; ++w) {
            max_abs  = fmaxf(max_abs, s_red[w]);
            any_bad |= s_bad[w];
        }
        if (any_bad) {
            if (scale_mode == 1 && blk == 0 && tid == 0) row_scales[c] = NAN;
            for (int i = tid; i < block_sz; i += 256) dst_row[base + i] = NAN;
            return;
        }
        if (!(max_abs > 0.0f)) {
            if (scale_mode == 1 && blk == 0 && tid == 0) row_scales[c] = 0.0f;
            for (int i = tid; i < block_sz; i += 256) dst_row[base + i] = 0.0f;
            return;
        }
        scale_dn = (max_abs > 1e16f) ? ldexpf(1.0f, -80) : ((max_abs < 1e-16f) ? ldexpf(1.0f,  80) : 1.0f);
        scale_up = (max_abs > 1e16f) ? ldexpf(1.0f,  80) : ((max_abs < 1e-16f) ? ldexpf(1.0f, -80) : 1.0f);
        if (scale_mode == 1) {
            if (blk == 0 && tid == 0) row_scales[c] = scale_up;
            scale_up = 1.0f; /* deferred to pass 2 */
        }
    } else {
        scale_up = row_scales[c];
        if (!isfinite(scale_up)) {
            for (int i = tid; i < block_sz; i += 256) dst_row[base + i] = NAN;
            return;
        }
        if (scale_up == 0.0f) {
            for (int i = tid; i < block_sz; i += 256) dst_row[base + i] = 0.0f;
            return;
        }
    }

    for (int i = tid; i < block_sz; i += 256) {
        int g = base + i;
        int src_idx = perm ? perm[g] : g;
        s_x[i] = (src_row[src_idx] * scale_dn) * d_signs[g];
    }
    __syncthreads();

    const int n_pairs = block_sz >> 1;
    const int h_last  = block_sz >> 1;
    const float inv_sqrt = 1.0f / sqrtf((float)block_sz);
    for (int h = 1; h < block_sz; h <<= 1) {
        const int mask = h - 1;
        const bool is_last = (h == h_last);
        for (int p = tid; p < n_pairs; p += 256) {
            const int i0 = ((p & ~mask) << 1) | (p & mask);
            const int i1 = i0 | h;
            const float u = s_x[i0];
            const float v = s_x[i1];
            if (is_last) {
                s_x[i0] = (u + v) * inv_sqrt;
                s_x[i1] = (u - v) * inv_sqrt;
            } else {
                s_x[i0] = u + v;
                s_x[i1] = u - v;
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < block_sz; i += 256) {
        dst_row[base + i] = s_x[i] * scale_up;
    }
}

/* Kernel 1a: Parallel per-query bit-slicing & word energy computation (grid=(n_chunk), block=(256)).
 * Uses overflow-safe double-precision RMS matching C99 popsieve_quantize_act_row across NaN/Inf/zero/1e30/non-mul32 K.
 */
__global__ __launch_bounds__(256, 2) void k_popsieve_prep_rows(
    const float   * __restrict__ X,
    int32_t                      K,
    int32_t                      n_words,
    int32_t                      act_bits,
    float                        clip_sigma,
    int32_t                      need_word_e,
    uint32_t      * __restrict__ out_x_inv,  /* [n_chunk, act_bits, n_words] */
    float         * __restrict__ out_deltas, /* [n_chunk] */
    float         * __restrict__ out_word_e) /* [n_chunk, n_words] (optional) */ {
    __shared__ double s_red[256];

    const int c   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float * x = X + (size_t)c * (size_t)K;
    const uint32_t levels = 1u << (uint32_t)act_bits;

    /* 1. Max-abs & non-finite check */
    double loc_max = 0.0;
    int    loc_bad = 0;
    for (int j = tid; j < K; j += 256) {
        float v = x[j];
        if (!isfinite(v)) {
            loc_bad = 1;
        } else {
            double a = fabs((double)v);
            if (a > loc_max) loc_max = a;
        }
    }
    s_red[tid] = loc_bad ? -1.0 : loc_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            double a = s_red[tid], b = s_red[tid + s];
            s_red[tid] = (a < 0.0 || b < 0.0) ? -1.0 : (a > b ? a : b);
        }
        __syncthreads();
    }
    double max_abs = s_red[0];

    if (!(max_abs > 0.0)) {
        if (tid == 0) out_deltas[c] = 0.0f;
        for (int i = tid; i < act_bits * n_words; i += 256) {
            out_x_inv[(size_t)c * (size_t)act_bits * (size_t)n_words + (size_t)i] = 0xFFFFFFFFu;
        }
        if (need_word_e) {
            for (int w = tid; w < n_words; w += 256) {
                out_word_e[(size_t)c * (size_t)n_words + (size_t)w] = 0.0f;
            }
        }
        return;
    }

    /* 2. Scaled sum-of-squares (overflow-safe) */
    double inv_max = 1.0 / max_abs;
    double loc_sq  = 0.0;
    for (int j = tid; j < K; j += 256) {
        double v = (double)x[j] * inv_max;
        loc_sq += v * v;
    }
    s_red[tid] = loc_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    double sum_sq  = s_red[0];
    double inv_tot = (sum_sq > 0.0) ? (1.0 / sum_sq) : 0.0;
    double rms_d   = max_abs * sqrt(sum_sq / (double)K);
    double c_d     = (double)clip_sigma * rms_d;
    bool   c_ok    = (c_d > 0.0) && isfinite(c_d);
    double delta_d = c_ok ? (c_d / (double)levels) : 0.0;

    if (tid == 0) {
        out_deltas[c] = c_ok
                        ? (isfinite((float)delta_d) ? (float)delta_d : FLT_MAX)
                        : 0.0f;
    }

    /* 3. Per-word bitpacking + optional normalized word energy */
    for (int w = tid; w < n_words; w += 256) {
        int j0 = w * 32;
        int j1 = (j0 + 32 < K) ? (j0 + 32) : K;
        double we = 0.0;
        uint32_t planes[4] = {0u, 0u, 0u, 0u};
        for (int j = j0; j < j1; ++j) {
            double vd = (double)x[j];
            if (need_word_e) {
                double vs = vd * inv_max;
                we += vs * vs;
            }
            if (c_ok) {
                if (vd >  c_d) vd =  c_d;
                if (vd < -c_d) vd = -c_d;
                int32_t u = (int32_t)floor(((vd / c_d) + 1.0) * 0.5 * (double)levels);
                if (u < 0) u = 0;
                if (u >= (int32_t)levels) u = (int32_t)levels - 1;
                uint32_t bit = 1u << (uint32_t)(j - j0);
                for (int p = 0; p < act_bits; ++p) {
                    if ((u >> p) & 1) planes[p] |= bit;
                }
            }
        }
        if (need_word_e) {
            out_word_e[(size_t)c * (size_t)n_words + (size_t)w] = (float)(we * inv_tot);
        }
        for (int p = 0; p < act_bits; ++p) {
            out_x_inv[(size_t)c * (size_t)act_bits * (size_t)n_words + (size_t)p * (size_t)n_words + (size_t)w] =
                c_ok ? ~planes[p] : 0xFFFFFFFFu;
        }
    }
}

/* Kernel 1b: Active word selection (launched only when energy_mode != FULL && n_active < n_words). */
__global__ void k_popsieve_select_words(
    int32_t                      n_chunk,
    int32_t                      n_words,
    int32_t                      energy_mode,
    int32_t                      n_active,
    const float   * __restrict__ row_word_e,
    const float   * __restrict__ word_w_energy,
    const int32_t * __restrict__ static_word_order,
    int32_t       * __restrict__ out_active_words) {
    __shared__ float   s_we_sum[POPSIEVE_HIP_MAX_WORDS];
    __shared__ int32_t s_mark[POPSIEVE_HIP_MAX_WORDS];

    const int tid = (int)threadIdx.x;
    if (energy_mode == POPSIEVE_ENERGY_STATIC_W) {
        for (int w = tid; w < n_words; w += 256) s_mark[w] = 0;
        __syncthreads();
        for (int i = tid; i < n_active; i += 256) s_mark[static_word_order[i]] = 1;
        __syncthreads();
        if (tid == 0) {
            int out_i = 0;
            for (int w = 0; w < n_words; ++w) {
                if (s_mark[w]) out_active_words[out_i++] = w;
            }
        }
        return;
    }

    for (int w = tid; w < n_words; w += 256) {
        float sum = 0.0f;
        for (int c = 0; c < n_chunk; ++c) {
            sum += row_word_e[(size_t)c * (size_t)n_words + (size_t)w];
        }
        if (energy_mode == POPSIEVE_ENERGY_HYBRID) {
            sum *= word_w_energy[w];
        }
        s_we_sum[w] = sum;
    }
    __syncthreads();

    for (int w = tid; w < n_words; w += 256) {
        float ew = s_we_sum[w];
        int rank = 0;
        for (int j = 0; j < n_words; ++j) {
            float ej = s_we_sum[j];
            if (ej > ew || (ej == ew && j < w)) rank++;
        }
        s_mark[w] = (rank < n_active) ? 1 : 0;
    }
    __syncthreads();

    if (tid == 0) {
        int out_i = 0;
        for (int w = 0; w < n_words; ++w) {
            if (s_mark[w]) out_active_words[out_i++] = w;
        }
    }
}

/* Kernel 2: Wave-native Stage-1 XOR+POPCNT shortlist with uint4 loads, kR specialization,
 * per-bitplane accumulator fused v_bcnt_u32_b32 (1b x 1/2/3b), and barrier-free register __shfl_xor wave-top-r.
 * Bit-exact with C99 popsieve_shortlist across all 1b/2b, 1..4b acts, r=1..2, full/dyn/static/hybrid.
 */
template <int WEIGHT_BITS, int ACT_BITS, int kR, int kPerWave, bool kFullWords>
__global__ __launch_bounds__(256, 2) void k_popsieve_shortlist_wave(
    const uint32_t * __restrict__ sign_table,
    const uint32_t * __restrict__ mag_table,
    const uint32_t * __restrict__ x_inv_all,    /* [n_chunk, ACT_BITS, n_words] */
    const float    * __restrict__ deltas,       /* [n_chunk] */
    const int32_t  * __restrict__ active_words, /* [n_active] (unused when kFullWords) */
    int32_t                       n_chunk,
    int32_t                       V_limit,
    int32_t                       V_pad,
    int32_t                       K,
    int32_t                       n_words,
    int32_t                       n_waves,
    int32_t                       n_active,
    int32_t                       M,
    int32_t        * __restrict__ out_ids) {    /* [n_chunk, M] */
    constexpr int  kWavesPerBlk = 256 / POPSIEVE_DEV_WARP_SIZE;                      /* 4 on Wave64, 8 on Wave32 */
    constexpr int  kRowsPerThr  = POPSIEVE_HIP_TILE_ROWS / POPSIEVE_DEV_WARP_SIZE;   /* 4 on Wave64, 8 on Wave32 */
    constexpr bool kUseSepAcc   = (WEIGHT_BITS == 1) && (
                                      (ACT_BITS == 1) ||
                                      (ACT_BITS == 2 && ((POPSIEVE_DEV_WARP_SIZE == 64) ? (kR <= 8) : (kR <= 4))) ||
                                      (ACT_BITS == 3 && ((POPSIEVE_DEV_WARP_SIZE == 64) ? (kR <= 6) : (kR <= 2))));

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (POPSIEVE_DEV_WARP_SIZE - 1);
    const int lw   = tid / POPSIEVE_DEV_WARP_SIZE;
    const int wave = (int)blockIdx.x * kWavesPerBlk + lw;

    __shared__ int32_t s_aw[kFullWords ? 1 : POPSIEVE_HIP_MAX_WORDS];
    __shared__ float   s_deltas[kR];
    /* Pre-inverted bitplanes in (ai, c, p) layout for uniform broadcast across all lanes */
    extern __shared__ uint32_t s_xinv[];

    if constexpr (!kFullWords) {
        for (int i = tid; i < n_active; i += 256) {
            s_aw[i] = active_words[i];
        }
    }
    if (tid < kR) {
        s_deltas[tid] = (tid < n_chunk) ? deltas[tid] : 0.0f;
    }
    __syncthreads();

    const int total_x = n_active * kR * ACT_BITS;
    for (int idx = tid; idx < total_x; idx += 256) {
        const int p  = idx % ACT_BITS;
        const int t  = idx / ACT_BITS;
        const int c  = t % kR;
        const int ai = t / kR;
        const int cr = (c < n_chunk) ? c : 0;
        const int w  = kFullWords ? ai : s_aw[ai];
        s_xinv[idx] = x_inv_all[(size_t)cr * (size_t)ACT_BITS * (size_t)n_words +
                                (size_t)p  * (size_t)n_words + (size_t)w];
    }
    __syncthreads();

    if (wave >= n_waves) return;

    const int32_t  tail_bits      = K % 32;
    const uint32_t last_word_mask = (tail_bits == 0) ? 0xFFFFFFFFu : ((1u << (uint32_t)tail_bits) - 1u);
    const int32_t  last_w         = n_words - 1;
    const int32_t  center_mul     = (1 << ACT_BITS) - 1;

    int32_t k_eff = n_active * 32;
    if (tail_bits != 0 && n_active > 0) {
        const int32_t last_active = kFullWords ? (n_active - 1) : s_aw[n_active - 1];
        if (last_active == last_w) k_eff -= (32 - tail_bits);
    }

    const size_t sbase = (size_t)wave * POPSIEVE_HIP_TILE_ROWS + (size_t)lane * kRowsPerThr;
    int32_t acc_weighted[kRowsPerThr][kR];
    int32_t active_hi[kRowsPerThr];
    #pragma unroll
    for (int u = 0; u < kRowsPerThr; ++u) active_hi[u] = 0;

    if constexpr (kUseSepAcc) {
        /* Separate per-bitplane accumulators compile directly to fused v_bcnt_u32_b32 on CDNA/RDNA */
        uint32_t accp[kRowsPerThr][kR][ACT_BITS];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            #pragma unroll
            for (int c = 0; c < kR; ++c) {
                #pragma unroll
                for (int p = 0; p < ACT_BITS; ++p) {
                    accp[u][c][p] = 0u;
                }
            }
        }
        for (int ai = 0; ai < n_active; ++ai) {
            const int32_t  w    = kFullWords ? ai : s_aw[ai];
            const uint32_t mask = (w == last_w) ? last_word_mask : 0xFFFFFFFFu;
            const size_t   woff = (size_t)w * (size_t)V_pad + sbase;
            uint32_t wreg[kRowsPerThr];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; u += 4) {
                const uint4 p4 = *reinterpret_cast<const uint4 *>(sign_table + woff + u);
                wreg[u + 0] = p4.x;
                wreg[u + 1] = p4.y;
                wreg[u + 2] = p4.z;
                wreg[u + 3] = p4.w;
            }
            #pragma unroll
            for (int c = 0; c < kR; ++c) {
                const int base = (ai * kR + c) * ACT_BITS;
                uint32_t xw[ACT_BITS];
                #pragma unroll
                for (int p = 0; p < ACT_BITS; ++p) xw[p] = s_xinv[base + p];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; ++u) {
                    const uint32_t sw = wreg[u];
                    #pragma unroll
                    for (int p = 0; p < ACT_BITS; ++p) {
                        accp[u][c][p] += __popc((sw ^ xw[p]) & mask);
                    }
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            #pragma unroll
            for (int c = 0; c < kR; ++c) {
                uint32_t tot = 0u;
                #pragma unroll
                for (int p = 0; p < ACT_BITS; ++p) {
                    tot += (accp[u][c][p] << p);
                }
                acc_weighted[u][c] = (int32_t)tot;
            }
        }
    } else {
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            #pragma unroll
            for (int c = 0; c < kR; ++c) acc_weighted[u][c] = 0;
        }
        for (int ai = 0; ai < n_active; ++ai) {
            const int32_t  w    = kFullWords ? ai : s_aw[ai];
            const uint32_t mask = (w == last_w) ? last_word_mask : 0xFFFFFFFFu;
            const size_t   woff = (size_t)w * (size_t)V_pad + sbase;
            uint32_t wreg[kRowsPerThr];
            uint32_t hreg[kRowsPerThr];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; u += 4) {
                const uint4 p4 = *reinterpret_cast<const uint4 *>(sign_table + woff + u);
                wreg[u + 0] = p4.x; wreg[u + 1] = p4.y; wreg[u + 2] = p4.z; wreg[u + 3] = p4.w;
                if constexpr (WEIGHT_BITS == 2) {
                    const uint4 h4 = *reinterpret_cast<const uint4 *>(mag_table + woff + u);
                    hreg[u + 0] = h4.x & mask; hreg[u + 1] = h4.y & mask;
                    hreg[u + 2] = h4.z & mask; hreg[u + 3] = h4.w & mask;
                    active_hi[u + 0] += (int32_t)__popc(hreg[u + 0]);
                    active_hi[u + 1] += (int32_t)__popc(hreg[u + 1]);
                    active_hi[u + 2] += (int32_t)__popc(hreg[u + 2]);
                    active_hi[u + 3] += (int32_t)__popc(hreg[u + 3]);
                }
            }
            #pragma unroll
            for (int c = 0; c < kR; ++c) {
                const int base = (ai * kR + c) * ACT_BITS;
                uint32_t xw[ACT_BITS];
                #pragma unroll
                for (int p = 0; p < ACT_BITS; ++p) xw[p] = s_xinv[base + p];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; ++u) {
                    const uint32_t sw = wreg[u];
                    int32_t wsum = 0;
                    #pragma unroll
                    for (int p = 0; p < ACT_BITS; ++p) {
                        const uint32_t a = (sw ^ xw[p]) & mask;
                        int32_t cnt = (int32_t)__popc(a);
                        if constexpr (WEIGHT_BITS == 2) {
                            cnt += 2 * (int32_t)__popc(a & hreg[u]);
                        }
                        wsum += cnt << p;
                    }
                    acc_weighted[u][c] += wsum;
                }
            }
        }
    }

    float scale[kRowsPerThr];
    int32_t orig[kRowsPerThr];
    const size_t sc_off = (size_t)n_words * (size_t)V_pad + sbase;
    #pragma unroll
    for (int u = 0; u < kRowsPerThr; u += 4) {
        const uint4 s4 = *reinterpret_cast<const uint4 *>(sign_table + sc_off + u);
        scale[u + 0] = __uint_as_float(s4.x);
        scale[u + 1] = __uint_as_float(s4.y);
        scale[u + 2] = __uint_as_float(s4.z);
        scale[u + 3] = __uint_as_float(s4.w);
    }
    #pragma unroll
    for (int u = 0; u < kRowsPerThr; ++u) {
        const int local = lane * kRowsPerThr + u;
        orig[u] = local * n_waves + wave;
    }

    /* Barrier-free register wave-local top-r selection (exact tie-break: higher score, then lower id) */
    #pragma unroll
    for (int c = 0; c < kR; ++c) {
        if (c >= n_chunk) break;
        const float dx = s_deltas[c];
        float   vals[kRowsPerThr];
        int32_t ids[kRowsPerThr];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            if (orig[u] < V_limit) {
                float sc = 0.0f;
                if (dx != 0.0f && scale[u] != 0.0f) {
                    const int32_t eff_k = (WEIGHT_BITS == 2) ? (k_eff + 2 * active_hi[u]) : k_eff;
                    const int32_t acc   = 2 * acc_weighted[u][c] - center_mul * eff_k;
                    sc = scale[u] * dx * (float)acc;
                }
                if (isnan(sc)) {
                    vals[u] = -INFINITY;
                    ids[u]  = -1;
                } else {
                    vals[u] = sc;
                    ids[u]  = orig[u];
                }
            } else {
                vals[u] = -INFINITY;
                ids[u]  = -1;
            }
        }

        #pragma unroll
        for (int pass = 0; pass < kPerWave; ++pass) {
            float   bv = vals[0];
            int32_t bi = ids[0];
            #pragma unroll
            for (int u = 1; u < kRowsPerThr; ++u) {
                const bool take = (ids[u] >= 0) && (bi < 0 || vals[u] > bv || (vals[u] == bv && ids[u] < bi));
                if (take) { bv = vals[u]; bi = ids[u]; }
            }
            #pragma unroll
            for (int off = POPSIEVE_DEV_WARP_SIZE / 2; off > 0; off >>= 1) {
                const float   ov = ps_shfl_xor(bv, off);
                const int32_t oi = ps_shfl_xor(bi, off);
                const bool take = (oi >= 0) && (bi < 0 || ov > bv || (ov == bv && oi < bi));
                if (take) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                out_ids[(size_t)c * (size_t)M + (size_t)wave * (size_t)kPerWave + (size_t)pass] = bi;
            }
            if constexpr (kPerWave > 1) {
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; ++u) {
                    if (ids[u] == bi) { vals[u] = -INFINITY; ids[u] = -1; }
                }
            }
        }
    }
}

/* Kernel 3a: Exact Stage-2 Gather-GEMV for Q8_0 weights (8 candidates per 256-thread block,
 * 32 threads/cand). Uses barrier-free 32-lane warp shuffles (portable Wave32 & Wave64).
 */
__global__ void k_popsieve_gather_q8_0(
    const uint8_t * __restrict__ W_q8,
    const float   * __restrict__ X,
    const int32_t * __restrict__ cand_ids,
    int32_t                      V,
    int32_t                      K,
    int32_t                      M,
    float         * __restrict__ out_scores) {
    const int n    = (int)blockIdx.y;
    const int sub  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 8 + sub;

    const bool    in_range = (m < M);
    const int32_t tok_id   = in_range ? cand_ids[(size_t)n * (size_t)M + (size_t)m] : -1;
    const bool    row_ok   = in_range && (tok_id >= 0) && (tok_id < V);

    float sum = 0.0f;
    if (row_ok) {
        const int32_t   nb        = K / 32;
        const size_t    row_bytes = (size_t)nb * 34;
        const uint8_t * row_p     = W_q8 + (size_t)tok_id * row_bytes;
        const float   * x_p       = X    + (size_t)n * (size_t)K;

        for (int b = lane; b < nb; b += 32) {
            const uint8_t * blk = row_p + (size_t)b * 34;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = hip_fp16_bits_to_f32(dh);
            const int8_t * qs = (const int8_t *)(blk + 2);
            const float  * xb = x_p + (size_t)b * 32;
            float bsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                bsum += (float)qs[j] * xb[j];
            }
            sum += d * bsum;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down(sum, off, 32);
    }
    if (in_range && lane == 0) {
        out_scores[(size_t)n * (size_t)M + (size_t)m] = row_ok ? sum : -INFINITY;
    }
}

/* Kernel 3b: Exact Stage-2 Gather-GEMV for F32 weights (barrier-free 32-lane warp shuffles) */
__global__ void k_popsieve_gather_f32(
    const float   * __restrict__ W_f32,
    const float   * __restrict__ X,
    const int32_t * __restrict__ cand_ids,
    int32_t                      V,
    int32_t                      K,
    int32_t                      M,
    float         * __restrict__ out_scores) {
    const int n    = (int)blockIdx.y;
    const int sub  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 8 + sub;

    const bool    in_range = (m < M);
    const int32_t tok_id   = in_range ? cand_ids[(size_t)n * (size_t)M + (size_t)m] : -1;
    const bool    row_ok   = in_range && (tok_id >= 0) && (tok_id < V);

    float sum = 0.0f;
    if (row_ok) {
        const float * w_p = W_f32 + (size_t)tok_id * (size_t)K;
        const float * x_p = X     + (size_t)n * (size_t)K;
        for (int j = lane; j < K; j += 32) {
            sum += w_p[j] * x_p[j];
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down(sum, off, 32);
    }
    if (in_range && lane == 0) {
        out_scores[(size_t)n * (size_t)M + (size_t)m] = row_ok ? sum : -INFINITY;
    }
}

/* Kernel 4: Deterministic Stage-2 top-k over M shortlisted candidates per row (grid=(N), block=(256)) */
__global__ void k_popsieve_stage2_topk(
    const float   * __restrict__ cand_scores,
    const int32_t * __restrict__ cand_ids,
    int32_t                      V,
    int32_t                      M,
    int32_t                      k_max,
    float         * __restrict__ out_logits,
    int32_t       * __restrict__ out_ids) {
    const int n   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float   * sc = cand_scores + (size_t)n * (size_t)M;
    const int32_t * id = cand_ids    + (size_t)n * (size_t)M;

    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ int32_t s_picked[64];

    for (int k = 0; k < k_max; ++k) {
        float   best_v = -INFINITY;
        int32_t best_m = -1;
        int32_t best_t = -1;
        for (int m = tid; m < M; m += 256) {
            int32_t tok = id[m];
            if (tok < 0 || tok >= V) continue;
            bool used = false;
            for (int p = 0; p < k; ++p) {
                if (s_picked[p] == m) { used = true; break; }
            }
            if (used) continue;
            float v = sc[m];
            if (isnan(v)) continue;
            if (best_t < 0 || v > best_v || (v == best_v && tok < best_t)) {
                best_v = v;
                best_m = m;
                best_t = tok;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_m;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                int32_t ma = s_idx[tid], mb = s_idx[tid + stride];
                float   va = s_val[tid], vb = s_val[tid + stride];
                int32_t ta = (ma >= 0) ? id[ma] : -1;
                int32_t tb = (mb >= 0) ? id[mb] : -1;
                bool take_b = (tb >= 0) && (ta < 0 || vb > va || (vb == va && tb < ta));
                if (take_b) {
                    s_val[tid] = vb;
                    s_idx[tid] = mb;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int32_t win_m = s_idx[0];
            s_picked[k] = win_m;
            out_logits[(size_t)n * (size_t)k_max + (size_t)k] = (win_m >= 0) ? s_val[0] : -INFINITY;
            out_ids   [(size_t)n * (size_t)k_max + (size_t)k] = (win_m >= 0) ? id[win_m] : -1;
        }
        __syncthreads();
    }
}

/* Host dispatch helper for k_popsieve_shortlist_wave */
template <int WB, int AB, int kPerWave, bool kFull>
static void dispatch_shortlist_kR(
    int32_t kR_rows, dim3 grid, size_t lds_bytes, hipStream_t stream,
    const popsieve_hip_index * idx, int32_t n_chunk, int32_t n_active, int32_t M, int32_t * dst_ids) {
    const int32_t * aw = kFull ? nullptr : idx->d_active_words;
    if (kR_rows == 1) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_popsieve_shortlist_wave<WB, AB, 1, kPerWave, kFull>),
            grid, dim3(256), lds_bytes, stream,
            idx->d_sign_table, idx->d_mag_table, idx->d_x_inv, idx->d_deltas, aw,
            n_chunk, idx->V_limit, idx->V_pad, idx->K, idx->n_words, idx->n_waves, n_active, M, dst_ids);
    } else if (kR_rows == 2) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_popsieve_shortlist_wave<WB, AB, 2, kPerWave, kFull>),
            grid, dim3(256), lds_bytes, stream,
            idx->d_sign_table, idx->d_mag_table, idx->d_x_inv, idx->d_deltas, aw,
            n_chunk, idx->V_limit, idx->V_pad, idx->K, idx->n_words, idx->n_waves, n_active, M, dst_ids);
    } else if (kR_rows <= 4) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_popsieve_shortlist_wave<WB, AB, 4, kPerWave, kFull>),
            grid, dim3(256), lds_bytes, stream,
            idx->d_sign_table, idx->d_mag_table, idx->d_x_inv, idx->d_deltas, aw,
            n_chunk, idx->V_limit, idx->V_pad, idx->K, idx->n_words, idx->n_waves, n_active, M, dst_ids);
    } else if (kR_rows <= 6) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_popsieve_shortlist_wave<WB, AB, 6, kPerWave, kFull>),
            grid, dim3(256), lds_bytes, stream,
            idx->d_sign_table, idx->d_mag_table, idx->d_x_inv, idx->d_deltas, aw,
            n_chunk, idx->V_limit, idx->V_pad, idx->K, idx->n_words, idx->n_waves, n_active, M, dst_ids);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(k_popsieve_shortlist_wave<WB, AB, 8, kPerWave, kFull>),
            grid, dim3(256), lds_bytes, stream,
            idx->d_sign_table, idx->d_mag_table, idx->d_x_inv, idx->d_deltas, aw,
            n_chunk, idx->V_limit, idx->V_pad, idx->K, idx->n_words, idx->n_waves, n_active, M, dst_ids);
    }
}

static bool host_matches_stateless_hadamard(const popsieve_index * host_idx) {
    if (!host_idx->use_hadamard || host_idx->K > 8192 || host_idx->hadamard_seed == 0) {
        return false;
    }
    const int32_t K = host_idx->K;
    const int32_t h_block = host_idx->hadamard_block;
    const uint64_t seed = host_idx->hadamard_seed;
    for (int32_t j = 0; j < K; ++j) {
        if (host_idx->hadamard_d1[j] != hip_hadamard_sign(seed, 0, j)) return false;
    }
    if (host_idx->hadamard_two_round) {
        const int32_t n_blks = K / h_block;
        for (int32_t b = 0; b < n_blks; ++b) {
            for (int32_t i = 0; i < h_block; ++i) {
                int32_t b2 = (i - b) % n_blks;
                if (b2 < 0) b2 += n_blks;
                const int32_t j = b * h_block + i;
                if (host_idx->hadamard_perm[j] != b2 * h_block + i) return false;
                if (host_idx->hadamard_d2[j] != hip_hadamard_sign(seed, 1, j)) return false;
            }
        }
    }
    return true;
}

/* Host API */

extern "C" popsieve_status popsieve_hip_upload_index(
    const popsieve_index * host_idx,
    popsieve_hip_index   * out_dev) {
    if (!host_idx || !host_idx->sign_table || !host_idx->word_w_energy ||
        !host_idx->static_word_order || !out_dev) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (host_idx->weight_bits != 1 && host_idx->weight_bits != 2) return POPSIEVE_ERR_INVALID_ARG;
    if (host_idx->weight_bits == 2 && !host_idx->mag_table) return POPSIEVE_ERR_INVALID_ARG;
    if (host_idx->V <= 0 || host_idx->K <= 0 || host_idx->K > INT32_MAX - 31 ||
        host_idx->n_words <= 0 || host_idx->n_waves <= 0) {
        return POPSIEVE_ERR_SHAPE;
    }
    if (host_idx->n_words != (host_idx->K + 31) / 32) return POPSIEVE_ERR_SHAPE;
    if (host_idx->V_limit <= 0 || host_idx->V_limit > host_idx->V) return POPSIEVE_ERR_INVALID_ARG;
    if (host_idx->tile_rows != POPSIEVE_HIP_TILE_ROWS) return POPSIEVE_ERR_UNSUPPORTED;
    if (host_idx->n_words > POPSIEVE_HIP_MAX_WORDS) return POPSIEVE_ERR_UNSUPPORTED;
    if ((int64_t)host_idx->n_waves * (int64_t)host_idx->tile_rows > (int64_t)host_idx->V_pad ||
        (host_idx->V_pad & 3) != 0) {
        return POPSIEVE_ERR_SHAPE;
    }
    if (host_idx->use_hadamard != 0 && host_idx->use_hadamard != 1) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (host_idx->use_hadamard) {
        if (!host_idx->hadamard_d1 || host_idx->hadamard_block < 2 ||
            host_idx->hadamard_block > 8192 ||
            (host_idx->hadamard_block & (host_idx->hadamard_block - 1)) != 0 ||
            (host_idx->K % host_idx->hadamard_block) != 0) {
            return POPSIEVE_ERR_INVALID_ARG;
        }
        int32_t expected_two = (host_idx->hadamard_block < host_idx->K) ? 1 : 0;
        if (host_idx->hadamard_two_round != expected_two) {
            return POPSIEVE_ERR_INVALID_ARG;
        }
        for (int32_t j = 0; j < host_idx->K; ++j) {
            if (!std::isfinite(host_idx->hadamard_d1[j])) return POPSIEVE_ERR_INVALID_ARG;
        }
        if (host_idx->hadamard_two_round) {
            if (!host_idx->hadamard_perm || !host_idx->hadamard_d2) {
                return POPSIEVE_ERR_INVALID_ARG;
            }
            for (int32_t j = 0; j < host_idx->K; ++j) {
                int32_t pj = host_idx->hadamard_perm[j];
                if (pj < 0 || pj >= host_idx->K || !std::isfinite(host_idx->hadamard_d2[j])) {
                    return POPSIEVE_ERR_INVALID_ARG;
                }
            }
        }
    }

    const bool stateless_had = host_matches_stateless_hadamard(host_idx);

    int dev_id = 0, dev_warp = 64;
    if (hipGetDevice(&dev_id) == hipSuccess) {
        hipDeviceProp_t prop;
        if (hipGetDeviceProperties(&prop, dev_id) == hipSuccess && (prop.warpSize == 32 || prop.warpSize == 64)) {
            dev_warp = prop.warpSize;
        }
    }

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->V                  = host_idx->V;
    out_dev->V_limit            = host_idx->V_limit;
    out_dev->V_pad              = host_idx->V_pad;
    out_dev->K                  = host_idx->K;
    out_dev->n_words            = host_idx->n_words;
    out_dev->n_waves            = host_idx->n_waves;
    out_dev->tile_rows          = host_idx->tile_rows;
    out_dev->weight_bits        = host_idx->weight_bits;
    out_dev->waves_per_blk      = 256 / dev_warp;
    out_dev->index_bytes        = host_idx->index_bytes;
    out_dev->use_hadamard       = host_idx->use_hadamard;
    out_dev->hadamard_block     = host_idx->use_hadamard ? host_idx->hadamard_block     : 0;
    out_dev->hadamard_two_round = host_idx->use_hadamard ? host_idx->hadamard_two_round : 0;
    out_dev->hadamard_stateless = stateless_had ? 1 : 0;
    out_dev->hadamard_seed      = stateless_had ? host_idx->hadamard_seed : 0;

    size_t tbl_bytes = (size_t)(host_idx->n_words + 1) * (size_t)host_idx->V_pad * sizeof(uint32_t);
    popsieve_status err = POPSIEVE_ERR_OOM;

    if (hipMalloc(&out_dev->d_sign_table, tbl_bytes) != hipSuccess) goto fail;
    if (hipMemcpy(out_dev->d_sign_table, host_idx->sign_table, tbl_bytes, hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }

    if (host_idx->weight_bits == 2) {
        if (hipMalloc(&out_dev->d_mag_table, tbl_bytes) != hipSuccess) goto fail;
        if (hipMemcpy(out_dev->d_mag_table, host_idx->mag_table, tbl_bytes, hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }
    }

    if (hipMalloc(&out_dev->d_word_w_energy, (size_t)host_idx->n_words * sizeof(float)) != hipSuccess) goto fail;
    if (hipMemcpy(out_dev->d_word_w_energy, host_idx->word_w_energy, (size_t)host_idx->n_words * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }

    if (hipMalloc(&out_dev->d_static_word_order, (size_t)host_idx->n_words * sizeof(int32_t)) != hipSuccess) goto fail;
    if (hipMemcpy(out_dev->d_static_word_order, host_idx->static_word_order, (size_t)host_idx->n_words * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }

    if (host_idx->use_hadamard) {
        size_t k_f32 = (size_t)host_idx->K * sizeof(float);
        if (hipMalloc(&out_dev->d_x_rot, (size_t)POPSIEVE_HIP_MAX_CHUNK * k_f32) != hipSuccess) goto fail;
        if (!stateless_had) {
            if (hipMalloc(&out_dev->d_hadamard_d1, k_f32) != hipSuccess) goto fail;
            if (hipMemcpy(out_dev->d_hadamard_d1, host_idx->hadamard_d1, k_f32, hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }
            if (host_idx->hadamard_two_round) {
                size_t k_i32 = (size_t)host_idx->K * sizeof(int32_t);
                if (hipMalloc(&out_dev->d_hadamard_perm, k_i32) != hipSuccess) goto fail;
                if (hipMemcpy(out_dev->d_hadamard_perm, host_idx->hadamard_perm, k_i32, hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }
                if (hipMalloc(&out_dev->d_hadamard_d2, k_f32) != hipSuccess) goto fail;
                if (hipMemcpy(out_dev->d_hadamard_d2, host_idx->hadamard_d2, k_f32, hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }
                if (hipMalloc(&out_dev->d_x_rot_tmp, (size_t)POPSIEVE_HIP_MAX_CHUNK * k_f32) != hipSuccess) goto fail;
            }
        }
    }

    if (hipMalloc(&out_dev->d_x_inv, (size_t)POPSIEVE_HIP_MAX_CHUNK * 4 * (size_t)host_idx->n_words * sizeof(uint32_t)) != hipSuccess) goto fail;
    if (hipMalloc(&out_dev->d_deltas, (size_t)POPSIEVE_HIP_MAX_CHUNK * sizeof(float)) != hipSuccess) goto fail;
    if (hipMalloc(&out_dev->d_word_e, (size_t)POPSIEVE_HIP_MAX_CHUNK * (size_t)host_idx->n_words * sizeof(float)) != hipSuccess) goto fail;
    if (hipMalloc(&out_dev->d_active_words, (size_t)host_idx->n_words * sizeof(int32_t)) != hipSuccess) goto fail;

    return POPSIEVE_OK;
fail:
    popsieve_hip_free_index(out_dev);
    return err;
}

extern "C" void popsieve_hip_free_index(popsieve_hip_index * dev_idx) {
    if (!dev_idx) return;
    if (dev_idx->d_sign_table)        (void)hipFree(dev_idx->d_sign_table);
    if (dev_idx->d_mag_table)         (void)hipFree(dev_idx->d_mag_table);
    if (dev_idx->d_word_w_energy)     (void)hipFree(dev_idx->d_word_w_energy);
    if (dev_idx->d_static_word_order) (void)hipFree(dev_idx->d_static_word_order);
    if (dev_idx->d_hadamard_d1)       (void)hipFree(dev_idx->d_hadamard_d1);
    if (dev_idx->d_hadamard_perm)     (void)hipFree(dev_idx->d_hadamard_perm);
    if (dev_idx->d_hadamard_d2)       (void)hipFree(dev_idx->d_hadamard_d2);
    if (dev_idx->d_x_rot)             (void)hipFree(dev_idx->d_x_rot);
    if (dev_idx->d_x_rot_tmp)         (void)hipFree(dev_idx->d_x_rot_tmp);
    if (dev_idx->d_x_inv)             (void)hipFree(dev_idx->d_x_inv);
    if (dev_idx->d_deltas)            (void)hipFree(dev_idx->d_deltas);
    if (dev_idx->d_word_e)            (void)hipFree(dev_idx->d_word_e);
    if (dev_idx->d_active_words)      (void)hipFree(dev_idx->d_active_words);
    memset(dev_idx, 0, sizeof(*dev_idx));
}

extern "C" popsieve_status popsieve_hip_shortlist(
    const popsieve_hip_index        * idx,
    const float                   * d_X,
    int32_t                         N,
    const popsieve_shortlist_params * params_in,
    int32_t                       * d_out_ids,
    hipStream_t                     stream) {
    if (!idx || !idx->d_sign_table || !idx->d_x_inv || !idx->d_deltas || !idx->d_word_e || !idx->d_active_words ||
        !d_X || !d_out_ids || N <= 0) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (idx->weight_bits != 1 && idx->weight_bits != 2) return POPSIEVE_ERR_INVALID_ARG;
    if (idx->weight_bits == 2 && !idx->d_mag_table) return POPSIEVE_ERR_INVALID_ARG;
    if (idx->tile_rows != POPSIEVE_HIP_TILE_ROWS) return POPSIEVE_ERR_UNSUPPORTED;
    if (idx->K <= 0 || idx->K > INT32_MAX - 31 || idx->n_words <= 0 ||
        idx->n_words > POPSIEVE_HIP_MAX_WORDS || idx->n_words != (idx->K + 31) / 32 ||
        idx->n_waves <= 0) {
        return POPSIEVE_ERR_UNSUPPORTED;
    }
    if (idx->use_hadamard != 0 && idx->use_hadamard != 1) return POPSIEVE_ERR_INVALID_ARG;
    if (idx->use_hadamard) {
        if (!idx->d_x_rot ||
            idx->hadamard_block < 2 || idx->hadamard_block > 8192 ||
            (idx->hadamard_block & (idx->hadamard_block - 1)) != 0 ||
            (idx->K % idx->hadamard_block) != 0) {
            return POPSIEVE_ERR_INVALID_ARG;
        }
        int32_t expected_two = (idx->hadamard_block < idx->K) ? 1 : 0;
        if (idx->hadamard_two_round != expected_two) {
            return POPSIEVE_ERR_INVALID_ARG;
        }
        if (!idx->hadamard_stateless) {
            if (!idx->d_hadamard_d1) return POPSIEVE_ERR_INVALID_ARG;
            if (idx->hadamard_two_round && (!idx->d_hadamard_perm || !idx->d_hadamard_d2 || !idx->d_x_rot_tmp)) {
                return POPSIEVE_ERR_INVALID_ARG;
            }
        } else if (idx->K > 8192) {
            return POPSIEVE_ERR_INVALID_ARG;
        }
    }

    popsieve_shortlist_params p = params_in ? *params_in : popsieve_default_shortlist_params();
    if (p.act_bits    == 0) p.act_bits    = 3;
    if (p.r_per_wave  == 0) p.r_per_wave  = 2;
    if (p.micro_batch <= 0) p.micro_batch = POPSIEVE_HIP_MAX_CHUNK;
    if (!std::isfinite(p.clip_sigma)) return POPSIEVE_ERR_INVALID_ARG;
    if (!(p.clip_sigma > 0.0f)) {
        p.clip_sigma = (idx->use_hadamard && p.act_bits == 2) ? 1.96f
                     : ((idx->use_hadamard && p.act_bits == 3) ? 2.4f : 3.0f);
    }
    if (p.act_bits < 1 || p.act_bits > 4) return POPSIEVE_ERR_UNSUPPORTED;
    if (p.r_per_wave < 1 || p.r_per_wave > 2) return POPSIEVE_ERR_UNSUPPORTED;
    if (p.max_words < 0 || p.energy_mode < POPSIEVE_ENERGY_FULL || p.energy_mode > POPSIEVE_ENERGY_HYBRID) {
        return POPSIEVE_ERR_INVALID_ARG;
    }

    const int32_t n_active = (p.energy_mode == POPSIEVE_ENERGY_FULL || p.max_words == 0 || p.max_words >= idx->n_words)
                             ? idx->n_words : p.max_words;
    const bool is_full = (n_active == idx->n_words);

    const int32_t waves_per_blk = (idx->waves_per_blk == 4 || idx->waves_per_blk == 8) ? idx->waves_per_blk : 4;
    const dim3 sl_grid((uint32_t)((idx->n_waves + waves_per_blk - 1) / waves_per_blk));

    /* Clamp chunk_cap down to the largest valid kR_bucket in {1, 2, 4, 6, 8} that fits in 64 KiB LDS */
    const size_t raw_static_lds = (is_full ? sizeof(int32_t) : (size_t)POPSIEVE_HIP_MAX_WORDS * sizeof(int32_t))
                                + (size_t)POPSIEVE_HIP_MAX_CHUNK * sizeof(float);
    const size_t static_lds     = (raw_static_lds + 15u) & ~(size_t)15u;
    const size_t max_dyn_lds    = 65536u - static_lds;
    const size_t bytes_per_row  = (size_t)p.act_bits * (size_t)n_active * sizeof(uint32_t);
    const int32_t raw_lds_chunk = (int32_t)(max_dyn_lds / bytes_per_row);
    int32_t max_lds_bucket = 0;
    if      (raw_lds_chunk >= 8) max_lds_bucket = 8;
    else if (raw_lds_chunk >= 6) max_lds_bucket = 6;
    else if (raw_lds_chunk >= 4) max_lds_bucket = 4;
    else if (raw_lds_chunk >= 2) max_lds_bucket = 2;
    else if (raw_lds_chunk >= 1) max_lds_bucket = 1;
    else return POPSIEVE_ERR_UNSUPPORTED;

    int32_t chunk_cap = (p.micro_batch < POPSIEVE_HIP_MAX_CHUNK) ? p.micro_batch : POPSIEVE_HIP_MAX_CHUNK;
    if (chunk_cap > max_lds_bucket) chunk_cap = max_lds_bucket;
    if (chunk_cap > N) chunk_cap = N;

    const int32_t M = p.r_per_wave * idx->n_waves;

    for (int32_t n0 = 0; n0 < N; n0 += chunk_cap) {
        int32_t n_chunk = (N - n0 < chunk_cap) ? (N - n0) : chunk_cap;
        const float * x_chunk = d_X + (size_t)n0 * (size_t)idx->K;

        if (idx->use_hadamard) {
            if (idx->hadamard_stateless) {
                const size_t fwht_lds = (size_t)idx->K * sizeof(float);
                hipLaunchKernelGGL(
                    k_popsieve_fwht_stateless, dim3((uint32_t)n_chunk), dim3(256), fwht_lds, stream,
                    x_chunk, idx->d_x_rot, idx->K, idx->hadamard_block, idx->hadamard_two_round, idx->hadamard_seed);
                if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;
            } else {
                const int32_t n_blks   = idx->K / idx->hadamard_block;
                const size_t  fwht_lds = (size_t)idx->hadamard_block * sizeof(float);
                if (!idx->hadamard_two_round) {
                    hipLaunchKernelGGL(
                        k_popsieve_fwht_pass, dim3((uint32_t)n_chunk, (uint32_t)n_blks), dim3(256), fwht_lds, stream,
                        x_chunk, idx->d_x_rot, idx->d_hadamard_d1, (const int32_t *)nullptr,
                        idx->K, idx->hadamard_block, 0, idx->d_deltas);
                    if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;
                } else {
                    hipLaunchKernelGGL(
                        k_popsieve_fwht_pass, dim3((uint32_t)n_chunk, (uint32_t)n_blks), dim3(256), fwht_lds, stream,
                        x_chunk, idx->d_x_rot_tmp, idx->d_hadamard_d1, (const int32_t *)nullptr,
                        idx->K, idx->hadamard_block, 1, idx->d_deltas);
                    if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;
                    hipLaunchKernelGGL(
                        k_popsieve_fwht_pass, dim3((uint32_t)n_chunk, (uint32_t)n_blks), dim3(256), fwht_lds, stream,
                        idx->d_x_rot_tmp, idx->d_x_rot, idx->d_hadamard_d2, idx->d_hadamard_perm,
                        idx->K, idx->hadamard_block, 2, idx->d_deltas);
                    if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;
                }
            }
            x_chunk = idx->d_x_rot;
        }

        const int32_t need_we = (!is_full && p.energy_mode != POPSIEVE_ENERGY_STATIC_W) ? 1 : 0;
        hipLaunchKernelGGL(
            k_popsieve_prep_rows, dim3((uint32_t)n_chunk), dim3(256), 0, stream,
            x_chunk, idx->K, idx->n_words, p.act_bits, p.clip_sigma, need_we,
            idx->d_x_inv, idx->d_deltas, idx->d_word_e);
        if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;

        if (!is_full) {
            hipLaunchKernelGGL(
                k_popsieve_select_words, dim3(1), dim3(256), 0, stream,
                n_chunk, idx->n_words, (int32_t)p.energy_mode, n_active,
                idx->d_word_e, idx->d_word_w_energy, idx->d_static_word_order, idx->d_active_words);
            if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;
        }

        const int32_t kR_bucket = (n_chunk == 1) ? 1 : (n_chunk == 2 ? 2 : (n_chunk <= 4 ? 4 : (n_chunk <= 6 ? 6 : 8)));
        const size_t  lds_bytes = (size_t)kR_bucket * (size_t)p.act_bits * (size_t)n_active * sizeof(uint32_t);
        if (lds_bytes > max_dyn_lds) return POPSIEVE_ERR_UNSUPPORTED;
        int32_t * dst_ids = d_out_ids + (size_t)n0 * (size_t)M;

        #define DISPATCH_SL(WB, AB) \
            do { \
                if (p.r_per_wave == 1) { \
                    if (is_full) dispatch_shortlist_kR<WB, AB, 1, true >(n_chunk, sl_grid, lds_bytes, stream, idx, n_chunk, n_active, M, dst_ids); \
                    else         dispatch_shortlist_kR<WB, AB, 1, false>(n_chunk, sl_grid, lds_bytes, stream, idx, n_chunk, n_active, M, dst_ids); \
                } else { \
                    if (is_full) dispatch_shortlist_kR<WB, AB, 2, true >(n_chunk, sl_grid, lds_bytes, stream, idx, n_chunk, n_active, M, dst_ids); \
                    else         dispatch_shortlist_kR<WB, AB, 2, false>(n_chunk, sl_grid, lds_bytes, stream, idx, n_chunk, n_active, M, dst_ids); \
                } \
            } while (0)

        if (idx->weight_bits == 1) {
            if      (p.act_bits == 1) DISPATCH_SL(1, 1);
            else if (p.act_bits == 2) DISPATCH_SL(1, 2);
            else if (p.act_bits == 3) DISPATCH_SL(1, 3);
            else                      DISPATCH_SL(1, 4);
        } else {
            if      (p.act_bits == 1) DISPATCH_SL(2, 1);
            else if (p.act_bits == 2) DISPATCH_SL(2, 2);
            else if (p.act_bits == 3) DISPATCH_SL(2, 3);
            else                      DISPATCH_SL(2, 4);
        }
        #undef DISPATCH_SL
        if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;
    }

    return POPSIEVE_OK;
}

extern "C" popsieve_status popsieve_hip_gather_rerank(
    const void    * d_W,
    popsieve_dtype    w_dtype,
    int32_t         V,
    int32_t         K,
    const float   * d_X,
    const int32_t * d_cand_ids,
    int32_t         N,
    int32_t         M,
    int32_t         k_max,
    float         * d_cand_scores,
    float         * d_out_logits,
    int32_t       * d_out_ids,
    hipStream_t     stream) {
    if (!d_W || !d_X || !d_cand_ids || !d_cand_scores || !d_out_logits || !d_out_ids) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (V <= 0 || K <= 0 || N <= 0 || M <= 0 || k_max <= 0 || k_max > 64) {
        return POPSIEVE_ERR_INVALID_ARG;
    }

    dim3 grid((uint32_t)((M + 7) / 8), (uint32_t)N);
    if (w_dtype == POPSIEVE_DTYPE_Q8_0) {
        if (K % 32 != 0) return POPSIEVE_ERR_SHAPE;
        hipLaunchKernelGGL(
            k_popsieve_gather_q8_0, grid, dim3(256), 0, stream,
            (const uint8_t *)d_W, d_X, d_cand_ids, V, K, M, d_cand_scores);
    } else if (w_dtype == POPSIEVE_DTYPE_F32) {
        hipLaunchKernelGGL(
            k_popsieve_gather_f32, grid, dim3(256), 0, stream,
            (const float *)d_W, d_X, d_cand_ids, V, K, M, d_cand_scores);
    } else {
        return POPSIEVE_ERR_UNSUPPORTED;
    }

    hipLaunchKernelGGL(
        k_popsieve_stage2_topk, dim3((uint32_t)N), dim3(256), 0, stream,
        d_cand_scores, d_cand_ids, V, M, k_max, d_out_logits, d_out_ids);

    return (hipGetLastError() == hipSuccess) ? POPSIEVE_OK : POPSIEVE_ERR_INVALID_ARG;
}
