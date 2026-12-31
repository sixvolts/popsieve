#include "popsieve_hip.h"

#include <hip/hip_fp16.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#define POPSIEVE_HIP_TILE_ROWS  256
#define POPSIEVE_HIP_MAX_CHUNK  8
#define POPSIEVE_HIP_MAX_WORDS  512 /* Supports K up to 16,384 */

static inline __device__ float hip_fp16_bits_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

/* Kernel 0: Exact orthogonal block-FWHT in LDS (grid=(n_chunk, K/block), block=(256)).
 * Dynamic LDS = block * sizeof(float) (<= 32 KiB for block <= 8192).
 * When perm == nullptr (round 1): loads in[c*K + base + i] * d[base + i].
 * When perm != nullptr (round 2): loads in[c*K + perm[base + i]] * d[base + i].
 */
__global__ void k_popsieve_fwht_pass(
    const float   * __restrict__ in_x,
    float         * __restrict__ out_x,
    const float   * __restrict__ d_signs,
    const int32_t * __restrict__ perm,
    int32_t                      K,
    int32_t                      block_sz) {
    extern __shared__ float s_x[];
    const int c    = (int)blockIdx.x;
    const int blk  = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int base = blk * block_sz;
    const float * src_row = in_x + (size_t)c * (size_t)K;
    float       * dst_row = out_x + (size_t)c * (size_t)K;

    for (int i = tid; i < block_sz; i += 256) {
        int g = base + i;
        int src_idx = perm ? perm[g] : g;
        s_x[i] = src_row[src_idx] * d_signs[g];
    }
    __syncthreads();

    const int n_pairs = block_sz >> 1;
    for (int h = 1; h < block_sz; h <<= 1) {
        const int mask = h - 1;
        for (int p = tid; p < n_pairs; p += 256) {
            const int i0 = ((p & ~mask) << 1) | (p & mask);
            const int i1 = i0 | h;
            const float u = s_x[i0];
            const float v = s_x[i1];
            s_x[i0] = u + v;
            s_x[i1] = u - v;
        }
        __syncthreads();
    }

    const float inv_sqrt = 1.0f / sqrtf((float)block_sz);
    for (int i = tid; i < block_sz; i += 256) {
        dst_row[base + i] = s_x[i] * inv_sqrt;
    }
}

/* Kernel 1: Quantize up to N_chunk <= 8 activation rows into pre-inverted bitplanes
 * and select top-n_active words (dynamic_x / static_w / hybrid / full).
 * Launched with grid=(1), block=(256).
 */
__global__ void k_popsieve_prep(
    const float   * __restrict__ X,
    int32_t                      n_chunk,
    int32_t                      K,
    int32_t                      n_words,
    int32_t                      act_bits,
    float                        clip_sigma,
    int32_t                      energy_mode,
    int32_t                      n_active,
    const float   * __restrict__ word_w_energy,
    const int32_t * __restrict__ static_word_order,
    uint32_t      * __restrict__ out_x_inv,      /* [n_chunk, act_bits, n_words] */
    float         * __restrict__ out_deltas,     /* [n_chunk] */
    int32_t       * __restrict__ out_active_words) {
    __shared__ double s_red[256];
    __shared__ float  s_we_sum[POPSIEVE_HIP_MAX_WORDS];
    __shared__ int32_t s_word_idx[POPSIEVE_HIP_MAX_WORDS];

    const int tid = (int)threadIdx.x;
    for (int w = tid; w < n_words; w += 256) {
        s_we_sum[w] = 0.0f;
    }
    __syncthreads();

    const uint32_t levels = 1u << (uint32_t)act_bits;

    for (int c = 0; c < n_chunk; ++c) {
        const float * x = X + (size_t)c * (size_t)K;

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
            __syncthreads();
            continue;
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

        /* 3. Per-word bitpacking + normalized word energy accumulation */
        for (int w = tid; w < n_words; w += 256) {
            int j0 = w * 32;
            int j1 = (j0 + 32 < K) ? (j0 + 32) : K;
            double we = 0.0;
            uint32_t planes[4] = {0u, 0u, 0u, 0u};
            for (int j = j0; j < j1; ++j) {
                double vd = (double)x[j];
                double vs = vd * inv_max;
                we += vs * vs;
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
            s_we_sum[w] += (float)(we * inv_tot);
            for (int p = 0; p < act_bits; ++p) {
                out_x_inv[(size_t)c * (size_t)act_bits * (size_t)n_words + (size_t)p * (size_t)n_words + (size_t)w] = c_ok ? ~planes[p] : 0xFFFFFFFFu;
            }
        }
        __syncthreads();
    }

    /* 4. Select active words (parallel O(n_words) rank count — <2 us instead of serial O(n^2)!) */
    if (energy_mode == POPSIEVE_ENERGY_FULL || n_active >= n_words) {
        for (int w = tid; w < n_words; w += 256) out_active_words[w] = w;
        return;
    }

    if (energy_mode == POPSIEVE_ENERGY_STATIC_W) {
        /* Mark top-n_active static words in parallel, then compact in ascending word order */
        for (int w = tid; w < n_words; w += 256) s_word_idx[w] = 0;
        __syncthreads();
        for (int i = tid; i < n_active; i += 256) s_word_idx[static_word_order[i]] = 1;
        __syncthreads();
        if (tid == 0) {
            int out_i = 0;
            for (int w = 0; w < n_words; ++w) {
                if (s_word_idx[w]) out_active_words[out_i++] = w;
            }
        }
        return;
    }

    if (energy_mode == POPSIEVE_ENERGY_HYBRID) {
        for (int w = tid; w < n_words; w += 256) {
            s_we_sum[w] *= word_w_energy[w];
        }
        __syncthreads();
    }

    /* Parallel exact rank: thread w counts how many words strictly precede w */
    for (int w = tid; w < n_words; w += 256) {
        float ew = s_we_sum[w];
        int rank = 0;
        for (int j = 0; j < n_words; ++j) {
            float ej = s_we_sum[j];
            if (ej > ew || (ej == ew && j < w)) rank++;
        }
        s_word_idx[w] = (rank < n_active) ? 1 : 0;
    }
    __syncthreads();

    if (tid == 0) {
        int out_i = 0;
        for (int w = 0; w < n_words; ++w) {
            if (s_word_idx[w]) out_active_words[out_i++] = w;
        }
    }
}

/* Kernel 2: Wave-interleaved Stage-1 bit-sliced XOR+POPCNT shortlist.
 * grid=(n_waves), block=(256). Each block scores 256 vocab rows for up to 8 queries simultaneously,
 * streaming sign_table (+ mag_table for 2b) ONCE per active word.
 */
template <int WEIGHT_BITS, int ACT_BITS>
__global__ void k_popsieve_shortlist(
    const uint32_t * __restrict__ sign_table,
    const uint32_t * __restrict__ mag_table,
    const uint32_t * __restrict__ x_inv_all,    /* [n_chunk, ACT_BITS, n_words] */
    const float    * __restrict__ deltas,       /* [n_chunk] */
    const int32_t  * __restrict__ active_words, /* [n_active] */
    int32_t                       n_chunk,
    int32_t                       V_limit,
    int32_t                       V_pad,
    int32_t                       K,
    int32_t                       n_words,
    int32_t                       n_waves,
    int32_t                       n_active,
    int32_t                       r_per_wave,
    int32_t                       M,
    int32_t        * __restrict__ out_ids) {    /* [n_chunk, M] */
    const int wave     = (int)blockIdx.x;
    const int local    = (int)threadIdx.x;
    const int orig_row = local * n_waves + wave;
    const size_t slot  = (size_t)wave * POPSIEVE_HIP_TILE_ROWS + (size_t)local;

    __shared__ int32_t  s_aw[POPSIEVE_HIP_MAX_WORDS];
    __shared__ float    s_deltas[POPSIEVE_HIP_MAX_CHUNK];
    __shared__ float    s_scores[256];
    __shared__ int32_t  s_ids[256];
    /* Pre-inverted bitplanes for active words only: [n_chunk * ACT_BITS * n_active] */
    extern __shared__ uint32_t s_xinv[];

    for (int i = local; i < n_active; i += 256) {
        s_aw[i] = active_words[i];
    }
    if (local < n_chunk) {
        s_deltas[local] = deltas[local];
    }
    __syncthreads();

    /* Compact active word bitplanes into LDS for O(1) indexed access in inner loop */
    const int total_x = n_chunk * ACT_BITS * n_active;
    for (int idx = local; idx < total_x; idx += 256) {
        int ai = idx % n_active;
        int t  = idx / n_active;
        int p  = t % ACT_BITS;
        int c  = t / ACT_BITS;
        int w  = s_aw[ai];
        s_xinv[idx] = x_inv_all[(size_t)c * (size_t)ACT_BITS * (size_t)n_words + (size_t)p * (size_t)n_words + (size_t)w];
    }
    __syncthreads();

    const int32_t  tail_bits      = K % 32;
    const uint32_t last_word_mask = (tail_bits == 0) ? 0xFFFFFFFFu : ((1u << (uint32_t)tail_bits) - 1u);
    const int32_t  last_w         = n_words - 1;
    const int32_t  center_mul     = (1 << ACT_BITS) - 1;

    int32_t k_eff = n_active * 32;
    if (tail_bits != 0 && n_active > 0 && s_aw[n_active - 1] == last_w) {
        k_eff -= (32 - tail_bits);
    }

    int32_t acc_weighted[POPSIEVE_HIP_MAX_CHUNK];
    #pragma unroll
    for (int c = 0; c < POPSIEVE_HIP_MAX_CHUNK; ++c) acc_weighted[c] = 0;

    int32_t active_hi = 0;

    if (orig_row < V_limit) {
        for (int ai = 0; ai < n_active; ++ai) {
            const int32_t  w    = s_aw[ai];
            const uint32_t mask = (w == last_w) ? last_word_mask : 0xFFFFFFFFu;
            const uint32_t sw   = sign_table[(size_t)w * (size_t)V_pad + slot];
            uint32_t hw = 0u;
            if constexpr (WEIGHT_BITS == 2) {
                hw = mag_table[(size_t)w * (size_t)V_pad + slot] & mask;
                active_hi += (int32_t)__popc(hw);
            }

            for (int c = 0; c < n_chunk; ++c) {
                const int base = c * ACT_BITS * n_active + ai;
                int32_t wsum = 0;
                #pragma unroll
                for (int p = 0; p < ACT_BITS; ++p) {
                    const uint32_t xw = s_xinv[base + p * n_active];
                    const uint32_t a  = (sw ^ xw) & mask;
                    int32_t cnt = (int32_t)__popc(a);
                    if constexpr (WEIGHT_BITS == 2) {
                        cnt += 2 * (int32_t)__popc(a & hw);
                    }
                    wsum += cnt << p;
                }
                acc_weighted[c] += wsum;
            }
        }
    }

    float scale = 0.0f;
    if (orig_row < V_limit) {
        uint32_t su = sign_table[(size_t)n_words * (size_t)V_pad + slot];
        memcpy(&scale, &su, sizeof(scale));
    }

    const int32_t eff_k = (WEIGHT_BITS == 2) ? (k_eff + 2 * active_hi) : k_eff;
    const int32_t center_const = center_mul * eff_k;

    /* Per-query deterministic block top-r selection (r = 1 or 2) */
    for (int c = 0; c < n_chunk; ++c) {
        float score = -INFINITY;
        int32_t id  = -1;
        if (orig_row < V_limit) {
            float dx = s_deltas[c];
            if (dx == 0.0f || scale == 0.0f) {
                score = 0.0f;
            } else {
                int32_t acc = 2 * acc_weighted[c] - center_const;
                score = scale * dx * (float)acc;
            }
            if (isnan(score)) {
                score = -INFINITY;
                id    = -1;
            } else {
                id = orig_row;
            }
        }

        float   my_score = score;
        int32_t my_id    = id;

        for (int pass = 0; pass < r_per_wave; ++pass) {
            s_scores[local] = my_score;
            s_ids[local]    = my_id;
            __syncthreads();

            for (int stride = 128; stride > 0; stride >>= 1) {
                if (local < stride) {
                    float   sa = s_scores[local],         sb = s_scores[local + stride];
                    int32_t ia = s_ids[local],            ib = s_ids[local + stride];
                    bool take_b = (ib >= 0) && (ia < 0 || sb > sa || (sb == sa && ib < ia));
                    if (take_b) {
                        s_scores[local] = sb;
                        s_ids[local]    = ib;
                    }
                }
                __syncthreads();
            }

            int32_t winner = s_ids[0];
            if (local == 0) {
                out_ids[(size_t)c * (size_t)M + (size_t)wave * (size_t)r_per_wave + (size_t)pass] = winner;
            }
            if (my_id == winner) {
                my_score = -INFINITY;
                my_id    = -1;
            }
            __syncthreads();
        }
    }
}

/* Kernel 3a: Exact Stage-2 Gather-GEMV for Q8_0 weights (8 candidates per 256-thread block,
 * 32 threads/cand). Uses barrier-free 32-lane warp shuffles (portable Wave32 & Wave64, no early-return UB).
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
    const int sub  = (int)threadIdx.x >> 5; /* 0..7 */
    const int lane = (int)threadIdx.x & 31; /* 0..31 */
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

    /* Barrier-free 32-lane sub-group reduction (valid on both Wave32 and Wave64) */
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
    __shared__ int32_t s_picked[64]; /* Supports k_max <= 64 */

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
    if ((int64_t)host_idx->n_waves * (int64_t)host_idx->tile_rows > (int64_t)host_idx->V_pad) {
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

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->V                  = host_idx->V;
    out_dev->V_limit            = host_idx->V_limit;
    out_dev->V_pad              = host_idx->V_pad;
    out_dev->K                  = host_idx->K;
    out_dev->n_words            = host_idx->n_words;
    out_dev->n_waves            = host_idx->n_waves;
    out_dev->tile_rows          = host_idx->tile_rows;
    out_dev->weight_bits        = host_idx->weight_bits;
    out_dev->index_bytes        = host_idx->index_bytes;
    out_dev->use_hadamard       = host_idx->use_hadamard;
    out_dev->hadamard_block     = host_idx->use_hadamard ? host_idx->hadamard_block     : 0;
    out_dev->hadamard_two_round = host_idx->use_hadamard ? host_idx->hadamard_two_round : 0;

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
        if (hipMalloc(&out_dev->d_hadamard_d1, k_f32) != hipSuccess) goto fail;
        if (hipMemcpy(out_dev->d_hadamard_d1, host_idx->hadamard_d1, k_f32, hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }
        if (hipMalloc(&out_dev->d_x_rot, (size_t)POPSIEVE_HIP_MAX_CHUNK * k_f32) != hipSuccess) goto fail;
        if (host_idx->hadamard_two_round) {
            size_t k_i32 = (size_t)host_idx->K * sizeof(int32_t);
            if (hipMalloc(&out_dev->d_hadamard_perm, k_i32) != hipSuccess) goto fail;
            if (hipMemcpy(out_dev->d_hadamard_perm, host_idx->hadamard_perm, k_i32, hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }
            if (hipMalloc(&out_dev->d_hadamard_d2, k_f32) != hipSuccess) goto fail;
            if (hipMemcpy(out_dev->d_hadamard_d2, host_idx->hadamard_d2, k_f32, hipMemcpyHostToDevice) != hipSuccess) { err = POPSIEVE_ERR_INVALID_ARG; goto fail; }
            if (hipMalloc(&out_dev->d_x_rot_tmp, (size_t)POPSIEVE_HIP_MAX_CHUNK * k_f32) != hipSuccess) goto fail;
        }
    }

    if (hipMalloc(&out_dev->d_x_inv, (size_t)POPSIEVE_HIP_MAX_CHUNK * 4 * (size_t)host_idx->n_words * sizeof(uint32_t)) != hipSuccess) goto fail;
    if (hipMalloc(&out_dev->d_deltas, (size_t)POPSIEVE_HIP_MAX_CHUNK * sizeof(float)) != hipSuccess) goto fail;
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
    if (!idx || !idx->d_sign_table || !idx->d_x_inv || !idx->d_deltas || !idx->d_active_words ||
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
        if (!idx->d_hadamard_d1 || !idx->d_x_rot ||
            idx->hadamard_block < 2 || idx->hadamard_block > 8192 ||
            (idx->hadamard_block & (idx->hadamard_block - 1)) != 0 ||
            (idx->K % idx->hadamard_block) != 0) {
            return POPSIEVE_ERR_INVALID_ARG;
        }
        int32_t expected_two = (idx->hadamard_block < idx->K) ? 1 : 0;
        if (idx->hadamard_two_round != expected_two) {
            return POPSIEVE_ERR_INVALID_ARG;
        }
        if (idx->hadamard_two_round && (!idx->d_hadamard_perm || !idx->d_hadamard_d2 || !idx->d_x_rot_tmp)) {
            return POPSIEVE_ERR_INVALID_ARG;
        }
    }

    popsieve_shortlist_params p = params_in ? *params_in : popsieve_default_shortlist_params();
    if (p.act_bits    == 0) p.act_bits    = 3;
    if (p.r_per_wave  == 0) p.r_per_wave  = 2;
    if (p.micro_batch <= 0) p.micro_batch = POPSIEVE_HIP_MAX_CHUNK;
    if (!std::isfinite(p.clip_sigma)) return POPSIEVE_ERR_INVALID_ARG;
    if (!(p.clip_sigma > 0.0f)) p.clip_sigma = 3.0f;
    if (p.act_bits < 2 || p.act_bits > 4) return POPSIEVE_ERR_UNSUPPORTED;
    if (p.r_per_wave < 1 || p.r_per_wave > 2) return POPSIEVE_ERR_UNSUPPORTED;
    if (p.max_words < 0 || p.energy_mode < POPSIEVE_ENERGY_FULL || p.energy_mode > POPSIEVE_ENERGY_HYBRID) {
        return POPSIEVE_ERR_INVALID_ARG;
    }

    const int32_t n_active = (p.energy_mode == POPSIEVE_ENERGY_FULL || p.max_words == 0 || p.max_words >= idx->n_words)
                             ? idx->n_words : p.max_words;

    /* Clamp chunk_cap so static + dynamic LDS strictly fits within 64 KiB (even at n_active=512, act_bits=4) */
    const size_t static_lds    = (size_t)POPSIEVE_HIP_MAX_WORDS * sizeof(int32_t)
                               + (size_t)POPSIEVE_HIP_MAX_CHUNK * sizeof(float)
                               + 256 * sizeof(float) + 256 * sizeof(int32_t);
    const size_t max_dyn_lds   = 65536u - static_lds;
    const size_t bytes_per_row = (size_t)p.act_bits * (size_t)n_active * sizeof(uint32_t);
    const int32_t max_lds_chunk = (int32_t)(max_dyn_lds / bytes_per_row);
    if (max_lds_chunk < 1) return POPSIEVE_ERR_UNSUPPORTED;

    int32_t chunk_cap = (p.micro_batch < POPSIEVE_HIP_MAX_CHUNK) ? p.micro_batch : POPSIEVE_HIP_MAX_CHUNK;
    if (chunk_cap > max_lds_chunk) chunk_cap = max_lds_chunk;
    if (chunk_cap > N) chunk_cap = N;

    const int32_t M = p.r_per_wave * idx->n_waves;

    for (int32_t n0 = 0; n0 < N; n0 += chunk_cap) {
        int32_t n_chunk = (N - n0 < chunk_cap) ? (N - n0) : chunk_cap;
        const float * x_chunk = d_X + (size_t)n0 * (size_t)idx->K;

        if (idx->use_hadamard) {
            const int32_t n_blks    = idx->K / idx->hadamard_block;
            const size_t  fwht_lds  = (size_t)idx->hadamard_block * sizeof(float);
            if (!idx->hadamard_two_round) {
                hipLaunchKernelGGL(
                    k_popsieve_fwht_pass, dim3((uint32_t)n_chunk, (uint32_t)n_blks), dim3(256), fwht_lds, stream,
                    x_chunk, idx->d_x_rot, idx->d_hadamard_d1, (const int32_t *)nullptr,
                    idx->K, idx->hadamard_block);
                if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;
            } else {
                hipLaunchKernelGGL(
                    k_popsieve_fwht_pass, dim3((uint32_t)n_chunk, (uint32_t)n_blks), dim3(256), fwht_lds, stream,
                    x_chunk, idx->d_x_rot_tmp, idx->d_hadamard_d1, (const int32_t *)nullptr,
                    idx->K, idx->hadamard_block);
                if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;
                hipLaunchKernelGGL(
                    k_popsieve_fwht_pass, dim3((uint32_t)n_chunk, (uint32_t)n_blks), dim3(256), fwht_lds, stream,
                    idx->d_x_rot_tmp, idx->d_x_rot, idx->d_hadamard_d2, idx->d_hadamard_perm,
                    idx->K, idx->hadamard_block);
                if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;
            }
            x_chunk = idx->d_x_rot;
        }

        hipLaunchKernelGGL(
            k_popsieve_prep, dim3(1), dim3(256), 0, stream,
            x_chunk,
            n_chunk, idx->K, idx->n_words, p.act_bits, p.clip_sigma,
            (int32_t)p.energy_mode, n_active,
            idx->d_word_w_energy, idx->d_static_word_order,
            idx->d_x_inv, idx->d_deltas, idx->d_active_words);
        if (hipGetLastError() != hipSuccess) return POPSIEVE_ERR_INVALID_ARG;

        size_t lds_bytes = (size_t)n_chunk * (size_t)p.act_bits * (size_t)n_active * sizeof(uint32_t);
        int32_t * dst_ids = d_out_ids + (size_t)n0 * (size_t)M;

        #define LAUNCH_SL(WB, AB) \
            hipLaunchKernelGGL( \
                HIP_KERNEL_NAME(k_popsieve_shortlist<WB, AB>), \
                dim3(idx->n_waves), dim3(256), lds_bytes, stream, \
                idx->d_sign_table, idx->d_mag_table, idx->d_x_inv, idx->d_deltas, idx->d_active_words, \
                n_chunk, idx->V_limit, idx->V_pad, idx->K, idx->n_words, idx->n_waves, \
                n_active, p.r_per_wave, M, dst_ids)

        if (idx->weight_bits == 1) {
            if      (p.act_bits == 2) LAUNCH_SL(1, 2);
            else if (p.act_bits == 3) LAUNCH_SL(1, 3);
            else                      LAUNCH_SL(1, 4);
        } else {
            if      (p.act_bits == 2) LAUNCH_SL(2, 2);
            else if (p.act_bits == 3) LAUNCH_SL(2, 3);
            else                      LAUNCH_SL(2, 4);
        }
        #undef LAUNCH_SL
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
