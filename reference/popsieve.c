#include "popsieve.h"
#include "popsieve_dequant.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline uint32_t popsieve_popcnt32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcount(x);
#else
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
#endif
}

static inline int popsieve_is_pow2(int32_t x) {
    return x > 0 && (x & (x - 1)) == 0;
}

static inline int popsieve_is_weight_dtype(popsieve_dtype dtype) {
    return dtype >= POPSIEVE_DTYPE_F32 && dtype <= POPSIEVE_DTYPE_Q8_K;
}

static inline int popsieve_is_act_dtype(popsieve_dtype dtype) {
    return dtype == POPSIEVE_DTYPE_F32 || dtype == POPSIEVE_DTYPE_F16 || dtype == POPSIEVE_DTYPE_BF16;
}

static inline int popsieve_valid_tensor_stride(const popsieve_tensor * t) {
    if (!t || !t->data || t->rows <= 0 || t->cols <= 0) return 0;
    size_t rb = popsieve_row_bytes(t->dtype, t->cols);
    if (rb == 0) return 0;
    if (t->row_stride_bytes != 0 && t->row_stride_bytes < rb) return 0;
    return 1;
}

static inline const uint8_t * popsieve_row_ptr(const popsieve_tensor * t, int32_t row) {
    size_t stride = t->row_stride_bytes ? t->row_stride_bytes : popsieve_row_bytes(t->dtype, t->cols);
    return (const uint8_t *)t->data + (size_t)row * stride;
}

static inline uint8_t * popsieve_row_ptr_mut(popsieve_tensor * t, int32_t row) {
    size_t stride = t->row_stride_bytes ? t->row_stride_bytes : popsieve_row_bytes(t->dtype, t->cols);
    return (uint8_t *)t->data + (size_t)row * stride;
}

static inline float popsieve_read_f32_unaligned(const uint8_t * p) {
    float v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void popsieve_write_f32_unaligned(uint8_t * p, float v) {
    memcpy(p, &v, sizeof(v));
}

static inline void popsieve_write_u16_le(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static inline float popsieve_apply_epilog(float z, int32_t tok_id, const popsieve_epilog * epilog) {
    if (!epilog) return z;
    if (epilog->bias) {
        z += epilog->bias[tok_id];
    }
    if (isfinite(epilog->logit_scale) && epilog->logit_scale > 0.0f && epilog->logit_scale != 1.0f) {
        z *= epilog->logit_scale;
    }
    if (isfinite(epilog->softcap) && epilog->softcap > 0.0f) {
        z = epilog->softcap * tanhf(z / epilog->softcap);
    }
    return z;
}

static inline void popsieve_topk_insert(float * scores, int32_t * ids, int32_t k, float score, int32_t id) {
    if (k <= 0 || isnan(score)) return;
    int32_t last = k - 1;
    if (score < scores[last]) return;
    if (score == scores[last] && (ids[last] >= 0 && id >= ids[last])) return;

    int32_t pos = last;
    while (pos > 0) {
        float   prev_s  = scores[pos - 1];
        int32_t prev_id = ids[pos - 1];
        if (score > prev_s || (score == prev_s && (prev_id < 0 || id < prev_id))) {
            scores[pos] = prev_s;
            ids[pos]    = prev_id;
            pos--;
        } else {
            break;
        }
    }
    scores[pos] = score;
    ids[pos]    = id;
}

/* Word sorting comparator for static / dynamic energy ranking */
typedef struct popsieve_word_score {
    int32_t word;
    float   energy;
} popsieve_word_score;

static int popsieve_cmp_word_score_desc(const void * a, const void * b) {
    const popsieve_word_score * wa = (const popsieve_word_score *)a;
    const popsieve_word_score * wb = (const popsieve_word_score *)b;
    if (wa->energy > wb->energy) return -1;
    if (wa->energy < wb->energy) return  1;
    return (wa->word < wb->word) ? -1 : (wa->word > wb->word ? 1 : 0);
}

static int popsieve_cmp_i32_asc(const void * a, const void * b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    return (ia < ib) ? -1 : (ia > ib ? 1 : 0);
}

/* Stateless MurmurHash3 fmix32 Rademacher +/-1 signs for cross-backend reproducible FWHT */
static inline float popsieve_hadamard_sign(uint64_t seed, int32_t round, int32_t j) {
    uint32_t s_mix = (round == 0) ? (uint32_t)(seed & 0xFFFFFFFFu) : (uint32_t)(seed >> 32);
    uint32_t h = (uint32_t)j ^ s_mix ^ (round == 0 ? 0x504F5053u : 0x49455645u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return (h & 1u) ? 1.0f : -1.0f;
}

static void popsieve_fwht_blocks_inplace(float * row, int32_t K, int32_t block) {
    const float inv_sqrt = 1.0f / sqrtf((float)block);
    for (int32_t base = 0; base < K; base += block) {
        float * x = row + base;
        for (int32_t h = 1; h < block; h <<= 1) {
            int32_t step = h << 1;
            int32_t is_last = (h == (block >> 1));
            for (int32_t i = 0; i < block; i += step) {
                for (int32_t j = i; j < i + h; ++j) {
                    float u = x[j];
                    float v = x[j + h];
                    if (is_last) {
                        x[j]     = (u + v) * inv_sqrt;
                        x[j + h] = (u - v) * inv_sqrt;
                    } else {
                        x[j]     = u + v;
                        x[j + h] = u - v;
                    }
                }
            }
        }
    }
}

/* Rotate one F32 row [K] using index's orthogonal Hadamard metadata; tmp must hold K floats if two_round.
 * Applies exact power-of-2 ldexpf(1.0f, +/-80) scaling for extreme magnitudes to prevent butterfly overflow/underflow.
 */
static void popsieve_hadamard_row(
    const float   * in_row,
    float         * out_row,
    float         * tmp_row,
    int32_t         K,
    int32_t         block,
    int32_t         two_round,
    const float   * d1,
    const int32_t * perm,
    const float   * d2) {
    float max_abs = 0.0f;
    int   has_bad = 0;
    for (int32_t j = 0; j < K; ++j) {
        float v = in_row[j];
        if (!isfinite(v)) {
            has_bad = 1;
        } else {
            float a = fabsf(v);
            if (a > max_abs) max_abs = a;
        }
    }
    if (has_bad) {
        for (int32_t j = 0; j < K; ++j) out_row[j] = NAN;
        return;
    }
    if (!(max_abs > 0.0f)) {
        for (int32_t j = 0; j < K; ++j) out_row[j] = 0.0f;
        return;
    }
    float scale_dn = 1.0f;
    float scale_up = 1.0f;
    if (max_abs > 1e16f) {
        scale_dn = ldexpf(1.0f, -80);
        scale_up = ldexpf(1.0f,  80);
    } else if (max_abs < 1e-16f) {
        scale_dn = ldexpf(1.0f,  80);
        scale_up = ldexpf(1.0f, -80);
    }

    for (int32_t j = 0; j < K; ++j) {
        out_row[j] = (in_row[j] * scale_dn) * d1[j];
    }
    popsieve_fwht_blocks_inplace(out_row, K, block);
    if (two_round) {
        for (int32_t j = 0; j < K; ++j) {
            tmp_row[j] = out_row[perm[j]] * d2[j];
        }
        popsieve_fwht_blocks_inplace(tmp_row, K, block);
        for (int32_t j = 0; j < K; ++j) {
            out_row[j] = tmp_row[j] * scale_up;
        }
    } else if (scale_up != 1.0f) {
        for (int32_t j = 0; j < K; ++j) {
            out_row[j] *= scale_up;
        }
    }
}

/* Public helper API */

popsieve_config popsieve_default_config(void) {
    popsieve_config cfg;
    cfg.weight_bits       = 1;
    cfg.tile_rows         = 256;
    cfg.v_limit           = 0;
    cfg.two_bit_tau_ratio = 1.2302f;
    cfg.use_hadamard      = 0;
    cfg.hadamard_seed     = 0;
    return cfg;
}

popsieve_config popsieve_recommended_config(void) {
    popsieve_config cfg = popsieve_default_config();
    cfg.use_hadamard = 1;
    return cfg;
}

popsieve_shortlist_params popsieve_default_shortlist_params(void) {
    popsieve_shortlist_params p;
    p.act_bits    = 3;
    p.r_per_wave  = 2;
    p.max_words   = 0;
    p.energy_mode = POPSIEVE_ENERGY_DYNAMIC_X;
    p.clip_sigma  = 3.0f;
    p.micro_batch = 8;
    return p;
}

static float popsieve_default_clip_sigma(const popsieve_index * index, int32_t act_bits) {
    if (index && index->use_hadamard) {
        if (act_bits == 2) return 1.96f;
        if (act_bits == 3) return 2.4f;
    }
    return 3.0f;
}

popsieve_shortlist_params popsieve_recommended_shortlist_params(const popsieve_index * index) {
    popsieve_shortlist_params p = popsieve_default_shortlist_params();
    if (index && index->use_hadamard) {
        p.energy_mode = POPSIEVE_ENERGY_FULL;
        p.max_words   = 0;
        p.clip_sigma  = 2.4f;
    }
    return p;
}

popsieve_shortlist_params popsieve_adaptive_shortlist_params(
    const popsieve_index * index,
    int32_t                batch_n,
    int32_t                greedy) {
    popsieve_shortlist_params p = popsieve_recommended_shortlist_params(index);
    if (index && index->use_hadamard && batch_n >= 3) {
        if (greedy) {
            p.act_bits   = 1;
            p.clip_sigma = 3.0f;
        } else {
            p.act_bits   = 2;
            p.clip_sigma = 1.96f;
        }
    }
    return p;
}

size_t popsieve_row_bytes(popsieve_dtype dtype, int32_t cols) {
    if (cols <= 0) return 0;
    int blk_elems = popsieve_dtype_block_elems(dtype);
    size_t blk_sz = popsieve_dtype_block_bytes(dtype);
    if (blk_elems <= 0 || blk_sz == 0) return 0;
    if (cols % blk_elems != 0) return 0;
    return (size_t)(cols / blk_elems) * blk_sz;
}

const char * popsieve_dtype_name(popsieve_dtype dtype) {
    switch (dtype) {
        case POPSIEVE_DTYPE_F32:  return "F32";
        case POPSIEVE_DTYPE_F16:  return "F16";
        case POPSIEVE_DTYPE_BF16: return "BF16";
        case POPSIEVE_DTYPE_Q4_0: return "Q4_0";
        case POPSIEVE_DTYPE_Q8_0: return "Q8_0";
        case POPSIEVE_DTYPE_Q4_K: return "Q4_K";
        case POPSIEVE_DTYPE_Q5_K: return "Q5_K";
        case POPSIEVE_DTYPE_Q6_K: return "Q6_K";
        case POPSIEVE_DTYPE_Q8_K: return "Q8_K";
        case POPSIEVE_DTYPE_I32:  return "I32";
        default:                return "UNKNOWN";
    }
}

const char * popsieve_status_str(popsieve_status status) {
    switch (status) {
        case POPSIEVE_OK:              return "OK";
        case POPSIEVE_ERR_INVALID_ARG: return "INVALID_ARG";
        case POPSIEVE_ERR_UNSUPPORTED: return "UNSUPPORTED";
        case POPSIEVE_ERR_OOM:         return "OOM";
        case POPSIEVE_ERR_SHAPE:       return "SHAPE";
        default:                     return "UNKNOWN_ERROR";
    }
}

/* 1. Load-time index construction */

popsieve_status popsieve_build_index(
    const popsieve_tensor * W,
    const popsieve_config * cfg_in,
    popsieve_index        * out_index) {
    if (!W || !W->data || !out_index) return POPSIEVE_ERR_INVALID_ARG;
    if (!popsieve_is_weight_dtype(W->dtype)) return POPSIEVE_ERR_UNSUPPORTED;
    if (!popsieve_valid_tensor_stride(W)) return POPSIEVE_ERR_SHAPE;

    popsieve_config cfg = cfg_in ? *cfg_in : popsieve_default_config();
    if (cfg.weight_bits == 0) cfg.weight_bits = 1;
    if (cfg.tile_rows   == 0) cfg.tile_rows   = 256;
    if (cfg.v_limit     == 0) cfg.v_limit     = W->rows;
    if (!isfinite(cfg.two_bit_tau_ratio)) return POPSIEVE_ERR_INVALID_ARG;
    if (!(cfg.two_bit_tau_ratio > 0.0f)) cfg.two_bit_tau_ratio = 1.2302f;

    if (cfg.weight_bits != 1 && cfg.weight_bits != 2) return POPSIEVE_ERR_INVALID_ARG;
    if (!popsieve_is_pow2(cfg.tile_rows) || cfg.tile_rows < 32 || cfg.tile_rows > 1024) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (cfg.v_limit <= 0 || cfg.v_limit > W->rows) return POPSIEVE_ERR_INVALID_ARG;
    if (cfg.use_hadamard != 0 && cfg.use_hadamard != 1) return POPSIEVE_ERR_INVALID_ARG;

    const int32_t V  = W->rows;
    const int32_t K  = W->cols;
    const int32_t Rw = cfg.tile_rows;
    if (V > INT32_MAX - (Rw - 1) || K > INT32_MAX - 31) return POPSIEVE_ERR_SHAPE;

    int32_t h_block     = 0;
    int32_t h_two_round = 0;
    if (cfg.use_hadamard) {
        h_block = (int32_t)((uint32_t)K & (uint32_t)(-(uint32_t)K));
        if (h_block < 2) return POPSIEVE_ERR_UNSUPPORTED; /* Odd K has no Hadamard mixing */
        while (h_block > 8192) h_block >>= 1; /* Keep FWHT blocks <= 32 KiB for GPU LDS portability */
        h_two_round = (h_block < K) ? 1 : 0;
    }

    const int32_t n_waves = (V + Rw - 1) / Rw;
    if ((int64_t)n_waves * (int64_t)Rw > INT32_MAX) return POPSIEVE_ERR_SHAPE;
    const int32_t V_pad   = n_waves * Rw;
    const int32_t n_words = (K + 31) / 32;

    memset(out_index, 0, sizeof(*out_index));

    uint64_t  h_seed = 0;
    float   * h_d1   = NULL;
    int32_t * h_perm = NULL;
    float   * h_d2   = NULL;
    if (cfg.use_hadamard) {
        h_seed = cfg.hadamard_seed ? cfg.hadamard_seed : 0x504F505349455645ULL;
        h_d1 = (float *)malloc((size_t)K * sizeof(float));
        if (!h_d1) return POPSIEVE_ERR_OOM;
        for (int32_t j = 0; j < K; ++j) {
            h_d1[j] = popsieve_hadamard_sign(h_seed, 0, j);
        }
        if (h_two_round) {
            const int32_t n_blks = K / h_block;
            h_perm = (int32_t *)malloc((size_t)K * sizeof(int32_t));
            h_d2   = (float *)malloc((size_t)K * sizeof(float));
            if (!h_perm || !h_d2) {
                free(h_d1); free(h_perm); free(h_d2);
                return POPSIEVE_ERR_OOM;
            }
            /* Exact in-place involution P(b, i) = ((i - b) mod n_blks, i) */
            for (int32_t b = 0; b < n_blks; ++b) {
                for (int32_t i = 0; i < h_block; ++i) {
                    int32_t b2 = (i - b) % n_blks;
                    if (b2 < 0) b2 += n_blks;
                    h_perm[b * h_block + i] = b2 * h_block + i;
                }
            }
            for (int32_t j = 0; j < K; ++j) {
                h_d2[j] = popsieve_hadamard_sign(h_seed, 1, j);
            }
        }
    }

    size_t table_elems = (size_t)(n_words + 1) * (size_t)V_pad;
    uint32_t * sign_table = (uint32_t *)calloc(table_elems, sizeof(uint32_t));
    if (!sign_table) {
        free(h_d1); free(h_perm); free(h_d2);
        return POPSIEVE_ERR_OOM;
    }

    uint32_t * mag_table = NULL;
    if (cfg.weight_bits == 2) {
        mag_table = (uint32_t *)calloc(table_elems, sizeof(uint32_t));
        if (!mag_table) {
            free(h_d1); free(h_perm); free(h_d2);
            free(sign_table);
            return POPSIEVE_ERR_OOM;
        }
    }

    float   * word_w_energy     = (float *)calloc((size_t)n_words, sizeof(float));
    int32_t * static_word_order = (int32_t *)malloc((size_t)n_words * sizeof(int32_t));
    double  * global_word_e     = (double *)calloc((size_t)n_words, sizeof(double));
    if (!word_w_energy || !static_word_order || !global_word_e) {
        free(h_d1); free(h_perm); free(h_d2);
        free(sign_table);
        free(mag_table);
        free(word_w_energy);
        free(static_word_order);
        free(global_word_e);
        return POPSIEVE_ERR_OOM;
    }

    double sum_row_l1     = 0.0;
    double sum_row_l1_sq  = 0.0;
    double sum_w1         = 0.0;
    double sum_w2         = 0.0;
    double sum_w3         = 0.0;
    double sum_w4         = 0.0;
    double sum_approx_dot = 0.0;
    int    oom_flag       = 0;

#ifdef _OPENMP
#pragma omp parallel reduction(+:sum_row_l1, sum_row_l1_sq, sum_w1, sum_w2, sum_w3, sum_w4, sum_approx_dot)
#endif
    {
        float  * row_f32  = (float *)malloc((size_t)K * sizeof(float));
        float  * rot_tmp  = cfg.use_hadamard ? (float *)malloc((size_t)K * sizeof(float)) : NULL;
        double * local_we = (double *)calloc((size_t)n_words, sizeof(double));
        if (!row_f32 || (cfg.use_hadamard && !rot_tmp) || !local_we) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
            oom_flag = 1;
        } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int32_t orig_row = 0; orig_row < V; ++orig_row) {
                const uint8_t * src = popsieve_row_ptr(W, orig_row);
                popsieve_dequant_row(src, W->dtype, K, row_f32);
                if (cfg.use_hadamard) {
                    for (int32_t j = 0; j < K; ++j) {
                        if (!isfinite(row_f32[j])) row_f32[j] = 0.0f;
                    }
                    popsieve_hadamard_row(row_f32, row_f32, rot_tmp, K, h_block, h_two_round, h_d1, h_perm, h_d2);
                }

                int32_t local = orig_row / n_waves;
                int32_t wave  = orig_row % n_waves;
                size_t  slot  = (size_t)wave * (size_t)Rw + (size_t)local;

                double row_abs_sum = 0.0;
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t j0 = w * 32;
                    int32_t j1 = j0 + 32;
                    if (j1 > K) j1 = K;
                    uint32_t s_word = 0u;
                    double   we     = 0.0;
                    for (int32_t j = j0; j < j1; ++j) {
                        float val = row_f32[j];
                        if (!isfinite(val)) val = 0.0f;
                        if (val >= 0.0f) {
                            s_word |= (1u << (uint32_t)(j - j0));
                        }
                        double dv  = (double)val;
                        double av  = fabs(dv);
                        double dv2 = dv * dv;
                        row_abs_sum += av;
                        we          += dv2;
                        sum_w1      += dv;
                        sum_w2      += dv2;
                        sum_w3      += dv2 * dv;
                        sum_w4      += dv2 * dv2;
                    }
                    sign_table[(size_t)w * (size_t)V_pad + slot] = s_word;
                    local_we[w] += we;
                }

                double mean_abs = row_abs_sum / (double)K;
                sum_row_l1    += mean_abs;
                sum_row_l1_sq += mean_abs * mean_abs;

                if (cfg.weight_bits == 1) {
                    float alpha_v = (float)mean_abs;
                    sign_table[(size_t)n_words * (size_t)V_pad + slot] = popsieve_f32_to_u32(alpha_v);
                    sum_approx_dot += (double)alpha_v * row_abs_sum;
                } else {
                    float    tau_v  = cfg.two_bit_tau_ratio * (float)mean_abs;
                    uint32_t hi_cnt = 0u;
                    double   hi_abs_sum = 0.0;
                    for (int32_t w = 0; w < n_words; ++w) {
                        int32_t j0 = w * 32;
                        int32_t j1 = j0 + 32;
                        if (j1 > K) j1 = K;
                        uint32_t h_word = 0u;
                        for (int32_t j = j0; j < j1; ++j) {
                            float val = row_f32[j];
                            if (isfinite(val) && fabsf(val) > tau_v) {
                                h_word |= (1u << (uint32_t)(j - j0));
                                hi_cnt++;
                                hi_abs_sum += fabs((double)val);
                            }
                        }
                        mag_table[(size_t)w * (size_t)V_pad + slot] = h_word;
                    }
                    float beta_v = (float)(row_abs_sum / (double)((int64_t)K + 2 * (int64_t)hi_cnt));
                    sign_table[(size_t)n_words * (size_t)V_pad + slot] = popsieve_f32_to_u32(beta_v);
                    mag_table [(size_t)n_words * (size_t)V_pad + slot] = hi_cnt;
                    sum_approx_dot += (double)beta_v * (row_abs_sum + 2.0 * hi_abs_sum);
                }
            }

#ifdef _OPENMP
#pragma omp critical
#endif
            {
                for (int32_t w = 0; w < n_words; ++w) {
                    global_word_e[w] += local_we[w];
                }
            }
        }
        free(row_f32);
        free(rot_tmp);
        free(local_we);
    }

    if (oom_flag) {
        free(h_d1); free(h_perm); free(h_d2);
        free(sign_table);
        free(mag_table);
        free(word_w_energy);
        free(static_word_order);
        free(global_word_e);
        return POPSIEVE_ERR_OOM;
    }

    /* Normalize word energies & compute descending static order */
    double total_we = 0.0;
    for (int32_t w = 0; w < n_words; ++w) total_we += global_word_e[w];
    double avg_we = (total_we > 0.0 && isfinite(total_we)) ? (total_we / (double)n_words) : 1.0;

    popsieve_word_score * ws = (popsieve_word_score *)malloc((size_t)n_words * sizeof(popsieve_word_score));
    if (!ws) {
        free(h_d1); free(h_perm); free(h_d2);
        free(sign_table);
        free(mag_table);
        free(word_w_energy);
        free(static_word_order);
        free(global_word_e);
        return POPSIEVE_ERR_OOM;
    }
    for (int32_t w = 0; w < n_words; ++w) {
        float norm_e = (total_we > 0.0 && isfinite(total_we)) ? (float)(global_word_e[w] / avg_we) : 1.0f;
        word_w_energy[w] = norm_e;
        ws[w].word       = w;
        ws[w].energy     = norm_e;
    }
    qsort(ws, (size_t)n_words, sizeof(popsieve_word_score), popsieve_cmp_word_score_desc);
    for (int32_t i = 0; i < n_words; ++i) {
        static_word_order[i] = ws[i].word;
    }
    free(ws);
    free(global_word_e);

    /* Diagnostics: row norm CV and exact central excess kurtosis */
    double mean_l1 = sum_row_l1 / (double)V;
    double var_l1  = (sum_row_l1_sq / (double)V) - mean_l1 * mean_l1;
    if (var_l1 < 0.0) var_l1 = 0.0;
    float row_norm_cv = (mean_l1 > 1e-12) ? (float)(sqrt(var_l1) / mean_l1) : 0.0f;

    double total_elems = (double)V * (double)K;
    double mu = sum_w1 / total_elems;
    double e2 = sum_w2 / total_elems;
    double e3 = sum_w3 / total_elems;
    double e4 = sum_w4 / total_elems;
    double m2 = e2 - mu * mu;
    double m4 = e4 - 4.0 * mu * e3 + 6.0 * mu * mu * e2 - 3.0 * mu * mu * mu * mu;
    float kurtosis = (m2 > 1e-12 * e2 && m2 > 1e-18) ? (float)(m4 / (m2 * m2) - 3.0) : 0.0f;

    out_index->V                 = V;
    out_index->V_limit           = cfg.v_limit;
    out_index->V_pad             = V_pad;
    out_index->K                 = K;
    out_index->n_words           = n_words;
    out_index->n_waves           = n_waves;
    out_index->tile_rows         = Rw;
    out_index->weight_bits       = cfg.weight_bits;
    out_index->index_bytes       = table_elems * sizeof(uint32_t) * (size_t)(cfg.weight_bits == 2 ? 2 : 1);
    out_index->sign_table         = sign_table;
    out_index->mag_table          = mag_table;
    out_index->word_w_energy      = word_w_energy;
    out_index->static_word_order  = static_word_order;
    out_index->use_hadamard       = cfg.use_hadamard;
    out_index->hadamard_block     = h_block;
    out_index->hadamard_two_round = h_two_round;
    out_index->hadamard_seed      = h_seed;
    out_index->hadamard_d1        = h_d1;
    out_index->hadamard_perm      = h_perm;
    out_index->hadamard_d2        = h_d2;
    out_index->row_norm_mean      = (float)mean_l1;
    out_index->row_norm_cv        = row_norm_cv;
    out_index->weight_kurtosis    = kurtosis;
    out_index->score_gain         = (sum_approx_dot > 1e-30 && isfinite(sum_w2 / sum_approx_dot))
                                    ? (float)(sum_w2 / sum_approx_dot) : 1.0f;

    return POPSIEVE_OK;
}

void popsieve_free_index(popsieve_index * index) {
    if (!index) return;
    free(index->sign_table);
    free(index->mag_table);
    free(index->word_w_energy);
    free(index->static_word_order);
    free(index->hadamard_d1);
    free(index->hadamard_perm);
    free(index->hadamard_d2);
    memset(index, 0, sizeof(*index));
}

static popsieve_status popsieve_validate_hadamard_index(const popsieve_index * index) {
    if (!index || index->K <= 0) return POPSIEVE_ERR_INVALID_ARG;
    if (index->use_hadamard != 0 && index->use_hadamard != 1) return POPSIEVE_ERR_INVALID_ARG;
    if (!index->use_hadamard) return POPSIEVE_OK;

    const int32_t K = index->K;
    if (!index->hadamard_d1 || index->hadamard_block < 2 ||
        !popsieve_is_pow2(index->hadamard_block) || (K % index->hadamard_block) != 0) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    int32_t expected_two = (index->hadamard_block < K) ? 1 : 0;
    if (index->hadamard_two_round != expected_two) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (index->hadamard_two_round) {
        if (!index->hadamard_perm || !index->hadamard_d2) {
            return POPSIEVE_ERR_INVALID_ARG;
        }
        for (int32_t j = 0; j < K; ++j) {
            int32_t pj = index->hadamard_perm[j];
            if (pj < 0 || pj >= K) return POPSIEVE_ERR_INVALID_ARG;
        }
    }
    return POPSIEVE_OK;
}

popsieve_status popsieve_hadamard_apply(
    const popsieve_index * index,
    const float          * in_vec,
    float                * out_vec,
    int32_t                n_rows) {
    if (!index || !in_vec || !out_vec || n_rows <= 0 || index->K <= 0) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    const int32_t K = index->K;
    const size_t row_bytes = (size_t)K * sizeof(float);
    if ((size_t)n_rows > SIZE_MAX / row_bytes) {
        return POPSIEVE_ERR_SHAPE;
    }
    const size_t total_bytes = (size_t)n_rows * row_bytes;
    {
        uintptr_t a0 = (uintptr_t)in_vec;
        uintptr_t b0 = (uintptr_t)out_vec;
        if (a0 != b0) {
            uintptr_t a1 = a0 + total_bytes;
            uintptr_t b1 = b0 + total_bytes;
            if (a0 < b1 && b0 < a1) return POPSIEVE_ERR_INVALID_ARG;
        }
    }
    popsieve_status vst = popsieve_validate_hadamard_index(index);
    if (vst != POPSIEVE_OK) return vst;

    if (!index->use_hadamard) {
        if (in_vec != out_vec) {
            memcpy(out_vec, in_vec, total_bytes);
        }
        return POPSIEVE_OK;
    }

    int oom_flag = 0;
#ifdef _OPENMP
#pragma omp parallel if (n_rows >= 4)
#endif
    {
        float * tmp = index->hadamard_two_round ? (float *)malloc((size_t)K * sizeof(float)) : NULL;
        if (index->hadamard_two_round && !tmp) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
            oom_flag = 1;
        } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int32_t r = 0; r < n_rows; ++r) {
                popsieve_hadamard_row(
                    in_vec  + (size_t)r * (size_t)K,
                    out_vec + (size_t)r * (size_t)K,
                    tmp,
                    K, index->hadamard_block, index->hadamard_two_round,
                    index->hadamard_d1, index->hadamard_perm, index->hadamard_d2);
            }
        }
        free(tmp);
    }
    return oom_flag ? POPSIEVE_ERR_OOM : POPSIEVE_OK;
}

popsieve_status popsieve_permute_bias(
    const popsieve_index * index,
    const float        * bias,
    float              * out_bias_perm) {
    if (!index || !index->sign_table || !bias || !out_bias_perm) return POPSIEVE_ERR_INVALID_ARG;
    if (index->V <= 0 || index->V_pad <= 0 || index->n_waves <= 0 || index->tile_rows <= 0) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    for (int32_t s = 0; s < index->V_pad; ++s) {
        out_bias_perm[s] = 0.0f;
    }
    for (int32_t orig_row = 0; orig_row < index->V; ++orig_row) {
        int32_t local = orig_row / index->n_waves;
        int32_t wave  = orig_row % index->n_waves;
        int32_t slot  = wave * index->tile_rows + local;
        out_bias_perm[slot] = bias[orig_row];
    }
    return POPSIEVE_OK;
}

/* Helper: quantize one activation row x[0..K-1] into b pre-inverted bitplanes.
 * Computed in double precision for RMS/energy normalization to avoid overflow/NaN on large/non-finite inputs.
 */
static void popsieve_quantize_act_row(
    const float * x,
    int32_t       K,
    int32_t       n_words,
    int32_t       act_bits,
    float         clip_sigma,
    uint32_t    * out_x_inv,       /* [act_bits * n_words] */
    float       * out_delta_x,
    float       * out_word_norm_e) { /* optional [n_words] normalized word L2 energy */
    double sum_sq = 0.0;
    int has_nonfinite = 0;

    for (int32_t j = 0; j < K; ++j) {
        if (!isfinite(x[j])) {
            has_nonfinite = 1;
            break;
        }
    }

    if (has_nonfinite) {
        *out_delta_x = 0.0f;
        for (int32_t i = 0; i < act_bits * n_words; ++i) out_x_inv[i] = 0xFFFFFFFFu;
        if (out_word_norm_e) {
            for (int32_t w = 0; w < n_words; ++w) out_word_norm_e[w] = 0.0f;
        }
        return;
    }

    /* Scale by max_abs before squaring to prevent double overflow even near FLT_MAX */
    double max_abs = 0.0;
    for (int32_t j = 0; j < K; ++j) {
        double a = fabs((double)x[j]);
        if (a > max_abs) max_abs = a;
    }

    uint32_t levels = 1u << (uint32_t)act_bits;
    if (!(max_abs > 0.0)) {
        *out_delta_x = 0.0f;
        for (int32_t i = 0; i < act_bits * n_words; ++i) out_x_inv[i] = 0xFFFFFFFFu;
        if (out_word_norm_e) {
            for (int32_t w = 0; w < n_words; ++w) out_word_norm_e[w] = 0.0f;
        }
        return;
    }

    double inv_max = 1.0 / max_abs;
    for (int32_t w = 0; w < n_words; ++w) {
        int32_t j0 = w * 32;
        int32_t j1 = j0 + 32;
        if (j1 > K) j1 = K;
        double we = 0.0;
        for (int32_t j = j0; j < j1; ++j) {
            double v = (double)x[j] * inv_max;
            we += v * v;
        }
        sum_sq += we;
        if (out_word_norm_e) {
            /* Temporarily store scaled word energy; normalized right below */
            out_word_norm_e[w] = (float)we;
        }
    }

    if (out_word_norm_e) {
        double inv_tot = (sum_sq > 0.0) ? (1.0 / sum_sq) : 0.0;
        for (int32_t w = 0; w < n_words; ++w) {
            out_word_norm_e[w] = (float)((double)out_word_norm_e[w] * inv_tot);
        }
    }

    double rms_d = max_abs * sqrt(sum_sq / (double)K);
    double c_d   = (double)clip_sigma * rms_d;
    if (!(c_d > 0.0) || !isfinite(c_d)) {
        *out_delta_x = 0.0f;
        for (int32_t i = 0; i < act_bits * n_words; ++i) out_x_inv[i] = 0xFFFFFFFFu;
        return;
    }

    double delta_d = c_d / (double)levels;
    *out_delta_x = isfinite((float)delta_d) ? (float)delta_d : FLT_MAX;

    for (int32_t w = 0; w < n_words; ++w) {
        int32_t j0 = w * 32;
        int32_t j1 = j0 + 32;
        if (j1 > K) j1 = K;
        uint32_t planes[4] = {0u, 0u, 0u, 0u};
        for (int32_t j = j0; j < j1; ++j) {
            double v = (double)x[j];
            if (v >  c_d) v =  c_d;
            if (v < -c_d) v = -c_d;
            double scaled = ((v / c_d) + 1.0) * 0.5 * (double)levels;
            int32_t u = (int32_t)floor(scaled);
            if (u < 0) u = 0;
            if (u >= (int32_t)levels) u = (int32_t)levels - 1;
            uint32_t bit = 1u << (uint32_t)(j - j0);
            for (int32_t p = 0; p < act_bits; ++p) {
                if ((u >> p) & 1) {
                    planes[p] |= bit;
                }
            }
        }
        for (int32_t p = 0; p < act_bits; ++p) {
            out_x_inv[(size_t)p * (size_t)n_words + (size_t)w] = ~planes[p];
        }
    }
}

/* Helper: select active words for a micro-batch [n0, n0 + n_chunk) */
static int32_t popsieve_select_active_words(
    const popsieve_index            * index,
    const popsieve_shortlist_params * params,
    const float                   * chunk_word_e, /* [n_chunk * n_words] */
    int32_t                         n_chunk,
    int32_t                       * out_active_words) {
    const int32_t n_words = index->n_words;
    if (params->energy_mode == POPSIEVE_ENERGY_FULL ||
        params->max_words <= 0 ||
        params->max_words >= n_words) {
        for (int32_t w = 0; w < n_words; ++w) out_active_words[w] = w;
        return n_words;
    }

    const int32_t n_active = params->max_words;
    if (params->energy_mode == POPSIEVE_ENERGY_STATIC_W) {
        memcpy(out_active_words, index->static_word_order, (size_t)n_active * sizeof(int32_t));
        qsort(out_active_words, (size_t)n_active, sizeof(int32_t), popsieve_cmp_i32_asc);
        return n_active;
    }

    popsieve_word_score * ws = (popsieve_word_score *)malloc((size_t)n_words * sizeof(popsieve_word_score));
    if (!ws) {
        for (int32_t w = 0; w < n_words; ++w) out_active_words[w] = w;
        return n_words;
    }
    for (int32_t w = 0; w < n_words; ++w) {
        float e = 0.0f;
        for (int32_t c = 0; c < n_chunk; ++c) {
            e += chunk_word_e[(size_t)c * (size_t)n_words + (size_t)w];
        }
        if (params->energy_mode == POPSIEVE_ENERGY_HYBRID) {
            e *= index->word_w_energy[w];
        }
        ws[w].word   = w;
        ws[w].energy = e;
    }
    qsort(ws, (size_t)n_words, sizeof(popsieve_word_score), popsieve_cmp_word_score_desc);
    for (int32_t i = 0; i < n_active; ++i) {
        out_active_words[i] = ws[i].word;
    }
    free(ws);
    qsort(out_active_words, (size_t)n_active, sizeof(int32_t), popsieve_cmp_i32_asc);
    return n_active;
}

/* Core scoring kernel for one slot across active words */
static inline float popsieve_score_slot(
    const popsieve_index * index,
    size_t               slot,
    const uint32_t     * x_inv,       /* [act_bits * n_words] */
    float                delta_x,
    int32_t              act_bits,
    const int32_t      * active_words,
    int32_t              n_active,
    int32_t              k_eff,
    uint32_t             last_word_mask) {
    const int32_t    n_words    = index->n_words;
    const size_t     V_pad      = (size_t)index->V_pad;
    const uint32_t * sign_table = index->sign_table;
    const int32_t    last_w     = n_words - 1;
    const int32_t    center_mul = (1 << act_bits) - 1;

    float scale = popsieve_u32_to_f32(sign_table[(size_t)n_words * V_pad + slot]);
    if (delta_x == 0.0f || scale == 0.0f) return 0.0f;

    if (index->weight_bits == 1) {
        int32_t p_sum[4] = {0, 0, 0, 0};
        for (int32_t ai = 0; ai < n_active; ++ai) {
            int32_t  w    = active_words[ai];
            uint32_t sw   = sign_table[(size_t)w * V_pad + slot];
            uint32_t mask = (w == last_w) ? last_word_mask : 0xFFFFFFFFu;
            for (int32_t p = 0; p < act_bits; ++p) {
                uint32_t xw = x_inv[(size_t)p * (size_t)n_words + (size_t)w];
                p_sum[p] += (int32_t)popsieve_popcnt32((sw ^ xw) & mask);
            }
        }
        int32_t weighted = 0;
        for (int32_t p = 0; p < act_bits; ++p) {
            weighted += p_sum[p] << p;
        }
        int32_t acc = 2 * weighted - center_mul * k_eff;
        return scale * delta_x * (float)acc;
    } else {
        const uint32_t * mag_table = index->mag_table;
        int32_t p_sum[4]  = {0, 0, 0, 0};
        int32_t active_hi = 0;
        for (int32_t ai = 0; ai < n_active; ++ai) {
            int32_t  w    = active_words[ai];
            uint32_t sw   = sign_table[(size_t)w * V_pad + slot];
            uint32_t hw   = mag_table [(size_t)w * V_pad + slot];
            uint32_t mask = (w == last_w) ? last_word_mask : 0xFFFFFFFFu;
            hw &= mask;
            active_hi += (int32_t)popsieve_popcnt32(hw);
            for (int32_t p = 0; p < act_bits; ++p) {
                uint32_t xw = x_inv[(size_t)p * (size_t)n_words + (size_t)w];
                uint32_t a  = (sw ^ xw) & mask;
                p_sum[p] += (int32_t)popsieve_popcnt32(a) + 2 * (int32_t)popsieve_popcnt32(a & hw);
            }
        }
        int32_t weighted = 0;
        for (int32_t p = 0; p < act_bits; ++p) {
            weighted += p_sum[p] << p;
        }
        int32_t acc = 2 * weighted - center_mul * (k_eff + 2 * active_hi);
        return scale * delta_x * (float)acc;
    }
}

static popsieve_status popsieve_normalize_params(
    const popsieve_index            * index,
    const popsieve_shortlist_params * params_in,
    popsieve_shortlist_params       * out) {
    popsieve_shortlist_params p = params_in ? *params_in : popsieve_default_shortlist_params();
    if (p.act_bits    == 0) p.act_bits    = 3;
    if (p.r_per_wave  == 0) p.r_per_wave  = 2;
    if (p.micro_batch <= 0) p.micro_batch = 8;
    if (!isfinite(p.clip_sigma)) return POPSIEVE_ERR_INVALID_ARG;
    if (!(p.clip_sigma > 0.0f)) {
        p.clip_sigma = popsieve_default_clip_sigma(index, p.act_bits);
    }

    if (p.act_bits < 1 || p.act_bits > 4) return POPSIEVE_ERR_INVALID_ARG;
    if (p.r_per_wave < 1 || p.r_per_wave > 16 || p.r_per_wave > index->tile_rows) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (p.max_words < 0) return POPSIEVE_ERR_INVALID_ARG;
    if (p.energy_mode < POPSIEVE_ENERGY_FULL || p.energy_mode > POPSIEVE_ENERGY_HYBRID) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    *out = p;
    return POPSIEVE_OK;
}

/* 2. Stage 1: Bit-sliced shortlist */

popsieve_status popsieve_shortlist(
    const popsieve_index            * index,
    const popsieve_tensor           * X,
    const popsieve_shortlist_params * params_in,
    popsieve_tensor                 * out_ids,
    void                          * stream) {
    (void)stream;
    if (!index || !index->sign_table || !X || !X->data || !out_ids || !out_ids->data) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (!popsieve_is_act_dtype(X->dtype) || out_ids->dtype != POPSIEVE_DTYPE_I32) {
        return POPSIEVE_ERR_UNSUPPORTED;
    }
    if (!popsieve_valid_tensor_stride(X) || !popsieve_valid_tensor_stride(out_ids)) {
        return POPSIEVE_ERR_SHAPE;
    }

    popsieve_shortlist_params params;
    popsieve_status st = popsieve_normalize_params(index, params_in, &params);
    if (st != POPSIEVE_OK) return st;

    if (X->cols != index->K) return POPSIEVE_ERR_SHAPE;

    const int32_t N       = X->rows;
    const int32_t K       = index->K;
    const int32_t n_words = index->n_words;
    const int32_t n_waves = index->n_waves;
    const int32_t Rw      = index->tile_rows;
    const int32_t r       = params.r_per_wave;
    if ((int64_t)r * (int64_t)n_waves > INT32_MAX) return POPSIEVE_ERR_SHAPE;
    const int32_t M       = r * n_waves;

    if (out_ids->rows != N || out_ids->cols != M) return POPSIEVE_ERR_SHAPE;

    const int32_t  tail_bits      = K % 32;
    const uint32_t last_word_mask = (tail_bits == 0) ? 0xFFFFFFFFu : ((1u << (uint32_t)tail_bits) - 1u);

    {
        popsieve_status hv = popsieve_validate_hadamard_index(index);
        if (hv != POPSIEVE_OK) return hv;
    }

    const int32_t chunk_cap = (params.micro_batch < N) ? params.micro_batch : N;
    float    * x_buf        = (float *)malloc((size_t)K * sizeof(float));
    float    * rot_tmp      = (index->use_hadamard && index->hadamard_two_round)
                              ? (float *)malloc((size_t)K * sizeof(float)) : NULL;
    uint32_t * chunk_x_inv  = (uint32_t *)malloc((size_t)chunk_cap * (size_t)params.act_bits * (size_t)n_words * sizeof(uint32_t));
    float    * chunk_deltas = (float *)malloc((size_t)chunk_cap * sizeof(float));
    float    * chunk_we     = (float *)malloc((size_t)chunk_cap * (size_t)n_words * sizeof(float));
    int32_t  * active_words = (int32_t *)malloc((size_t)n_words * sizeof(int32_t));

    if (!x_buf || ((index->use_hadamard && index->hadamard_two_round) && !rot_tmp) ||
        !chunk_x_inv || !chunk_deltas || !chunk_we || !active_words) {
        free(x_buf); free(rot_tmp); free(chunk_x_inv); free(chunk_deltas); free(chunk_we); free(active_words);
        return POPSIEVE_ERR_OOM;
    }

    for (int32_t n0 = 0; n0 < N; n0 += chunk_cap) {
        int32_t n_chunk = N - n0;
        if (n_chunk > chunk_cap) n_chunk = chunk_cap;

        for (int32_t c = 0; c < n_chunk; ++c) {
            popsieve_dequant_row(popsieve_row_ptr(X, n0 + c), X->dtype, K, x_buf);
            if (index->use_hadamard) {
                popsieve_hadamard_row(
                    x_buf, x_buf, rot_tmp,
                    K, index->hadamard_block, index->hadamard_two_round,
                    index->hadamard_d1, index->hadamard_perm, index->hadamard_d2);
            }
            popsieve_quantize_act_row(
                x_buf, K, n_words, params.act_bits, params.clip_sigma,
                chunk_x_inv + (size_t)c * (size_t)params.act_bits * (size_t)n_words,
                &chunk_deltas[c],
                chunk_we + (size_t)c * (size_t)n_words);
        }

        int32_t n_active = popsieve_select_active_words(index, &params, chunk_we, n_chunk, active_words);
        int32_t k_eff = n_active * 32;
        if (tail_bits != 0) {
            for (int32_t ai = 0; ai < n_active; ++ai) {
                if (active_words[ai] == n_words - 1) {
                    k_eff -= (32 - tail_bits);
                    break;
                }
            }
        }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int32_t wave = 0; wave < n_waves; ++wave) {
            for (int32_t c = 0; c < n_chunk; ++c) {
                float   best_s[16];
                int32_t best_id[16];
                for (int32_t i = 0; i < r; ++i) {
                    best_s[i]  = -INFINITY;
                    best_id[i] = -1;
                }

                const uint32_t * x_inv   = chunk_x_inv + (size_t)c * (size_t)params.act_bits * (size_t)n_words;
                const float      delta_x = chunk_deltas[c];

                for (int32_t local = 0; local < Rw; ++local) {
                    int32_t orig_row = local * n_waves + wave;
                    if (orig_row >= index->V_limit) continue;
                    size_t slot = (size_t)wave * (size_t)Rw + (size_t)local;
                    float score = popsieve_score_slot(
                        index, slot, x_inv, delta_x, params.act_bits,
                        active_words, n_active, k_eff, last_word_mask);
                    popsieve_topk_insert(best_s, best_id, r, score, orig_row);
                }

                uint8_t * out_row = popsieve_row_ptr_mut(out_ids, n0 + c);
                for (int32_t i = 0; i < r; ++i) {
                    int32_t id = best_id[i];
                    memcpy(out_row + (size_t)(wave * r + i) * sizeof(int32_t), &id, sizeof(id));
                }
            }
        }
    }

    free(x_buf);
    free(rot_tmp);
    free(chunk_x_inv);
    free(chunk_deltas);
    free(chunk_we);
    free(active_words);
    return POPSIEVE_OK;
}

/* 2b. Calibrated approximate base logits (all words active, wave-interleaved order) */

popsieve_status popsieve_base_approx(
    const popsieve_index  * index,
    const popsieve_tensor * X,
    int32_t               act_bits,
    float                 clip_sigma,
    popsieve_tensor       * out_base,
    void                * stream) {
    (void)stream;
    if (!index || !index->sign_table || !X || !X->data || !out_base || !out_base->data) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (!popsieve_is_act_dtype(X->dtype)) return POPSIEVE_ERR_UNSUPPORTED;
    if (out_base->dtype != POPSIEVE_DTYPE_F16 && out_base->dtype != POPSIEVE_DTYPE_F32) {
        return POPSIEVE_ERR_UNSUPPORTED;
    }
    if (!popsieve_valid_tensor_stride(X) || !popsieve_valid_tensor_stride(out_base)) {
        return POPSIEVE_ERR_SHAPE;
    }

    if (act_bits == 0) act_bits = 3;
    if (!isfinite(clip_sigma)) return POPSIEVE_ERR_INVALID_ARG;
    if (!(clip_sigma > 0.0f)) {
        clip_sigma = popsieve_default_clip_sigma(index, act_bits);
    }
    if (act_bits < 1 || act_bits > 4) return POPSIEVE_ERR_INVALID_ARG;
    if (X->cols != index->K) return POPSIEVE_ERR_SHAPE;
    if (out_base->rows != X->rows || out_base->cols != index->V_pad) return POPSIEVE_ERR_SHAPE;

    const int32_t  N              = X->rows;
    const int32_t  K              = index->K;
    const int32_t  n_words        = index->n_words;
    const int32_t  V_pad          = index->V_pad;
    const int32_t  tail_bits      = K % 32;
    const uint32_t last_word_mask = (tail_bits == 0) ? 0xFFFFFFFFu : ((1u << (uint32_t)tail_bits) - 1u);

    {
        popsieve_status hv = popsieve_validate_hadamard_index(index);
        if (hv != POPSIEVE_OK) return hv;
    }

    float    * x_buf        = (float *)malloc((size_t)K * sizeof(float));
    float    * rot_tmp      = (index->use_hadamard && index->hadamard_two_round)
                              ? (float *)malloc((size_t)K * sizeof(float)) : NULL;
    uint32_t * x_inv        = (uint32_t *)malloc((size_t)act_bits * (size_t)n_words * sizeof(uint32_t));
    int32_t  * active_words = (int32_t *)malloc((size_t)n_words * sizeof(int32_t));
    if (!x_buf || ((index->use_hadamard && index->hadamard_two_round) && !rot_tmp) || !x_inv || !active_words) {
        free(x_buf); free(rot_tmp); free(x_inv); free(active_words);
        return POPSIEVE_ERR_OOM;
    }
    for (int32_t w = 0; w < n_words; ++w) active_words[w] = w;

    for (int32_t n = 0; n < N; ++n) {
        float delta_x = 0.0f;
        popsieve_dequant_row(popsieve_row_ptr(X, n), X->dtype, K, x_buf);
        if (index->use_hadamard) {
            popsieve_hadamard_row(
                x_buf, x_buf, rot_tmp,
                K, index->hadamard_block, index->hadamard_two_round,
                index->hadamard_d1, index->hadamard_perm, index->hadamard_d2);
        }
        popsieve_quantize_act_row(x_buf, K, n_words, act_bits, clip_sigma, x_inv, &delta_x, NULL);

        uint8_t * dst_row = popsieve_row_ptr_mut(out_base, n);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int32_t slot = 0; slot < V_pad; ++slot) {
            int32_t wave     = slot / index->tile_rows;
            int32_t local    = slot % index->tile_rows;
            int32_t orig_row = local * index->n_waves + wave;
            float   z        = 0.0f;
            if (orig_row < index->V_limit) {
                z = popsieve_score_slot(
                    index, (size_t)slot, x_inv, delta_x, act_bits,
                    active_words, n_words, K, last_word_mask);
            }
            if (out_base->dtype == POPSIEVE_DTYPE_F32) {
                popsieve_write_f32_unaligned(dst_row + (size_t)slot * sizeof(float), z);
            } else {
                popsieve_write_u16_le(dst_row + (size_t)slot * sizeof(uint16_t), popsieve_fp32_to_fp16(z));
            }
        }
    }

    free(x_buf);
    free(rot_tmp);
    free(x_inv);
    free(active_words);
    return POPSIEVE_OK;
}

/* 4. Joint additive head shortlist */

static popsieve_status popsieve_joint_shortlist_impl(
    const popsieve_tensor           * approx_base,
    float                             base_gain,
    const popsieve_index            * delta_index,
    float                             delta_gain,
    const popsieve_tensor           * H,
    const float                   * bias_perm,
    const popsieve_shortlist_params * params_in,
    popsieve_tensor                 * out_ids,
    void                          * stream) {
    (void)stream;
    if (!approx_base || !approx_base->data || !delta_index || !delta_index->sign_table ||
        !H || !H->data || !out_ids || !out_ids->data) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (approx_base->dtype != POPSIEVE_DTYPE_F16 && approx_base->dtype != POPSIEVE_DTYPE_F32) {
        return POPSIEVE_ERR_UNSUPPORTED;
    }
    if (!popsieve_is_act_dtype(H->dtype) || out_ids->dtype != POPSIEVE_DTYPE_I32) {
        return POPSIEVE_ERR_UNSUPPORTED;
    }
    if (!popsieve_valid_tensor_stride(approx_base) ||
        !popsieve_valid_tensor_stride(H) ||
        !popsieve_valid_tensor_stride(out_ids)) {
        return POPSIEVE_ERR_SHAPE;
    }

    popsieve_shortlist_params params;
    popsieve_status st = popsieve_normalize_params(delta_index, params_in, &params);
    if (st != POPSIEVE_OK) return st;

    const int32_t N       = H->rows;
    const int32_t R       = delta_index->K;
    const int32_t n_words = delta_index->n_words;
    const int32_t n_waves = delta_index->n_waves;
    const int32_t Rw      = delta_index->tile_rows;
    const int32_t r       = params.r_per_wave;
    if ((int64_t)r * (int64_t)n_waves > INT32_MAX) return POPSIEVE_ERR_SHAPE;
    const int32_t M       = r * n_waves;

    if (H->cols != R) return POPSIEVE_ERR_SHAPE;
    if (approx_base->rows != N || approx_base->cols != delta_index->V_pad) return POPSIEVE_ERR_SHAPE;
    if (out_ids->rows != N || out_ids->cols != M) return POPSIEVE_ERR_SHAPE;

    const int32_t  tail_bits      = R % 32;
    const uint32_t last_word_mask = (tail_bits == 0) ? 0xFFFFFFFFu : ((1u << (uint32_t)tail_bits) - 1u);

    {
        popsieve_status hv = popsieve_validate_hadamard_index(delta_index);
        if (hv != POPSIEVE_OK) return hv;
    }

    const int32_t chunk_cap = (params.micro_batch < N) ? params.micro_batch : N;
    float    * h_buf        = (float *)malloc((size_t)R * sizeof(float));
    uint32_t * chunk_h_inv  = (uint32_t *)malloc((size_t)chunk_cap * (size_t)params.act_bits * (size_t)n_words * sizeof(uint32_t));
    float    * rot_tmp      = (delta_index->use_hadamard && delta_index->hadamard_two_round)
                              ? (float *)malloc((size_t)R * sizeof(float)) : NULL;
    float    * chunk_deltas = (float *)malloc((size_t)chunk_cap * sizeof(float));
    float    * chunk_we     = (float *)malloc((size_t)chunk_cap * (size_t)n_words * sizeof(float));
    int32_t  * active_words = (int32_t *)malloc((size_t)n_words * sizeof(int32_t));

    if (!h_buf || ((delta_index->use_hadamard && delta_index->hadamard_two_round) && !rot_tmp) ||
        !chunk_h_inv || !chunk_deltas || !chunk_we || !active_words) {
        free(h_buf); free(rot_tmp); free(chunk_h_inv); free(chunk_deltas); free(chunk_we); free(active_words);
        return POPSIEVE_ERR_OOM;
    }

    for (int32_t n0 = 0; n0 < N; n0 += chunk_cap) {
        int32_t n_chunk = N - n0;
        if (n_chunk > chunk_cap) n_chunk = chunk_cap;

        for (int32_t c = 0; c < n_chunk; ++c) {
            popsieve_dequant_row(popsieve_row_ptr(H, n0 + c), H->dtype, R, h_buf);
            if (delta_index->use_hadamard) {
                popsieve_hadamard_row(
                    h_buf, h_buf, rot_tmp,
                    R, delta_index->hadamard_block, delta_index->hadamard_two_round,
                    delta_index->hadamard_d1, delta_index->hadamard_perm, delta_index->hadamard_d2);
            }
            popsieve_quantize_act_row(
                h_buf, R, n_words, params.act_bits, params.clip_sigma,
                chunk_h_inv + (size_t)c * (size_t)params.act_bits * (size_t)n_words,
                &chunk_deltas[c],
                chunk_we + (size_t)c * (size_t)n_words);
        }

        int32_t n_active = popsieve_select_active_words(delta_index, &params, chunk_we, n_chunk, active_words);
        int32_t k_eff = n_active * 32;
        if (tail_bits != 0) {
            for (int32_t ai = 0; ai < n_active; ++ai) {
                if (active_words[ai] == n_words - 1) {
                    k_eff -= (32 - tail_bits);
                    break;
                }
            }
        }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int32_t wave = 0; wave < n_waves; ++wave) {
            for (int32_t c = 0; c < n_chunk; ++c) {
                float   best_s[16];
                int32_t best_id[16];
                for (int32_t i = 0; i < r; ++i) {
                    best_s[i]  = -INFINITY;
                    best_id[i] = -1;
                }

                const uint32_t * h_inv    = chunk_h_inv + (size_t)c * (size_t)params.act_bits * (size_t)n_words;
                const float      delta_h  = chunk_deltas[c];
                const uint8_t  * base_row = popsieve_row_ptr(approx_base, n0 + c);

                for (int32_t local = 0; local < Rw; ++local) {
                    int32_t orig_row = local * n_waves + wave;
                    if (orig_row >= delta_index->V_limit) continue;
                    size_t slot = (size_t)wave * (size_t)Rw + (size_t)local;

                    float base_z = (approx_base->dtype == POPSIEVE_DTYPE_F32)
                                   ? popsieve_read_f32_unaligned(base_row + slot * sizeof(float))
                                   : popsieve_fp16_to_fp32(popsieve_read_u16_le(base_row + slot * sizeof(uint16_t)));

                    float delta_z = popsieve_score_slot(
                        delta_index, slot, h_inv, delta_h, params.act_bits,
                        active_words, n_active, k_eff, last_word_mask);

                    float total_z = base_gain * base_z + delta_gain * delta_z + (bias_perm ? bias_perm[slot] : 0.0f);
                    popsieve_topk_insert(best_s, best_id, r, total_z, orig_row);
                }

                uint8_t * out_row = popsieve_row_ptr_mut(out_ids, n0 + c);
                for (int32_t i = 0; i < r; ++i) {
                    int32_t id = best_id[i];
                    memcpy(out_row + (size_t)(wave * r + i) * sizeof(int32_t), &id, sizeof(id));
                }
            }
        }
    }

    free(h_buf);
    free(rot_tmp);
    free(chunk_h_inv);
    free(chunk_deltas);
    free(chunk_we);
    free(active_words);
    return POPSIEVE_OK;
}

popsieve_status popsieve_joint_shortlist(
    const popsieve_tensor           * approx_base,
    const popsieve_index            * delta_index,
    const popsieve_tensor           * H,
    const float                   * bias_perm,
    const popsieve_shortlist_params * params,
    popsieve_tensor                 * out_ids,
    void                          * stream) {
    return popsieve_joint_shortlist_impl(
        approx_base, 1.0f, delta_index, 1.0f, H, bias_perm, params, out_ids, stream);
}

popsieve_status popsieve_joint_shortlist_calibrated(
    const popsieve_tensor           * approx_base,
    const popsieve_index            * base_index,
    const popsieve_index            * delta_index,
    const popsieve_tensor           * H,
    const float                   * bias_perm,
    const popsieve_shortlist_params * params,
    popsieve_tensor                 * out_ids,
    void                          * stream) {
    if (!base_index || !delta_index) return POPSIEVE_ERR_INVALID_ARG;
    if (base_index->V_pad != delta_index->V_pad ||
        base_index->tile_rows != delta_index->tile_rows ||
        base_index->V_limit != delta_index->V_limit) {
        return POPSIEVE_ERR_SHAPE;
    }
    float bg = (isfinite(base_index->score_gain)  && base_index->score_gain  > 0.0f) ? base_index->score_gain  : 1.0f;
    float dg = (isfinite(delta_index->score_gain) && delta_index->score_gain > 0.0f) ? delta_index->score_gain : 1.0f;
    return popsieve_joint_shortlist_impl(
        approx_base, bg, delta_index, dg, H, bias_perm, params, out_ids, stream);
}

/* 3. Stage 2: Exact gather-GEMV rerank + per-row top-k */

popsieve_status popsieve_gather_rerank(
    const popsieve_tensor * W,
    const popsieve_tensor * X,
    const popsieve_tensor * cand_ids,
    const int32_t       * row_k,
    int32_t               k_max,
    const popsieve_epilog * epilog,
    popsieve_tensor       * out_logits,
    popsieve_tensor       * out_ids,
    void                * stream) {
    (void)stream;
    if (!W || !W->data || !X || !X->data || !cand_ids || !cand_ids->data ||
        !out_logits || !out_logits->data || !out_ids || !out_ids->data) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (!popsieve_is_weight_dtype(W->dtype) || !popsieve_is_act_dtype(X->dtype) ||
        cand_ids->dtype != POPSIEVE_DTYPE_I32 ||
        out_logits->dtype != POPSIEVE_DTYPE_F32 || out_ids->dtype != POPSIEVE_DTYPE_I32) {
        return POPSIEVE_ERR_UNSUPPORTED;
    }
    if (!popsieve_valid_tensor_stride(W) || !popsieve_valid_tensor_stride(X) ||
        !popsieve_valid_tensor_stride(cand_ids) ||
        !popsieve_valid_tensor_stride(out_logits) || !popsieve_valid_tensor_stride(out_ids)) {
        return POPSIEVE_ERR_SHAPE;
    }
    if (k_max <= 0) return POPSIEVE_ERR_INVALID_ARG;

    const int32_t V = W->rows;
    const int32_t K = W->cols;
    const int32_t N = X->rows;
    const int32_t M = cand_ids->cols;

    if (X->cols != K || cand_ids->rows != N) return POPSIEVE_ERR_SHAPE;
    if (out_logits->rows != N || out_logits->cols != k_max) return POPSIEVE_ERR_SHAPE;
    if (out_ids->rows != N || out_ids->cols != k_max) return POPSIEVE_ERR_SHAPE;

    for (int32_t n = 0; n < N; ++n) {
        int32_t kn = row_k ? row_k[n] : k_max;
        if (kn < 1 || kn > k_max) return POPSIEVE_ERR_INVALID_ARG;
    }

    int oom_flag = 0;

    for (int32_t n = 0; n < N; ++n) {
        float   * x_f32       = (float *)malloc((size_t)K * sizeof(float));
        float   * cand_scores = (float *)malloc((size_t)M * sizeof(float));
        int32_t * cids_copy   = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        float   * row_ol      = (float *)malloc((size_t)k_max * sizeof(float));
        int32_t * row_oi      = (int32_t *)malloc((size_t)k_max * sizeof(int32_t));
        if (!x_f32 || !cand_scores || !cids_copy || !row_ol || !row_oi) {
            free(x_f32); free(cand_scores); free(cids_copy); free(row_ol); free(row_oi);
            return POPSIEVE_ERR_OOM;
        }
        popsieve_dequant_row(popsieve_row_ptr(X, n), X->dtype, K, x_f32);
        memcpy(cids_copy, popsieve_row_ptr(cand_ids, n), (size_t)M * sizeof(int32_t));

#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            float * scratch = (float *)malloc((size_t)K * sizeof(float));
            if (!scratch) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                oom_flag = 1;
            } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int32_t m = 0; m < M; ++m) {
                    int32_t id = cids_copy[m];
                    if (id < 0 || id >= V) {
                        cand_scores[m] = -INFINITY;
                    } else {
                        float z = popsieve_dot_row_f32(popsieve_row_ptr(W, id), W->dtype, K, x_f32, scratch);
                        cand_scores[m] = popsieve_apply_epilog(z, id, epilog);
                    }
                }
            }
            free(scratch);
        }

        if (oom_flag) {
            free(x_f32); free(cand_scores); free(cids_copy); free(row_ol); free(row_oi);
            return POPSIEVE_ERR_OOM;
        }

        int32_t kn = row_k ? row_k[n] : k_max;
        for (int32_t i = 0; i < k_max; ++i) {
            row_ol[i] = -INFINITY;
            row_oi[i] = -1;
        }
        for (int32_t m = 0; m < M; ++m) {
            int32_t id = cids_copy[m];
            if (id < 0 || id >= V) continue;
            popsieve_topk_insert(row_ol, row_oi, kn, cand_scores[m], id);
        }

        memcpy(popsieve_row_ptr_mut(out_logits, n), row_ol, (size_t)k_max * sizeof(float));
        memcpy(popsieve_row_ptr_mut(out_ids,    n), row_oi, (size_t)k_max * sizeof(int32_t));

        free(x_f32);
        free(cand_scores);
        free(cids_copy);
        free(row_ol);
        free(row_oi);
    }

    return POPSIEVE_OK;
}

/* 4b. Joint additive Stage-2 exact gather-GEMV rerank */

popsieve_status popsieve_joint_gather_rerank(
    const popsieve_tensor * W_base,
    const popsieve_tensor * X,
    const popsieve_tensor * W_delta,
    const popsieve_tensor * H,
    const popsieve_tensor * cand_ids,
    const int32_t       * row_k,
    int32_t               k_max,
    const popsieve_epilog * epilog,
    popsieve_tensor       * out_logits,
    popsieve_tensor       * out_ids,
    void                * stream) {
    (void)stream;
    if (!W_base || !W_base->data || !X || !X->data ||
        !W_delta || !W_delta->data || !H || !H->data ||
        !cand_ids || !cand_ids->data ||
        !out_logits || !out_logits->data || !out_ids || !out_ids->data) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (!popsieve_is_weight_dtype(W_base->dtype) || !popsieve_is_weight_dtype(W_delta->dtype) ||
        !popsieve_is_act_dtype(X->dtype) || !popsieve_is_act_dtype(H->dtype) ||
        cand_ids->dtype != POPSIEVE_DTYPE_I32 ||
        out_logits->dtype != POPSIEVE_DTYPE_F32 || out_ids->dtype != POPSIEVE_DTYPE_I32) {
        return POPSIEVE_ERR_UNSUPPORTED;
    }
    if (!popsieve_valid_tensor_stride(W_base) || !popsieve_valid_tensor_stride(W_delta) ||
        !popsieve_valid_tensor_stride(X) || !popsieve_valid_tensor_stride(H) ||
        !popsieve_valid_tensor_stride(cand_ids) ||
        !popsieve_valid_tensor_stride(out_logits) || !popsieve_valid_tensor_stride(out_ids)) {
        return POPSIEVE_ERR_SHAPE;
    }
    if (W_delta->rows != W_base->rows) return POPSIEVE_ERR_SHAPE;
    if (k_max <= 0) return POPSIEVE_ERR_INVALID_ARG;

    const int32_t V = W_base->rows;
    const int32_t K = W_base->cols;
    const int32_t R = W_delta->cols;
    const int32_t N = X->rows;
    const int32_t M = cand_ids->cols;

    if (X->cols != K || H->rows != N || H->cols != R ||
        cand_ids->rows != N ||
        out_logits->rows != N || out_logits->cols != k_max ||
        out_ids->rows != N || out_ids->cols != k_max) {
        return POPSIEVE_ERR_SHAPE;
    }

    for (int32_t n = 0; n < N; ++n) {
        int32_t kn = row_k ? row_k[n] : k_max;
        if (kn < 1 || kn > k_max) return POPSIEVE_ERR_INVALID_ARG;
    }

    int oom_flag = 0;
    int32_t scratch_len = (K > R) ? K : R;

    for (int32_t n = 0; n < N; ++n) {
        float   * x_f32       = (float *)malloc((size_t)K * sizeof(float));
        float   * h_f32       = (float *)malloc((size_t)R * sizeof(float));
        float   * cand_scores = (float *)malloc((size_t)M * sizeof(float));
        int32_t * cids_copy   = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        float   * row_ol      = (float *)malloc((size_t)k_max * sizeof(float));
        int32_t * row_oi      = (int32_t *)malloc((size_t)k_max * sizeof(int32_t));
        if (!x_f32 || !h_f32 || !cand_scores || !cids_copy || !row_ol || !row_oi) {
            free(x_f32); free(h_f32); free(cand_scores); free(cids_copy); free(row_ol); free(row_oi);
            return POPSIEVE_ERR_OOM;
        }
        popsieve_dequant_row(popsieve_row_ptr(X, n), X->dtype, K, x_f32);
        popsieve_dequant_row(popsieve_row_ptr(H, n), H->dtype, R, h_f32);
        memcpy(cids_copy, popsieve_row_ptr(cand_ids, n), (size_t)M * sizeof(int32_t));

#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            float * scratch = (float *)malloc((size_t)scratch_len * sizeof(float));
            if (!scratch) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                oom_flag = 1;
            } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int32_t m = 0; m < M; ++m) {
                    int32_t id = cids_copy[m];
                    if (id < 0 || id >= V) {
                        cand_scores[m] = -INFINITY;
                    } else {
                        float z0 = popsieve_dot_row_f32(popsieve_row_ptr(W_base,  id), W_base->dtype,  K, x_f32, scratch);
                        float z1 = popsieve_dot_row_f32(popsieve_row_ptr(W_delta, id), W_delta->dtype, R, h_f32, scratch);
                        cand_scores[m] = popsieve_apply_epilog(z0 + z1, id, epilog);
                    }
                }
            }
            free(scratch);
        }

        if (oom_flag) {
            free(x_f32); free(h_f32); free(cand_scores); free(cids_copy); free(row_ol); free(row_oi);
            return POPSIEVE_ERR_OOM;
        }

        int32_t kn = row_k ? row_k[n] : k_max;
        for (int32_t i = 0; i < k_max; ++i) {
            row_ol[i] = -INFINITY;
            row_oi[i] = -1;
        }
        for (int32_t m = 0; m < M; ++m) {
            int32_t id = cids_copy[m];
            if (id < 0 || id >= V) continue;
            popsieve_topk_insert(row_ol, row_oi, kn, cand_scores[m], id);
        }

        memcpy(popsieve_row_ptr_mut(out_logits, n), row_ol, (size_t)k_max * sizeof(float));
        memcpy(popsieve_row_ptr_mut(out_ids,    n), row_oi, (size_t)k_max * sizeof(int32_t));

        free(x_f32);
        free(h_f32);
        free(cand_scores);
        free(cids_copy);
        free(row_ol);
        free(row_oi);
    }

    return POPSIEVE_OK;
}

/* Exact full-head GEMV + top-k baseline */

popsieve_status popsieve_full_gemv_topk(
    const popsieve_tensor * W,
    const popsieve_tensor * X,
    const int32_t       * row_k,
    int32_t               k_max,
    const popsieve_epilog * epilog,
    popsieve_tensor       * out_logits,
    popsieve_tensor       * out_ids) {
    if (!W || !W->data || !X || !X->data ||
        !out_logits || !out_logits->data || !out_ids || !out_ids->data) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (!popsieve_is_weight_dtype(W->dtype) || !popsieve_is_act_dtype(X->dtype) ||
        out_logits->dtype != POPSIEVE_DTYPE_F32 || out_ids->dtype != POPSIEVE_DTYPE_I32) {
        return POPSIEVE_ERR_UNSUPPORTED;
    }
    if (!popsieve_valid_tensor_stride(W) || !popsieve_valid_tensor_stride(X) ||
        !popsieve_valid_tensor_stride(out_logits) || !popsieve_valid_tensor_stride(out_ids)) {
        return POPSIEVE_ERR_SHAPE;
    }
    if (k_max <= 0) return POPSIEVE_ERR_INVALID_ARG;

    const int32_t V = W->rows;
    const int32_t K = W->cols;
    const int32_t N = X->rows;

    if (X->cols != K ||
        out_logits->rows != N || out_logits->cols != k_max ||
        out_ids->rows != N || out_ids->cols != k_max) {
        return POPSIEVE_ERR_SHAPE;
    }

    for (int32_t n = 0; n < N; ++n) {
        int32_t kn = row_k ? row_k[n] : k_max;
        if (kn < 1 || kn > k_max) return POPSIEVE_ERR_INVALID_ARG;
    }

    const size_t total_out = (size_t)N * (size_t)k_max;
    float   * all_x    = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
    float   * merged_l = (float *)malloc(total_out * sizeof(float));
    int32_t * merged_i = (int32_t *)malloc(total_out * sizeof(int32_t));
    if (!all_x || !merged_l || !merged_i) {
        free(all_x); free(merged_l); free(merged_i);
        return POPSIEVE_ERR_OOM;
    }
    for (int32_t n = 0; n < N; ++n) {
        popsieve_dequant_row(popsieve_row_ptr(X, n), X->dtype, K, all_x + (size_t)n * (size_t)K);
    }
    for (size_t i = 0; i < total_out; ++i) {
        merged_l[i] = -INFINITY;
        merged_i[i] = -1;
    }

    int oom_flag = 0;

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        float   * scratch    = (float *)malloc((size_t)K * sizeof(float));
        float   * loc_logits = (float *)malloc(total_out * sizeof(float));
        int32_t * loc_ids    = (int32_t *)malloc(total_out * sizeof(int32_t));
        if (!scratch || !loc_logits || !loc_ids) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
            oom_flag = 1;
        } else {
            for (size_t i = 0; i < total_out; ++i) {
                loc_logits[i] = -INFINITY;
                loc_ids[i]    = -1;
            }

            /* Stream W once across all N queries (much faster on large V) */
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int32_t v = 0; v < V; ++v) {
                const uint8_t * rp = popsieve_row_ptr(W, v);
                const float   * w_ptr = NULL;
                if (W->dtype == POPSIEVE_DTYPE_F32 && (((uintptr_t)rp) % sizeof(float)) == 0) {
                    w_ptr = (const float *)rp;
                } else {
                    popsieve_dequant_row(rp, W->dtype, K, scratch);
                    w_ptr = scratch;
                }
                for (int32_t n = 0; n < N; ++n) {
                    const float * x = all_x + (size_t)n * (size_t)K;
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    int32_t i = 0;
                    for (; i + 4 <= K; i += 4) {
                        acc0 += w_ptr[i + 0] * x[i + 0];
                        acc1 += w_ptr[i + 1] * x[i + 1];
                        acc2 += w_ptr[i + 2] * x[i + 2];
                        acc3 += w_ptr[i + 3] * x[i + 3];
                    }
                    float z = (acc0 + acc1) + (acc2 + acc3);
                    for (; i < K; ++i) z += w_ptr[i] * x[i];
                    z = popsieve_apply_epilog(z, v, epilog);
                    int32_t kn = row_k ? row_k[n] : k_max;
                    popsieve_topk_insert(
                        loc_logits + (size_t)n * (size_t)k_max,
                        loc_ids    + (size_t)n * (size_t)k_max,
                        kn, z, v);
                }
            }

#ifdef _OPENMP
#pragma omp critical
#endif
            {
                for (int32_t n = 0; n < N; ++n) {
                    int32_t   kn = row_k ? row_k[n] : k_max;
                    float   * ol = merged_l + (size_t)n * (size_t)k_max;
                    int32_t * oi = merged_i + (size_t)n * (size_t)k_max;
                    for (int32_t i = 0; i < kn; ++i) {
                        int32_t id = loc_ids[(size_t)n * (size_t)k_max + (size_t)i];
                        if (id >= 0) {
                            popsieve_topk_insert(ol, oi, kn, loc_logits[(size_t)n * (size_t)k_max + (size_t)i], id);
                        }
                    }
                }
            }
        }
        free(scratch);
        free(loc_logits);
        free(loc_ids);
    }

    if (!oom_flag) {
        for (int32_t n = 0; n < N; ++n) {
            memcpy(popsieve_row_ptr_mut(out_logits, n), merged_l + (size_t)n * (size_t)k_max, (size_t)k_max * sizeof(float));
            memcpy(popsieve_row_ptr_mut(out_ids,    n), merged_i + (size_t)n * (size_t)k_max, (size_t)k_max * sizeof(int32_t));
        }
    }

    free(all_x);
    free(merged_l);
    free(merged_i);
    return oom_flag ? POPSIEVE_ERR_OOM : POPSIEVE_OK;
}

/* Utility: dequantize arbitrary rows into F32 */

popsieve_status popsieve_dequant_rows(
    const popsieve_tensor * W,
    const int32_t       * row_ids,
    int32_t               n_rows,
    float               * out_f32) {
    if (!W || !W->data || !row_ids || !out_f32) return POPSIEVE_ERR_INVALID_ARG;
    if (!popsieve_is_weight_dtype(W->dtype)) return POPSIEVE_ERR_UNSUPPORTED;
    if (!popsieve_valid_tensor_stride(W) || n_rows <= 0) {
        return POPSIEVE_ERR_SHAPE;
    }
    for (int32_t i = 0; i < n_rows; ++i) {
        if (row_ids[i] < 0 || row_ids[i] >= W->rows) return POPSIEVE_ERR_INVALID_ARG;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int32_t i = 0; i < n_rows; ++i) {
        popsieve_dequant_row(
            popsieve_row_ptr(W, row_ids[i]),
            W->dtype,
            W->cols,
            out_f32 + (size_t)i * (size_t)W->cols);
    }
    return POPSIEVE_OK;
}
