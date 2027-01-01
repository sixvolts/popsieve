#include "popsieve_cpu_simd.h"
#include "../../reference/popsieve_dequant.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

const char * popsieve_cpu_simd_name(void) {
#if defined(__AVX2__)
    return "AVX2";
#elif defined(__ARM_NEON) || defined(__aarch64__)
    return "NEON";
#else
    return "SCALAR";
#endif
}

static inline int simd_valid_stride(const popsieve_tensor * t) {
    if (!t || !t->data || t->rows <= 0 || t->cols <= 0) return 0;
    size_t rb = popsieve_row_bytes(t->dtype, t->cols);
    return rb > 0 && (t->row_stride_bytes == 0 || t->row_stride_bytes >= rb);
}

static inline const uint8_t * simd_row_ptr(const popsieve_tensor * t, int32_t row) {
    size_t stride = t->row_stride_bytes ? t->row_stride_bytes : popsieve_row_bytes(t->dtype, t->cols);
    return (const uint8_t *)t->data + (size_t)row * stride;
}

static inline uint8_t * simd_row_ptr_mut(popsieve_tensor * t, int32_t row) {
    size_t stride = t->row_stride_bytes ? t->row_stride_bytes : popsieve_row_bytes(t->dtype, t->cols);
    return (uint8_t *)t->data + (size_t)row * stride;
}

static inline void simd_topk_insert(float * scores, int32_t * ids, int32_t k, float score, int32_t id) {
    if (k <= 0 || isnan(score)) return;
    int32_t last = k - 1;
    if (score < scores[last]) return;
    if (score == scores[last] && (ids[last] >= 0 && id >= ids[last])) return;
    int32_t pos = last;
    while (pos > 0) {
        float   ps  = scores[pos - 1];
        int32_t pid = ids[pos - 1];
        if (score > ps || (score == ps && (pid < 0 || id < pid))) {
            scores[pos] = ps;
            ids[pos]    = pid;
            pos--;
        } else {
            break;
        }
    }
    scores[pos] = score;
    ids[pos]    = id;
}

typedef struct simd_word_score {
    int32_t word;
    float   energy;
} simd_word_score;

static int simd_cmp_ws_desc(const void * a, const void * b) {
    const simd_word_score * wa = (const simd_word_score *)a;
    const simd_word_score * wb = (const simd_word_score *)b;
    if (wa->energy > wb->energy) return -1;
    if (wa->energy < wb->energy) return  1;
    return (wa->word < wb->word) ? -1 : (wa->word > wb->word ? 1 : 0);
}

static int simd_cmp_i32_asc(const void * a, const void * b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    return (ia < ib) ? -1 : (ia > ib ? 1 : 0);
}

static void simd_quantize_act_row(
    const float * x,
    int32_t       K,
    int32_t       n_words,
    int32_t       act_bits,
    float         clip_sigma,
    uint32_t    * out_x_inv,
    float       * out_delta_x,
    float       * out_word_norm_e) {
    double max_abs = 0.0;
    for (int32_t j = 0; j < K; ++j) {
        if (!isfinite(x[j])) {
            *out_delta_x = 0.0f;
            for (int32_t i = 0; i < act_bits * n_words; ++i) out_x_inv[i] = 0xFFFFFFFFu;
            for (int32_t w = 0; w < n_words; ++w) out_word_norm_e[w] = 0.0f;
            return;
        }
        double a = fabs((double)x[j]);
        if (a > max_abs) max_abs = a;
    }

    uint32_t levels = 1u << (uint32_t)act_bits;
    if (!(max_abs > 0.0)) {
        *out_delta_x = 0.0f;
        for (int32_t i = 0; i < act_bits * n_words; ++i) out_x_inv[i] = 0xFFFFFFFFu;
        for (int32_t w = 0; w < n_words; ++w) out_word_norm_e[w] = 0.0f;
        return;
    }

    double inv_max = 1.0 / max_abs;
    double sum_sq  = 0.0;
    for (int32_t w = 0; w < n_words; ++w) {
        int32_t j0 = w * 32;
        int32_t j1 = (j0 + 32 < K) ? (j0 + 32) : K;
        double we = 0.0;
        for (int32_t j = j0; j < j1; ++j) {
            double v = (double)x[j] * inv_max;
            we += v * v;
        }
        sum_sq += we;
        out_word_norm_e[w] = (float)we;
    }

    double inv_tot = (sum_sq > 0.0) ? (1.0 / sum_sq) : 0.0;
    for (int32_t w = 0; w < n_words; ++w) {
        out_word_norm_e[w] = (float)((double)out_word_norm_e[w] * inv_tot);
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
        int32_t j1 = (j0 + 32 < K) ? (j0 + 32) : K;
        uint32_t planes[4] = {0u, 0u, 0u, 0u};
        for (int32_t j = j0; j < j1; ++j) {
            double v = (double)x[j];
            if (v >  c_d) v =  c_d;
            if (v < -c_d) v = -c_d;
            int32_t u = (int32_t)floor(((v / c_d) + 1.0) * 0.5 * (double)levels);
            if (u < 0) u = 0;
            if (u >= (int32_t)levels) u = (int32_t)levels - 1;
            uint32_t bit = 1u << (uint32_t)(j - j0);
            for (int32_t p = 0; p < act_bits; ++p) {
                if ((u >> p) & 1) planes[p] |= bit;
            }
        }
        for (int32_t p = 0; p < act_bits; ++p) {
            out_x_inv[(size_t)p * (size_t)n_words + (size_t)w] = ~planes[p];
        }
    }
}

#if defined(__AVX2__)

/* Sum 4 bytes within each of 8 uint32_t lanes: byte values in 0..255 -> int32 lane sums */
static inline __m256i avx2_bytes_to_i32(__m256i bsum) {
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i s16 = _mm256_maddubs_epi16(bsum, ones8);
    return _mm256_madd_epi16(s16, ones16);
}

/* Add byte-wise popcounts of 8 uint32_t lanes into running byte accumulator (safe up to 31 adds) */
static inline __m256i avx2_popcnt8_add(__m256i acc8, __m256i v, __m256i lut, __m256i mask_lo) {
    __m256i lo = _mm256_and_si256(v, mask_lo);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_lo);
    __m256i c  = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
    return _mm256_add_epi8(acc8, c);
}

/* Score 8 contiguous slots [slot0 .. slot0+7] across active_words using AVX2 */
static inline void avx2_score_8slots(
    const popsieve_index * index,
    size_t               slot0,
    const uint32_t     * x_inv,
    float                delta_x,
    int32_t              act_bits,
    const int32_t      * active_words,
    int32_t              n_active,
    int32_t              k_eff,
    uint32_t             last_word_mask,
    float                out_scores[8]) {
    if (delta_x == 0.0f) {
        for (int i = 0; i < 8; ++i) out_scores[i] = 0.0f;
        return;
    }

    const int32_t    n_words    = index->n_words;
    const size_t     V_pad      = (size_t)index->V_pad;
    const uint32_t * sign_table = index->sign_table;
    const int32_t    last_w     = n_words - 1;
    const int32_t    center_mul = (1 << act_bits) - 1;

    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i mask_lo   = _mm256_set1_epi8(0x0F);
    const __m256i tail_mask = _mm256_set1_epi32((int)last_word_mask);

    __m256i p_acc[4];
    for (int p = 0; p < 4; ++p) p_acc[p] = _mm256_setzero_si256();

    if (index->weight_bits == 1) {
        for (int32_t ai0 = 0; ai0 < n_active; ai0 += 16) {
            int32_t ai1 = (ai0 + 16 < n_active) ? (ai0 + 16) : n_active;
            __m256i b_acc[4];
            for (int p = 0; p < act_bits; ++p) b_acc[p] = _mm256_setzero_si256();

            for (int32_t ai = ai0; ai < ai1; ++ai) {
                int32_t w = active_words[ai];
                __m256i sw = _mm256_loadu_si256((const __m256i *)(sign_table + (size_t)w * V_pad + slot0));
                int is_tail = (w == last_w && last_word_mask != 0xFFFFFFFFu);
                for (int p = 0; p < act_bits; ++p) {
                    __m256i xw = _mm256_set1_epi32((int)x_inv[(size_t)p * (size_t)n_words + (size_t)w]);
                    __m256i m  = _mm256_xor_si256(sw, xw);
                    if (is_tail) m = _mm256_and_si256(m, tail_mask);
                    b_acc[p] = avx2_popcnt8_add(b_acc[p], m, lut, mask_lo);
                }
            }
            for (int p = 0; p < act_bits; ++p) {
                p_acc[p] = _mm256_add_epi32(p_acc[p], avx2_bytes_to_i32(b_acc[p]));
            }
        }

        __m256i weighted = p_acc[0];
        for (int p = 1; p < act_bits; ++p) {
            weighted = _mm256_add_epi32(weighted, _mm256_slli_epi32(p_acc[p], p));
        }
        __m256i acc_i = _mm256_sub_epi32(
            _mm256_slli_epi32(weighted, 1),
            _mm256_set1_epi32(center_mul * k_eff));
        __m256 scales = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)(sign_table + (size_t)n_words * V_pad + slot0)));
        __m256 scores = _mm256_mul_ps(_mm256_mul_ps(scales, _mm256_set1_ps(delta_x)), _mm256_cvtepi32_ps(acc_i));
        _mm256_storeu_ps(out_scores, scores);
    } else {
        const uint32_t * mag_table = index->mag_table;
        __m256i hi_acc = _mm256_setzero_si256();
        __m256i p_hi_acc[4];
        for (int p = 0; p < 4; ++p) p_hi_acc[p] = _mm256_setzero_si256();

        for (int32_t ai0 = 0; ai0 < n_active; ai0 += 16) {
            int32_t ai1 = (ai0 + 16 < n_active) ? (ai0 + 16) : n_active;
            __m256i b_hi = _mm256_setzero_si256();
            __m256i b_base[4], b_mhi[4];
            for (int p = 0; p < act_bits; ++p) {
                b_base[p] = _mm256_setzero_si256();
                b_mhi[p]  = _mm256_setzero_si256();
            }

            for (int32_t ai = ai0; ai < ai1; ++ai) {
                int32_t w = active_words[ai];
                __m256i sw = _mm256_loadu_si256((const __m256i *)(sign_table + (size_t)w * V_pad + slot0));
                __m256i hw = _mm256_loadu_si256((const __m256i *)(mag_table  + (size_t)w * V_pad + slot0));
                int is_tail = (w == last_w && last_word_mask != 0xFFFFFFFFu);
                if (is_tail) hw = _mm256_and_si256(hw, tail_mask);
                b_hi = avx2_popcnt8_add(b_hi, hw, lut, mask_lo);

                for (int p = 0; p < act_bits; ++p) {
                    __m256i xw = _mm256_set1_epi32((int)x_inv[(size_t)p * (size_t)n_words + (size_t)w]);
                    __m256i a  = _mm256_xor_si256(sw, xw);
                    if (is_tail) a = _mm256_and_si256(a, tail_mask);
                    b_base[p] = avx2_popcnt8_add(b_base[p], a, lut, mask_lo);
                    b_mhi[p]  = avx2_popcnt8_add(b_mhi[p], _mm256_and_si256(a, hw), lut, mask_lo);
                }
            }
            hi_acc = _mm256_add_epi32(hi_acc, avx2_bytes_to_i32(b_hi));
            for (int p = 0; p < act_bits; ++p) {
                p_acc[p]    = _mm256_add_epi32(p_acc[p],    avx2_bytes_to_i32(b_base[p]));
                p_hi_acc[p] = _mm256_add_epi32(p_hi_acc[p], avx2_bytes_to_i32(b_mhi[p]));
            }
        }

        __m256i weighted = _mm256_setzero_si256();
        for (int p = 0; p < act_bits; ++p) {
            __m256i term = _mm256_add_epi32(p_acc[p], _mm256_slli_epi32(p_hi_acc[p], 1));
            weighted = _mm256_add_epi32(weighted, _mm256_slli_epi32(term, p));
        }
        __m256i eff_k = _mm256_add_epi32(_mm256_set1_epi32(k_eff), _mm256_slli_epi32(hi_acc, 1));
        __m256i center = _mm256_mullo_epi32(eff_k, _mm256_set1_epi32(center_mul));
        __m256i acc_i = _mm256_sub_epi32(_mm256_slli_epi32(weighted, 1), center);
        __m256 scales = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)(sign_table + (size_t)n_words * V_pad + slot0)));
        __m256 scores = _mm256_mul_ps(_mm256_mul_ps(scales, _mm256_set1_ps(delta_x)), _mm256_cvtepi32_ps(acc_i));
        _mm256_storeu_ps(out_scores, scores);
    }
}

#elif defined(__ARM_NEON) || defined(__aarch64__)

static inline uint32x4_t neon_popcnt32(uint32x4_t v) {
    uint8x16_t c8  = vcntq_u8(vreinterpretq_u8_u32(v));
    uint16x8_t c16 = vpaddlq_u8(c8);
    return vpaddlq_u16(c16);
}

static inline void neon_score_4slots(
    const popsieve_index * index,
    size_t               slot0,
    const uint32_t     * x_inv,
    float                delta_x,
    int32_t              act_bits,
    const int32_t      * active_words,
    int32_t              n_active,
    int32_t              k_eff,
    uint32_t             last_word_mask,
    float                out_scores[4]) {
    if (delta_x == 0.0f) {
        for (int i = 0; i < 4; ++i) out_scores[i] = 0.0f;
        return;
    }

    const int32_t    n_words    = index->n_words;
    const size_t     V_pad      = (size_t)index->V_pad;
    const uint32_t * sign_table = index->sign_table;
    const int32_t    last_w     = n_words - 1;
    const int32_t    center_mul = (1 << act_bits) - 1;
    const uint32x4_t tail_mask  = vdupq_n_u32(last_word_mask);

    uint32x4_t p_acc[4];
    for (int p = 0; p < 4; ++p) p_acc[p] = vdupq_n_u32(0);

    if (index->weight_bits == 1) {
        for (int32_t ai = 0; ai < n_active; ++ai) {
            int32_t w = active_words[ai];
            uint32x4_t sw = vld1q_u32(sign_table + (size_t)w * V_pad + slot0);
            int is_tail = (w == last_w && last_word_mask != 0xFFFFFFFFu);
            for (int p = 0; p < act_bits; ++p) {
                uint32x4_t xw = vdupq_n_u32(x_inv[(size_t)p * (size_t)n_words + (size_t)w]);
                uint32x4_t m  = veorq_u32(sw, xw);
                if (is_tail) m = vandq_u32(m, tail_mask);
                p_acc[p] = vaddq_u32(p_acc[p], neon_popcnt32(m));
            }
        }
        uint32x4_t weighted = p_acc[0];
        for (int p = 1; p < act_bits; ++p) {
            weighted = vaddq_u32(weighted, vshlq_u32(p_acc[p], vdupq_n_s32(p)));
        }
        int32x4_t acc_i = vsubq_s32(
            vreinterpretq_s32_u32(vshlq_n_u32(weighted, 1)),
            vdupq_n_s32(center_mul * k_eff));
        float32x4_t scales = vreinterpretq_f32_u32(vld1q_u32(sign_table + (size_t)n_words * V_pad + slot0));
        float32x4_t scores = vmulq_f32(vmulq_f32(scales, vdupq_n_f32(delta_x)), vcvtq_f32_s32(acc_i));
        vst1q_f32(out_scores, scores);
    } else {
        const uint32_t * mag_table = index->mag_table;
        uint32x4_t hi_acc = vdupq_n_u32(0);
        for (int32_t ai = 0; ai < n_active; ++ai) {
            int32_t w = active_words[ai];
            uint32x4_t sw = vld1q_u32(sign_table + (size_t)w * V_pad + slot0);
            uint32x4_t hw = vld1q_u32(mag_table  + (size_t)w * V_pad + slot0);
            int is_tail = (w == last_w && last_word_mask != 0xFFFFFFFFu);
            if (is_tail) hw = vandq_u32(hw, tail_mask);
            hi_acc = vaddq_u32(hi_acc, neon_popcnt32(hw));
            for (int p = 0; p < act_bits; ++p) {
                uint32x4_t xw = vdupq_n_u32(x_inv[(size_t)p * (size_t)n_words + (size_t)w]);
                uint32x4_t a  = veorq_u32(sw, xw);
                if (is_tail) a = vandq_u32(a, tail_mask);
                uint32x4_t term = vaddq_u32(neon_popcnt32(a), vshlq_n_u32(neon_popcnt32(vandq_u32(a, hw)), 1));
                p_acc[p] = vaddq_u32(p_acc[p], term);
            }
        }
        uint32x4_t weighted = p_acc[0];
        for (int p = 1; p < act_bits; ++p) {
            weighted = vaddq_u32(weighted, vshlq_u32(p_acc[p], vdupq_n_s32(p)));
        }
        int32x4_t eff_k = vaddq_s32(vdupq_n_s32(k_eff), vreinterpretq_s32_u32(vshlq_n_u32(hi_acc, 1)));
        int32x4_t acc_i = vsubq_s32(
            vreinterpretq_s32_u32(vshlq_n_u32(weighted, 1)),
            vmulq_s32(eff_k, vdupq_n_s32(center_mul)));
        float32x4_t scales = vreinterpretq_f32_u32(vld1q_u32(sign_table + (size_t)n_words * V_pad + slot0));
        float32x4_t scores = vmulq_f32(vmulq_f32(scales, vdupq_n_f32(delta_x)), vcvtq_f32_s32(acc_i));
        vst1q_f32(out_scores, scores);
    }
}
#endif

popsieve_status popsieve_shortlist_cpu_simd(
    const popsieve_index            * index,
    const popsieve_tensor           * X,
    const popsieve_shortlist_params * params_in,
    popsieve_tensor                 * out_ids) {
#if !defined(__AVX2__) && !defined(__ARM_NEON) && !defined(__aarch64__)
    return popsieve_shortlist(index, X, params_in, out_ids, NULL);
#else
    if (!index || !index->sign_table || !X || !X->data || !out_ids || !out_ids->data) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (index->weight_bits != 1 && index->weight_bits != 2) return POPSIEVE_ERR_INVALID_ARG;
    if (index->weight_bits == 2 && !index->mag_table) return POPSIEVE_ERR_INVALID_ARG;
    if (index->V <= 0 || index->K <= 0 || index->n_words <= 0 || index->n_waves <= 0 || index->tile_rows <= 0) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
#if defined(__AVX2__)
    if ((index->tile_rows % 8) != 0) return POPSIEVE_ERR_UNSUPPORTED;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    if ((index->tile_rows % 4) != 0) return POPSIEVE_ERR_UNSUPPORTED;
#endif
    if ((X->dtype != POPSIEVE_DTYPE_F32 && X->dtype != POPSIEVE_DTYPE_F16 && X->dtype != POPSIEVE_DTYPE_BF16) ||
        out_ids->dtype != POPSIEVE_DTYPE_I32) {
        return POPSIEVE_ERR_UNSUPPORTED;
    }
    if (!simd_valid_stride(X) || !simd_valid_stride(out_ids)) return POPSIEVE_ERR_SHAPE;

    popsieve_shortlist_params params = params_in ? *params_in : popsieve_default_shortlist_params();
    if (params.act_bits    == 0) params.act_bits    = 3;
    if (params.r_per_wave  == 0) params.r_per_wave  = 2;
    if (params.micro_batch <= 0) params.micro_batch = 8;
    if (!isfinite(params.clip_sigma)) return POPSIEVE_ERR_INVALID_ARG;
    if (!(params.clip_sigma > 0.0f)) {
        params.clip_sigma = (index->use_hadamard && params.act_bits == 2) ? 1.96f
                          : ((index->use_hadamard && params.act_bits == 3) ? 2.4f : 3.0f);
    }
    if (params.act_bits < 1 || params.act_bits > 4) return POPSIEVE_ERR_INVALID_ARG;
    if (params.r_per_wave < 1 || params.r_per_wave > 16 || params.r_per_wave > index->tile_rows) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (params.max_words < 0 ||
        params.energy_mode < POPSIEVE_ENERGY_FULL ||
        params.energy_mode > POPSIEVE_ENERGY_HYBRID) {
        return POPSIEVE_ERR_INVALID_ARG;
    }
    if (params.energy_mode == POPSIEVE_ENERGY_STATIC_W && !index->static_word_order) return POPSIEVE_ERR_INVALID_ARG;
    if (params.energy_mode == POPSIEVE_ENERGY_HYBRID   && !index->word_w_energy)     return POPSIEVE_ERR_INVALID_ARG;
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
    const int32_t  chunk_cap      = (params.micro_batch < N) ? params.micro_batch : N;

    float    * x_buf        = (float *)malloc((size_t)K * sizeof(float));
    uint32_t * chunk_x_inv  = (uint32_t *)malloc((size_t)chunk_cap * (size_t)params.act_bits * (size_t)n_words * sizeof(uint32_t));
    float    * chunk_deltas = (float *)malloc((size_t)chunk_cap * sizeof(float));
    float    * chunk_we     = (float *)malloc((size_t)chunk_cap * (size_t)n_words * sizeof(float));
    int32_t  * active_words = (int32_t *)malloc((size_t)n_words * sizeof(int32_t));
    simd_word_score * ws    = (simd_word_score *)malloc((size_t)n_words * sizeof(simd_word_score));
    if (!x_buf || !chunk_x_inv || !chunk_deltas || !chunk_we || !active_words || !ws) {
        free(x_buf); free(chunk_x_inv); free(chunk_deltas); free(chunk_we); free(active_words); free(ws);
        return POPSIEVE_ERR_OOM;
    }

    for (int32_t n0 = 0; n0 < N; n0 += chunk_cap) {
        int32_t n_chunk = (N - n0 < chunk_cap) ? (N - n0) : chunk_cap;
        for (int32_t c = 0; c < n_chunk; ++c) {
            popsieve_dequant_row(simd_row_ptr(X, n0 + c), X->dtype, K, x_buf);
            if (index->use_hadamard) {
                popsieve_status hst = popsieve_hadamard_apply(index, x_buf, x_buf, 1);
                if (hst != POPSIEVE_OK) {
                    free(x_buf); free(chunk_x_inv); free(chunk_deltas);
                    free(chunk_we); free(active_words); free(ws);
                    return hst;
                }
            }
            simd_quantize_act_row(
                x_buf, K, n_words, params.act_bits, params.clip_sigma,
                chunk_x_inv + (size_t)c * (size_t)params.act_bits * (size_t)n_words,
                &chunk_deltas[c],
                chunk_we + (size_t)c * (size_t)n_words);
        }

        int32_t n_active;
        if (params.energy_mode == POPSIEVE_ENERGY_FULL ||
            params.max_words <= 0 ||
            params.max_words >= n_words) {
            for (int32_t w = 0; w < n_words; ++w) active_words[w] = w;
            n_active = n_words;
        } else if (params.energy_mode == POPSIEVE_ENERGY_STATIC_W) {
            n_active = params.max_words;
            memcpy(active_words, index->static_word_order, (size_t)n_active * sizeof(int32_t));
            qsort(active_words, (size_t)n_active, sizeof(int32_t), simd_cmp_i32_asc);
        } else {
            n_active = params.max_words;
            for (int32_t w = 0; w < n_words; ++w) {
                float e = 0.0f;
                for (int32_t c = 0; c < n_chunk; ++c) e += chunk_we[(size_t)c * (size_t)n_words + (size_t)w];
                if (params.energy_mode == POPSIEVE_ENERGY_HYBRID) e *= index->word_w_energy[w];
                ws[w].word   = w;
                ws[w].energy = e;
            }
            qsort(ws, (size_t)n_words, sizeof(simd_word_score), simd_cmp_ws_desc);
            for (int32_t i = 0; i < n_active; ++i) active_words[i] = ws[i].word;
            qsort(active_words, (size_t)n_active, sizeof(int32_t), simd_cmp_i32_asc);
        }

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
                const size_t     w_base  = (size_t)wave * (size_t)Rw;

#if defined(__AVX2__)
                /* tile_rows is a power of 2 >= 32, so always divisible by 8 */
                for (int32_t local = 0; local < Rw; local += 8) {
                    float s8[8];
                    avx2_score_8slots(
                        index, w_base + (size_t)local, x_inv, delta_x, params.act_bits,
                        active_words, n_active, k_eff, last_word_mask, s8);
                    for (int lane = 0; lane < 8; ++lane) {
                        int32_t orig_row = (local + lane) * n_waves + wave;
                        if (orig_row < index->V_limit) {
                            simd_topk_insert(best_s, best_id, r, s8[lane], orig_row);
                        }
                    }
                }
#elif defined(__ARM_NEON) || defined(__aarch64__)
                for (int32_t local = 0; local < Rw; local += 4) {
                    float s4[4];
                    neon_score_4slots(
                        index, w_base + (size_t)local, x_inv, delta_x, params.act_bits,
                        active_words, n_active, k_eff, last_word_mask, s4);
                    for (int lane = 0; lane < 4; ++lane) {
                        int32_t orig_row = (local + lane) * n_waves + wave;
                        if (orig_row < index->V_limit) {
                            simd_topk_insert(best_s, best_id, r, s4[lane], orig_row);
                        }
                    }
                }
#endif
                uint8_t * out_row = simd_row_ptr_mut(out_ids, n0 + c);
                for (int32_t i = 0; i < r; ++i) {
                    int32_t id = best_id[i];
                    memcpy(out_row + (size_t)(wave * r + i) * sizeof(int32_t), &id, sizeof(id));
                }
            }
        }
    }

    free(x_buf); free(chunk_x_inv); free(chunk_deltas);
    free(chunk_we); free(active_words); free(ws);
    return POPSIEVE_OK;
#endif
}
