#ifndef VSPARK_H
#define VSPARK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef VSPARK_BUILD_SHARED
#    define VSPARK_API __declspec(dllexport)
#  else
#    define VSPARK_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define VSPARK_API __attribute__((visibility("default")))
#  else
#    define VSPARK_API
#  endif
#endif

typedef enum vspark_status {
    VSPARK_OK              = 0,
    VSPARK_ERR_INVALID_ARG = -1,
    VSPARK_ERR_UNSUPPORTED = -2,
    VSPARK_ERR_OOM         = -3,
    VSPARK_ERR_SHAPE       = -4
} vspark_status;

typedef enum vspark_dtype {
    VSPARK_DTYPE_F32  = 0,
    VSPARK_DTYPE_F16  = 1,
    VSPARK_DTYPE_BF16 = 2,
    VSPARK_DTYPE_Q4_0 = 3,
    VSPARK_DTYPE_Q8_0 = 4,
    VSPARK_DTYPE_Q4_K = 5,
    VSPARK_DTYPE_Q5_K = 6,
    VSPARK_DTYPE_Q6_K = 7,
    VSPARK_DTYPE_Q8_K = 8,
    VSPARK_DTYPE_I32  = 9
} vspark_dtype;

typedef enum vspark_energy_mode {
    VSPARK_ENERGY_FULL      = 0, /* Stream all n_words planes */
    VSPARK_ENERGY_DYNAMIC_X = 1, /* VSpark default: per-micro-batch normalized X energy */
    VSPARK_ENERGY_STATIC_W  = 2, /* Gufo-style: load-time static W column energy */
    VSPARK_ENERGY_HYBRID    = 3  /* Dynamic X energy weighted by static W word energy */
} vspark_energy_mode;

typedef struct vspark_tensor {
    void        * data;
    vspark_dtype  dtype;
    int32_t       rows;             /* V (weights) or N (activations/outputs) */
    int32_t       cols;             /* K (weights/activations) or M / k_max (outputs) */
    size_t        row_stride_bytes; /* 0 = tightly packed contiguous rows */
} vspark_tensor;

typedef struct vspark_config {
    int32_t weight_bits;       /* 1 (sign) or 2 (symmetric odd {-3,-1,+1,+3}); 0 -> 1 */
    int32_t tile_rows;         /* Wave/tile group size (power of 2, 32..1024); 0 -> 256 */
    int32_t v_limit;           /* Active vocab upper bound (0 -> W->rows) */
    float   two_bit_tau_ratio; /* 2-bit threshold / mean(|w|); <=0 -> 1.2302f (Lloyd-Max) */
} vspark_config;

typedef struct vspark_shortlist_params {
    int32_t            act_bits;    /* 1..4 symmetric odd bitplanes; 0 -> 3 */
    int32_t            r_per_wave;  /* Top-r candidates kept per wave (1..16); 0 -> 2 */
    int32_t            max_words;   /* Active 32-dim word cap (0 = all words) */
    vspark_energy_mode energy_mode; /* Word selection policy when max_words > 0 */
    float              clip_sigma;  /* Activation clip multiplier * rms; <=0 -> 3.0f */
    int32_t            micro_batch; /* Dynamic energy chunk size; <=0 -> 8 */
} vspark_shortlist_params;

typedef struct vspark_epilog {
    const float * bias;        /* Optional [V] F32 bias added before scale/softcap */
    float         logit_scale; /* Multiplier applied before softcap; <=0 -> 1.0f */
    float         softcap;     /* If > 0: softcap * tanhf(z / softcap) */
} vspark_epilog;

typedef struct vspark_index {
    int32_t  V;
    int32_t  V_limit;
    int32_t  V_pad;
    int32_t  K;
    int32_t  n_words;
    int32_t  n_waves;
    int32_t  tile_rows;
    int32_t  weight_bits;
    size_t   index_bytes; /* Total byte footprint of sign_table (+ mag_table if 2-bit) */

    /* Word-major wave-interleaved [n_words + 1, V_pad]:
     *   words 0..n_words-1: 32-bit sign bits (1 => w >= 0, 0 => w < 0)
     *   word  n_words:      bitcast<uint32>(alpha_v) for 1b, or bitcast<uint32>(beta_v) for 2b
     */
    uint32_t * sign_table;

    /* NULL for 1-bit; word-major [n_words + 1, V_pad] for 2-bit:
     *   words 0..n_words-1: 32-bit high-magnitude mask H (1 => |w| > tau_v)
     *   word  n_words:      uint32 hi_cnt_v = total high-magnitude count in row
     */
    uint32_t * mag_table;

    /* Load-time static weight energy per 32-dim word (mean-normalized) & descending order */
    float    * word_w_energy;     /* [n_words] */
    int32_t  * static_word_order; /* [n_words] */

    /* Diagnostics computed during index build */
    float row_norm_mean;   /* Mean of per-row L1 mean magnitude */
    float row_norm_cv;     /* Coefficient of variation (std / mean) of per-row L1 magnitude */
    float weight_kurtosis; /* Sample excess kurtosis (0 = Gaussian, >0 = heavy-tailed/outliers) */
} vspark_index;

/* Helpers */
VSPARK_API vspark_config           vspark_default_config(void);
VSPARK_API vspark_shortlist_params vspark_default_shortlist_params(void);
VSPARK_API size_t                  vspark_row_bytes(vspark_dtype dtype, int32_t cols);
VSPARK_API const char            * vspark_dtype_name(vspark_dtype dtype);
VSPARK_API const char            * vspark_status_str(vspark_status status);

/* 1. Load-time index construction (1-bit or 2-bit wave-interleaved word-major table) */
VSPARK_API vspark_status vspark_build_index(
    const vspark_tensor * W,
    const vspark_config * cfg,
    vspark_index        * out_index);

VSPARK_API void vspark_free_index(vspark_index * index);

/* Permute a [V] F32 bias array into wave-interleaved [V_pad] slot order for joint scoring */
VSPARK_API vspark_status vspark_permute_bias(
    const vspark_index * index,
    const float        * bias,
    float              * out_bias_perm);

/* 2. Stage 1: Bit-sliced XOR+POPCNT shortlist
 *    out_ids must be VSPARK_DTYPE_I32 of shape [N, M] where M = r_per_wave * index->n_waves.
 *    X may be VSPARK_DTYPE_F32, VSPARK_DTYPE_F16, or VSPARK_DTYPE_BF16 of shape [N, K].
 */
VSPARK_API vspark_status vspark_shortlist(
    const vspark_index            * index,
    const vspark_tensor           * X,
    const vspark_shortlist_params * params,
    vspark_tensor                 * out_ids,
    void                          * stream);

/* 2b. Stage 1 calibrated approximate base logits (all words active, K_eff == K).
 *     out_base must be VSPARK_DTYPE_F16 or VSPARK_DTYPE_F32 of shape [N, V_pad]
 *     in wave-interleaved slot order.
 */
VSPARK_API vspark_status vspark_base_approx(
    const vspark_index  * index,
    const vspark_tensor * X,
    int32_t               act_bits,
    float                 clip_sigma,
    vspark_tensor       * out_base,
    void                * stream);

/* 3. Stage 2: Exact gather-GEMV rerank + per-row top-k.
 *    cand_ids: [N, M] I32 unique candidate token IDs per row (negative IDs ignored).
 *    row_k:    optional [N] per-row requested k_n (1 <= k_n <= k_max); NULL => all k_max.
 *    out_logits: [N, k_max] F32 sorted descending; unused entries [k_n..k_max-1] set to -INFINITY.
 *    out_ids:    [N, k_max] I32 sorted descending; unused entries [k_n..k_max-1] set to -1.
 */
VSPARK_API vspark_status vspark_gather_rerank(
    const vspark_tensor * W,
    const vspark_tensor * X,
    const vspark_tensor * cand_ids,
    const int32_t       * row_k,
    int32_t               k_max,
    const vspark_epilog * epilog,
    vspark_tensor       * out_logits,
    vspark_tensor       * out_ids,
    void                * stream);

/* 4. Joint additive head shortlist (e.g., DSpark Markov head: approx_base + delta_index * H + bias).
 *    approx_base: [N, V_pad] F16 or F32 calibrated base logits in wave-interleaved slot order.
 *    delta_index: 1-bit or 2-bit index aligned to the exact same V_pad and tile_rows.
 *    H:           [N, R] F32, F16, or BF16 residual activations.
 *    bias_perm:   optional [V_pad] pre-permuted F32 bias.
 *    out_ids:     [N, M] I32 candidate token IDs where M = r_per_wave * delta_index->n_waves.
 */
VSPARK_API vspark_status vspark_joint_shortlist(
    const vspark_tensor           * approx_base,
    const vspark_index            * delta_index,
    const vspark_tensor           * H,
    const float                   * bias_perm,
    const vspark_shortlist_params * params,
    vspark_tensor                 * out_ids,
    void                          * stream);

/* 4b. Joint additive Stage-2 exact gather-GEMV rerank:
 *     z[id] = W_base[id] . X[n] + W_delta[id] . H[n] (+ epilog)
 *     cand_ids: [N, M] I32 unique candidate token IDs per row (negative IDs ignored).
 */
VSPARK_API vspark_status vspark_joint_gather_rerank(
    const vspark_tensor * W_base,
    const vspark_tensor * X,
    const vspark_tensor * W_delta,
    const vspark_tensor * H,
    const vspark_tensor * cand_ids,
    const int32_t       * row_k,
    int32_t               k_max,
    const vspark_epilog * epilog,
    vspark_tensor       * out_logits,
    vspark_tensor       * out_ids,
    void                * stream);

/* Reference exact full-head GEMV + top-k (for verification and offline recall analysis) */
VSPARK_API vspark_status vspark_full_gemv_topk(
    const vspark_tensor * W,
    const vspark_tensor * X,
    const int32_t       * row_k,
    int32_t               k_max,
    const vspark_epilog * epilog,
    vspark_tensor       * out_logits,
    vspark_tensor       * out_ids);

/* Utility: dequantize arbitrary rows of W into F32 [n_rows, K] */
VSPARK_API vspark_status vspark_dequant_rows(
    const vspark_tensor * W,
    const int32_t       * row_ids,
    int32_t               n_rows,
    float               * out_f32);

#ifdef __cplusplus
}
#endif

#endif /* VSPARK_H */
