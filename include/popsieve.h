#ifndef POPSIEVE_H
#define POPSIEVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef POPSIEVE_BUILD_SHARED
#    define POPSIEVE_API __declspec(dllexport)
#  else
#    define POPSIEVE_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define POPSIEVE_API __attribute__((visibility("default")))
#  else
#    define POPSIEVE_API
#  endif
#endif

typedef enum popsieve_status {
    POPSIEVE_OK              = 0,
    POPSIEVE_ERR_INVALID_ARG = -1,
    POPSIEVE_ERR_UNSUPPORTED = -2,
    POPSIEVE_ERR_OOM         = -3,
    POPSIEVE_ERR_SHAPE       = -4
} popsieve_status;

typedef enum popsieve_dtype {
    POPSIEVE_DTYPE_F32  = 0,
    POPSIEVE_DTYPE_F16  = 1,
    POPSIEVE_DTYPE_BF16 = 2,
    POPSIEVE_DTYPE_Q4_0 = 3,
    POPSIEVE_DTYPE_Q8_0 = 4,
    POPSIEVE_DTYPE_Q4_K = 5,
    POPSIEVE_DTYPE_Q5_K = 6,
    POPSIEVE_DTYPE_Q6_K = 7,
    POPSIEVE_DTYPE_Q8_K = 8,
    POPSIEVE_DTYPE_I32  = 9
} popsieve_dtype;

typedef enum popsieve_energy_mode {
    POPSIEVE_ENERGY_FULL      = 0, /* Stream all n_words planes */
    POPSIEVE_ENERGY_DYNAMIC_X = 1, /* PopSieve default: per-micro-batch normalized X energy */
    POPSIEVE_ENERGY_STATIC_W  = 2, /* Gufo-style: load-time static W column energy */
    POPSIEVE_ENERGY_HYBRID    = 3  /* Dynamic X energy weighted by static W word energy */
} popsieve_energy_mode;

typedef struct popsieve_tensor {
    void        * data;
    popsieve_dtype  dtype;
    int32_t       rows;             /* V (weights) or N (activations/outputs) */
    int32_t       cols;             /* K (weights/activations) or M / k_max (outputs) */
    size_t        row_stride_bytes; /* 0 = tightly packed contiguous rows */
} popsieve_tensor;

typedef struct popsieve_config {
    int32_t  weight_bits;       /* 1 (sign) or 2 (symmetric odd {-3,-1,+1,+3}); 0 -> 1 */
    int32_t  tile_rows;         /* Wave/tile group size (power of 2, 32..1024); 0 -> 256 */
    int32_t  v_limit;           /* Active vocab upper bound (0 -> W->rows) */
    float    two_bit_tau_ratio; /* 2-bit threshold / mean(|w|); <=0 -> 1.2302f (Lloyd-Max) */
    int32_t  use_hadamard;      /* 0 = unrotated (default), 1 = orthogonal Walsh-Hadamard rotation */
    uint64_t hadamard_seed;     /* PRNG seed for Hadamard signs/perm; 0 -> deterministic default */
} popsieve_config;

typedef struct popsieve_shortlist_params {
    int32_t            act_bits;    /* 1..4 symmetric odd bitplanes; 0 -> 3 */
    int32_t            r_per_wave;  /* Top-r candidates kept per wave (1..16); 0 -> 2 */
    int32_t            max_words;   /* Active 32-dim word cap (0 = all words) */
    popsieve_energy_mode energy_mode; /* Word selection policy when max_words > 0 */
    float              clip_sigma;  /* Activation clip multiplier * rms; <=0 -> 1.96f (2b Had), 2.4f (3b Had), or 3.0f */
    int32_t            micro_batch; /* Dynamic energy chunk size; <=0 -> 8 */
} popsieve_shortlist_params;

typedef struct popsieve_epilog {
    const float * bias;        /* Optional [V] F32 bias added before scale/softcap */
    float         logit_scale; /* Multiplier applied before softcap; <=0 -> 1.0f */
    float         softcap;     /* If > 0: softcap * tanhf(z / softcap) */
} popsieve_epilog;

typedef struct popsieve_index {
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

    /* Optional orthogonal Walsh-Hadamard rotation (NULL when use_hadamard == 0) */
    int32_t   use_hadamard;
    int32_t   hadamard_block;     /* Largest power-of-2 dividing K */
    int32_t   hadamard_two_round; /* 1 when hadamard_block < K (2-round block-Hadamard + involution) */
    uint64_t  hadamard_seed;      /* Resolved deterministic seed for stateless fmix32 signs */
    float   * hadamard_d1;        /* [K] +/-1 signs for round 1 */
    int32_t * hadamard_perm;      /* [K] inter-round involution P(b,i)=((i-b)%n_blks,i) (NULL if 1-round) */
    float   * hadamard_d2;        /* [K] +/-1 signs for round 2 (NULL if single-round) */

    /* Diagnostics & calibration computed during index build */
    float row_norm_mean;   /* Mean of per-row L1 mean magnitude */
    float row_norm_cv;     /* Coefficient of variation (std / mean) of per-row L1 magnitude */
    float weight_kurtosis; /* Sample excess kurtosis (0 = Gaussian, >0 = heavy-tailed/outliers) */
    float score_gain;      /* Empirical unbiased logit gain sum(||w||^2) / sum(w_hat . w) (~1.57 1b, ~1.17 2b) */
} popsieve_index;

/* Helpers */
POPSIEVE_API popsieve_config           popsieve_default_config(void);
POPSIEVE_API popsieve_config           popsieve_recommended_config(void);
POPSIEVE_API popsieve_shortlist_params popsieve_default_shortlist_params(void);
POPSIEVE_API popsieve_shortlist_params popsieve_recommended_shortlist_params(const popsieve_index * index);
POPSIEVE_API popsieve_shortlist_params popsieve_adaptive_shortlist_params(
    const popsieve_index * index,
    int32_t                batch_n,
    int32_t                greedy);
POPSIEVE_API size_t                  popsieve_row_bytes(popsieve_dtype dtype, int32_t cols);
POPSIEVE_API const char            * popsieve_dtype_name(popsieve_dtype dtype);
POPSIEVE_API const char            * popsieve_status_str(popsieve_status status);

/* 1. Load-time index construction (1-bit or 2-bit wave-interleaved word-major table) */
POPSIEVE_API popsieve_status popsieve_build_index(
    const popsieve_tensor * W,
    const popsieve_config * cfg,
    popsieve_index        * out_index);

POPSIEVE_API void popsieve_free_index(popsieve_index * index);

/* Permute a [V] F32 bias array into wave-interleaved [V_pad] slot order for joint scoring */
POPSIEVE_API popsieve_status popsieve_permute_bias(
    const popsieve_index * index,
    const float        * bias,
    float              * out_bias_perm);

/* 2. Stage 1: Bit-sliced XOR+POPCNT shortlist
 *    out_ids must be POPSIEVE_DTYPE_I32 of shape [N, M] where M = r_per_wave * index->n_waves.
 *    X may be POPSIEVE_DTYPE_F32, POPSIEVE_DTYPE_F16, or POPSIEVE_DTYPE_BF16 of shape [N, K].
 */
POPSIEVE_API popsieve_status popsieve_shortlist(
    const popsieve_index            * index,
    const popsieve_tensor           * X,
    const popsieve_shortlist_params * params,
    popsieve_tensor                 * out_ids,
    void                          * stream);

/* 2b. Stage 1 calibrated approximate base logits (all words active, K_eff == K).
 *     out_base must be POPSIEVE_DTYPE_F16 or POPSIEVE_DTYPE_F32 of shape [N, V_pad]
 *     in wave-interleaved slot order.
 */
POPSIEVE_API popsieve_status popsieve_base_approx(
    const popsieve_index  * index,
    const popsieve_tensor * X,
    int32_t               act_bits,
    float                 clip_sigma,
    popsieve_tensor       * out_base,
    void                * stream);

/* 3. Stage 2: Exact gather-GEMV rerank + per-row top-k.
 *    cand_ids: [N, M] I32 unique candidate token IDs per row (negative IDs ignored).
 *    row_k:    optional [N] per-row requested k_n (1 <= k_n <= k_max); NULL => all k_max.
 *    out_logits: [N, k_max] F32 sorted descending; unused entries [k_n..k_max-1] set to -INFINITY.
 *    out_ids:    [N, k_max] I32 sorted descending; unused entries [k_n..k_max-1] set to -1.
 */
POPSIEVE_API popsieve_status popsieve_gather_rerank(
    const popsieve_tensor * W,
    const popsieve_tensor * X,
    const popsieve_tensor * cand_ids,
    const int32_t       * row_k,
    int32_t               k_max,
    const popsieve_epilog * epilog,
    popsieve_tensor       * out_logits,
    popsieve_tensor       * out_ids,
    void                * stream);

/* 4. Joint additive head shortlist (e.g., DSpark Markov head: approx_base + delta_index * H + bias).
 *    approx_base: [N, V_pad] F16 or F32 calibrated base logits in wave-interleaved slot order.
 *    delta_index: 1-bit or 2-bit index aligned to the exact same V_pad and tile_rows.
 *    H:           [N, R] F32, F16, or BF16 residual activations.
 *    bias_perm:   optional [V_pad] pre-permuted F32 bias.
 *    out_ids:     [N, M] I32 candidate token IDs where M = r_per_wave * delta_index->n_waves.
 */
POPSIEVE_API popsieve_status popsieve_joint_shortlist(
    const popsieve_tensor           * approx_base,
    const popsieve_index            * delta_index,
    const popsieve_tensor           * H,
    const float                   * bias_perm,
    const popsieve_shortlist_params * params,
    popsieve_tensor                 * out_ids,
    void                          * stream);

/* 4a. Gain-calibrated joint additive head shortlist:
 *     Applies unbiased empirical score_gain from base_index (~1.57x for 1b) and delta_index
 *     (~1.17x for 2b) so base_z, delta_z, and exact F32 bias_perm sum on the same logit scale.
 */
POPSIEVE_API popsieve_status popsieve_joint_shortlist_calibrated(
    const popsieve_tensor           * approx_base,
    const popsieve_index            * base_index,
    const popsieve_index            * delta_index,
    const popsieve_tensor           * H,
    const float                   * bias_perm,
    const popsieve_shortlist_params * params,
    popsieve_tensor                 * out_ids,
    void                          * stream);

/* 4b. Joint additive Stage-2 exact gather-GEMV rerank:
 *     z[id] = W_base[id] . X[n] + W_delta[id] . H[n] (+ epilog)
 *     cand_ids: [N, M] I32 unique candidate token IDs per row (negative IDs ignored).
 */
POPSIEVE_API popsieve_status popsieve_joint_gather_rerank(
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
    void                * stream);

/* Reference exact full-head GEMV + top-k (for verification and offline recall analysis) */
POPSIEVE_API popsieve_status popsieve_full_gemv_topk(
    const popsieve_tensor * W,
    const popsieve_tensor * X,
    const int32_t       * row_k,
    int32_t               k_max,
    const popsieve_epilog * epilog,
    popsieve_tensor       * out_logits,
    popsieve_tensor       * out_ids);

/* Utility: dequantize arbitrary rows of W into F32 [n_rows, K] */
POPSIEVE_API popsieve_status popsieve_dequant_rows(
    const popsieve_tensor * W,
    const int32_t       * row_ids,
    int32_t               n_rows,
    float               * out_f32);

/* Utility: apply the index's orthogonal Walsh-Hadamard rotation to n_rows F32 vectors [n_rows, K].
 * Works both out-of-place and in-place (in_vec == out_vec). Copies unchanged if !index->use_hadamard.
 */
POPSIEVE_API popsieve_status popsieve_hadamard_apply(
    const popsieve_index * index,
    const float          * in_vec,
    float                * out_vec,
    int32_t                n_rows);

#ifdef __cplusplus
}
#endif

#endif /* POPSIEVE_H */
