#ifndef POPSIEVE_HIP_H
#define POPSIEVE_HIP_H

#include "popsieve.h"
#include <hip/hip_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct popsieve_hip_index {
    int32_t    V;
    int32_t    V_limit;
    int32_t    V_pad;
    int32_t    K;
    int32_t    n_words;
    int32_t    n_waves;
    int32_t    tile_rows; /* Must be 256 for this HIP PoC */
    int32_t    weight_bits;
    int32_t    waves_per_blk; /* Cached 256 / device warpSize from upload time */
    size_t     index_bytes;

    uint32_t * d_sign_table;
    uint32_t * d_mag_table;
    float    * d_word_w_energy;
    int32_t  * d_static_word_order;

    /* Optional orthogonal Walsh-Hadamard rotation on GPU (NULL when use_hadamard == 0) */
    int32_t    use_hadamard;
    int32_t    hadamard_block;
    int32_t    hadamard_two_round;
    int32_t    hadamard_stateless; /* 1 when d1/perm/d2 match stateless fmix32 + involution (0 VRAM metadata) */
    uint64_t   hadamard_seed;
    float    * d_hadamard_d1;
    int32_t  * d_hadamard_perm;
    float    * d_hadamard_d2;
    float    * d_x_rot;        /* [8 * K] rotated activation scratch */
    float    * d_x_rot_tmp;    /* [8 * K] intermediate scratch when two_round == 1 && !hadamard_stateless */

    /* Scratch buffers for zero-alloc per-step Stage-1 prep (up to 8-row micro-batch) */
    uint32_t * d_x_inv;        /* [8 * 4 * n_words] */
    float    * d_deltas;       /* [8] */
    float    * d_word_e;       /* [8 * n_words] per-row normalized word energy */
    int32_t  * d_active_words; /* [n_words] */
} popsieve_hip_index;

popsieve_status popsieve_hip_upload_index(
    const popsieve_index * host_idx,
    popsieve_hip_index   * out_dev);

void popsieve_hip_free_index(popsieve_hip_index * dev_idx);

/* Stage 1 on GPU (bit-exact with C99 popsieve_shortlist for tile_rows=256,
 * act_bits in 2..4, r_per_wave in 1..2, n_words <= 512 / K <= 16,384).
 * d_X:       device [N, K] F32 activations
 * d_out_ids: device [N, r_per_wave * n_waves] I32 candidate IDs
 */
popsieve_status popsieve_hip_shortlist(
    const popsieve_hip_index        * idx,
    const float                   * d_X,
    int32_t                         N,
    const popsieve_shortlist_params * params,
    int32_t                       * d_out_ids,
    hipStream_t                     stream);

/* Stage 2 exact gather-GEMV + top-k on GPU (supports Q8_0 and F32 weights).
 * d_W:          device [V, K] Q8_0 or F32 weights
 * d_X:          device [N, K] F32 activations
 * d_cand_ids:   device [N, M] I32 candidate token IDs
 * d_cand_scores: device scratch [N, M] F32 (caller-provided for zero-alloc benchmarks)
 * d_out_logits: device [N, k_max] F32 exact sorted logits
 * d_out_ids:    device [N, k_max] I32 exact sorted token IDs
 */
popsieve_status popsieve_hip_gather_rerank(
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
    hipStream_t     stream);

#ifdef __cplusplus
}
#endif

#endif /* POPSIEVE_HIP_H */
