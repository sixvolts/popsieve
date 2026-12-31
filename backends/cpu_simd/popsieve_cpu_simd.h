#ifndef POPSIEVE_CPU_SIMD_H
#define POPSIEVE_CPU_SIMD_H

#include "popsieve.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Returns active SIMD backend name ("AVX2", "NEON", or "SCALAR"). */
const char * popsieve_cpu_simd_name(void);

/* Vectorized CPU Stage-1 shortlist (bit-exact with popsieve_shortlist).
 * Processes 8 vocab rows per step on x86-64 AVX2 (VPSHUFB popcount) or
 * 4 vocab rows per step on ARM64 NEON (vcntq_u8).
 */
popsieve_status popsieve_shortlist_cpu_simd(
    const popsieve_index            * index,
    const popsieve_tensor           * X,
    const popsieve_shortlist_params * params,
    popsieve_tensor                 * out_ids);

#ifdef __cplusplus
}
#endif

#endif /* POPSIEVE_CPU_SIMD_H */
