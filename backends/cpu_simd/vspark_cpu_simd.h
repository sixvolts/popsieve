#ifndef VSPARK_CPU_SIMD_H
#define VSPARK_CPU_SIMD_H

#include "vspark.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Returns active SIMD backend name ("AVX2", "NEON", or "SCALAR"). */
const char * vspark_cpu_simd_name(void);

/* Vectorized CPU Stage-1 shortlist (bit-exact with vspark_shortlist).
 * Processes 8 vocab rows per step on x86-64 AVX2 (VPSHUFB popcount) or
 * 4 vocab rows per step on ARM64 NEON (vcntq_u8).
 */
vspark_status vspark_shortlist_cpu_simd(
    const vspark_index            * index,
    const vspark_tensor           * X,
    const vspark_shortlist_params * params,
    vspark_tensor                 * out_ids);

#ifdef __cplusplus
}
#endif

#endif /* VSPARK_CPU_SIMD_H */
