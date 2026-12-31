#ifndef POPSIEVE_DEQUANT_H
#define POPSIEVE_DEQUANT_H

#include "popsieve.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Portable IEEE 754 binary16 <-> binary32 and bfloat16 -> binary32 conversions */

static inline uint32_t popsieve_f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float popsieve_u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float popsieve_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h & 0x7C00u) >> 10;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            /* Subnormal */
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        /* Inf or NaN */
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return popsieve_u32_to_f32(out);
}

static inline uint16_t popsieve_fp32_to_fp16(float f) {
    uint32_t u = popsieve_f32_to_u32(f);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;

    if (((u >> 23) & 0xFFu) == 0xFFu) {
        /* Inf / NaN */
        if (mant != 0) {
            return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)sign;
        }
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half  = (1u << (shift - 1));
        uint32_t rem   = mant & ((1u << shift) - 1u);
        uint32_t res   = mant >> shift;
        if (rem > half || (rem == half && (res & 1u))) {
            res++;
        }
        return (uint16_t)(sign | res);
    }
    /* Round to nearest even */
    uint32_t round_bit = mant & 0x00001FFFu;
    uint32_t h_mant    = mant >> 13;
    if (round_bit > 0x00001000u || (round_bit == 0x00001000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x0400u) {
            h_mant = 0;
            exp++;
            if (exp >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | h_mant);
}

static inline float popsieve_bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return popsieve_u32_to_f32(u);
}

static inline uint16_t popsieve_fp32_to_bf16(float f) {
    uint32_t u = popsieve_f32_to_u32(f);
    if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x007FFFFFu) != 0) {
        return (uint16_t)((u >> 16) | 0x0040u); /* quiet NaN */
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

/* GGML block layout constants (packed byte-exact, read via byte offsets for strict C99 alignment safety) */
#define POPSIEVE_QK4_0   32
#define POPSIEVE_SZ_Q4_0 18   /* 2B fp16 d + 16B qs */

#define POPSIEVE_QK8_0   32
#define POPSIEVE_SZ_Q8_0 34   /* 2B fp16 d + 32B qs */

#define POPSIEVE_QK_K    256
#define POPSIEVE_SZ_Q4_K 144  /* 2B d + 2B dmin + 12B scales + 128B qs */
#define POPSIEVE_SZ_Q5_K 176  /* 2B d + 2B dmin + 12B scales + 32B qh + 128B qs */
#define POPSIEVE_SZ_Q6_K 210  /* 128B ql + 64B qh + 16B scales + 2B d */
#define POPSIEVE_SZ_Q8_K 292  /* 4B d + 256B qs + 32B bsums */

static inline uint16_t popsieve_read_u16_le(const uint8_t * p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t popsieve_read_u32_le(const uint8_t * p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void popsieve_get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

static inline int popsieve_dtype_block_elems(popsieve_dtype dtype) {
    switch (dtype) {
        case POPSIEVE_DTYPE_F32:
        case POPSIEVE_DTYPE_F16:
        case POPSIEVE_DTYPE_BF16:
        case POPSIEVE_DTYPE_I32:  return 1;
        case POPSIEVE_DTYPE_Q4_0: return POPSIEVE_QK4_0;
        case POPSIEVE_DTYPE_Q8_0: return POPSIEVE_QK8_0;
        case POPSIEVE_DTYPE_Q4_K:
        case POPSIEVE_DTYPE_Q5_K:
        case POPSIEVE_DTYPE_Q6_K:
        case POPSIEVE_DTYPE_Q8_K: return POPSIEVE_QK_K;
        default:                return 0;
    }
}

static inline size_t popsieve_dtype_block_bytes(popsieve_dtype dtype) {
    switch (dtype) {
        case POPSIEVE_DTYPE_F32:  return 4;
        case POPSIEVE_DTYPE_F16:  return 2;
        case POPSIEVE_DTYPE_BF16: return 2;
        case POPSIEVE_DTYPE_I32:  return 4;
        case POPSIEVE_DTYPE_Q4_0: return POPSIEVE_SZ_Q4_0;
        case POPSIEVE_DTYPE_Q8_0: return POPSIEVE_SZ_Q8_0;
        case POPSIEVE_DTYPE_Q4_K: return POPSIEVE_SZ_Q4_K;
        case POPSIEVE_DTYPE_Q5_K: return POPSIEVE_SZ_Q5_K;
        case POPSIEVE_DTYPE_Q6_K: return POPSIEVE_SZ_Q6_K;
        case POPSIEVE_DTYPE_Q8_K: return POPSIEVE_SZ_Q8_K;
        default:                return 0;
    }
}

static inline int popsieve_dequant_row(const void * src, popsieve_dtype dtype, int32_t K, float * dst) {
    const uint8_t * p = (const uint8_t *)src;
    switch (dtype) {
        case POPSIEVE_DTYPE_F32: {
            memcpy(dst, src, (size_t)K * sizeof(float));
            return 1;
        }
        case POPSIEVE_DTYPE_F16: {
            for (int32_t i = 0; i < K; ++i) {
                dst[i] = popsieve_fp16_to_fp32(popsieve_read_u16_le(p + (size_t)i * 2));
            }
            return 1;
        }
        case POPSIEVE_DTYPE_BF16: {
            for (int32_t i = 0; i < K; ++i) {
                dst[i] = popsieve_bf16_to_fp32(popsieve_read_u16_le(p + (size_t)i * 2));
            }
            return 1;
        }
        case POPSIEVE_DTYPE_Q4_0: {
            if (K % POPSIEVE_QK4_0 != 0) return 0;
            int32_t nb = K / POPSIEVE_QK4_0;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + (size_t)b * POPSIEVE_SZ_Q4_0;
                float d = popsieve_fp16_to_fp32(popsieve_read_u16_le(blk));
                const uint8_t * qs = blk + 2;
                float * y = dst + (size_t)b * POPSIEVE_QK4_0;
                for (int j = 0; j < 16; ++j) {
                    int x0 = (int)(qs[j] & 0x0Fu) - 8;
                    int x1 = (int)(qs[j] >> 4)    - 8;
                    y[j]      = (float)x0 * d;
                    y[j + 16] = (float)x1 * d;
                }
            }
            return 1;
        }
        case POPSIEVE_DTYPE_Q8_0: {
            if (K % POPSIEVE_QK8_0 != 0) return 0;
            int32_t nb = K / POPSIEVE_QK8_0;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + (size_t)b * POPSIEVE_SZ_Q8_0;
                float d = popsieve_fp16_to_fp32(popsieve_read_u16_le(blk));
                const int8_t * qs = (const int8_t *)(blk + 2);
                float * y = dst + (size_t)b * POPSIEVE_QK8_0;
                for (int j = 0; j < 32; ++j) {
                    y[j] = (float)qs[j] * d;
                }
            }
            return 1;
        }
        case POPSIEVE_DTYPE_Q4_K: {
            if (K % POPSIEVE_QK_K != 0) return 0;
            int32_t nb = K / POPSIEVE_QK_K;
            float * y = dst;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + (size_t)b * POPSIEVE_SZ_Q4_K;
                float d    = popsieve_fp16_to_fp32(popsieve_read_u16_le(blk + 0));
                float dmin = popsieve_fp16_to_fp32(popsieve_read_u16_le(blk + 2));
                const uint8_t * scales = blk + 4;
                const uint8_t * q      = blk + 16;
                int is = 0;
                for (int j = 0; j < POPSIEVE_QK_K; j += 64) {
                    uint8_t sc, m;
                    popsieve_get_scale_min_k4(is + 0, scales, &sc, &m);
                    float d1 = d * (float)sc, m1 = dmin * (float)m;
                    popsieve_get_scale_min_k4(is + 1, scales, &sc, &m);
                    float d2 = d * (float)sc, m2 = dmin * (float)m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0x0Fu) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)    - m2;
                    q += 32;
                    is += 2;
                }
            }
            return 1;
        }
        case POPSIEVE_DTYPE_Q5_K: {
            if (K % POPSIEVE_QK_K != 0) return 0;
            int32_t nb = K / POPSIEVE_QK_K;
            float * y = dst;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + (size_t)b * POPSIEVE_SZ_Q5_K;
                float d    = popsieve_fp16_to_fp32(popsieve_read_u16_le(blk + 0));
                float dmin = popsieve_fp16_to_fp32(popsieve_read_u16_le(blk + 2));
                const uint8_t * scales = blk + 4;
                const uint8_t * qh     = blk + 16;
                const uint8_t * ql     = blk + 48;
                int is = 0;
                uint8_t u1 = 1u, u2 = 2u;
                for (int j = 0; j < POPSIEVE_QK_K; j += 64) {
                    uint8_t sc, m;
                    popsieve_get_scale_min_k4(is + 0, scales, &sc, &m);
                    float d1 = d * (float)sc, m1 = dmin * (float)m;
                    popsieve_get_scale_min_k4(is + 1, scales, &sc, &m);
                    float d2 = d * (float)sc, m2 = dmin * (float)m;
                    for (int l = 0; l < 32; ++l) {
                        int qv = (int)(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                        *y++ = d1 * (float)qv - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        int qv = (int)(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                        *y++ = d2 * (float)qv - m2;
                    }
                    ql += 32;
                    is += 2;
                    u1 = (uint8_t)(u1 << 2);
                    u2 = (uint8_t)(u2 << 2);
                }
            }
            return 1;
        }
        case POPSIEVE_DTYPE_Q6_K: {
            if (K % POPSIEVE_QK_K != 0) return 0;
            int32_t nb = K / POPSIEVE_QK_K;
            float * y = dst;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + (size_t)b * POPSIEVE_SZ_Q6_K;
                const uint8_t * ql = blk + 0;
                const uint8_t * qh = blk + 128;
                const int8_t  * sc = (const int8_t *)(blk + 192);
                float d = popsieve_fp16_to_fp32(popsieve_read_u16_le(blk + 208));
                for (int n = 0; n < POPSIEVE_QK_K; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = (int)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = (int)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                        y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                        y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                        y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return 1;
        }
        case POPSIEVE_DTYPE_Q8_K: {
            if (K % POPSIEVE_QK_K != 0) return 0;
            int32_t nb = K / POPSIEVE_QK_K;
            float * y = dst;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + (size_t)b * POPSIEVE_SZ_Q8_K;
                float d = popsieve_u32_to_f32(popsieve_read_u32_le(blk + 0));
                const int8_t * qs = (const int8_t *)(blk + 4);
                for (int j = 0; j < POPSIEVE_QK_K; ++j) {
                    *y++ = d * (float)qs[j];
                }
            }
            return 1;
        }
        default:
            return 0;
    }
}

static inline float popsieve_dot_row_f32(const void * row_src, popsieve_dtype dtype, int32_t K, const float * x, float * scratch) {
    if (dtype == POPSIEVE_DTYPE_F32 && (((uintptr_t)row_src) % sizeof(float)) == 0) {
        const float * w = (const float *)row_src;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int32_t i = 0;
        for (; i + 4 <= K; i += 4) {
            acc0 += w[i + 0] * x[i + 0];
            acc1 += w[i + 1] * x[i + 1];
            acc2 += w[i + 2] * x[i + 2];
            acc3 += w[i + 3] * x[i + 3];
        }
        float acc = (acc0 + acc1) + (acc2 + acc3);
        for (; i < K; ++i) acc += w[i] * x[i];
        return acc;
    }
    /* Dequantize (or aligned memcpy for unaligned F32) into thread-local scratch and dot */
    if (!popsieve_dequant_row(row_src, dtype, K, scratch)) {
        return 0.0f;
    }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int32_t i = 0;
    for (; i + 4 <= K; i += 4) {
        acc0 += scratch[i + 0] * x[i + 0];
        acc1 += scratch[i + 1] * x[i + 1];
        acc2 += scratch[i + 2] * x[i + 2];
        acc3 += scratch[i + 3] * x[i + 3];
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);
    for (; i < K; ++i) acc += scratch[i] * x[i];
    return acc;
}

#endif /* POPSIEVE_DEQUANT_H */
