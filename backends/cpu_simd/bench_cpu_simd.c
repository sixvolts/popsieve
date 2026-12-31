#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif

#include "popsieve.h"
#include "popsieve_cpu_simd.h"
#include "../../reference/popsieve_dequant.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng_s = 0x123456789ABCDEF0ULL;
static uint32_t rng_u32(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}
static float rng_f32(void) {
    return ((float)(rng_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int verify_parity(void) {
    const int32_t V = 1300;
    const int32_t K = 173; /* non-multiple of 32 */
    const int32_t N = 11;  /* > 8 to test multi-chunk micro-batching */

    float * W = (float *)malloc((size_t)V * (size_t)K * sizeof(float));
    float * X = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
    if (!W || !X) { free(W); free(X); return 1; }

    for (int32_t i = 0; i < V * K; ++i) W[i] = rng_f32() * (0.3f + 0.001f * (float)(i / K));
    for (int32_t i = 0; i < N * K; ++i) X[i] = rng_f32() * 2.5f;
    /* Edge-case rows: zero, NaN, +Inf */
    for (int32_t j = 0; j < K; ++j) X[8 * K + j] = 0.0f;
    X[9  * K + 3] = NAN;
    X[10 * K + 7] = INFINITY;

    popsieve_tensor tW = { W, POPSIEVE_DTYPE_F32, V, K, 0 };
    popsieve_tensor tX = { X, POPSIEVE_DTYPE_F32, N, K, 0 };

    popsieve_energy_mode modes[] = {
        POPSIEVE_ENERGY_FULL, POPSIEVE_ENERGY_DYNAMIC_X, POPSIEVE_ENERGY_STATIC_W, POPSIEVE_ENERGY_HYBRID
    };

    for (int wb = 1; wb <= 2; ++wb) {
        popsieve_config cfg = popsieve_default_config();
        cfg.weight_bits = wb;
        cfg.v_limit     = 1250;
        popsieve_index idx;
        if (popsieve_build_index(&tW, &cfg, &idx) != POPSIEVE_OK) return 1;

        for (int ab = 1; ab <= 4; ++ab) {
            for (int r = 1; r <= 2; ++r) {
                for (size_t mi = 0; mi < 4; ++mi) {
                    popsieve_shortlist_params p = popsieve_default_shortlist_params();
                    p.act_bits    = ab;
                    p.clip_sigma  = (ab == 4) ? 6.0f : 3.0f;
                    p.r_per_wave  = r;
                    p.energy_mode = modes[mi];
                    p.max_words   = (modes[mi] == POPSIEVE_ENERGY_FULL) ? 0 : 4;

                    int32_t M = p.r_per_wave * idx.n_waves;
                    int32_t * ref_ids  = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
                    int32_t * simd_ids = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
                    if (!ref_ids || !simd_ids) return 1;
                    popsieve_tensor t_ref  = { ref_ids,  POPSIEVE_DTYPE_I32, N, M, 0 };
                    popsieve_tensor t_simd = { simd_ids, POPSIEVE_DTYPE_I32, N, M, 0 };

                    if (popsieve_shortlist(&idx, &tX, &p, &t_ref, NULL) != POPSIEVE_OK) return 1;
                    if (popsieve_shortlist_cpu_simd(&idx, &tX, &p, &t_simd) != POPSIEVE_OK) return 1;

                    for (int32_t i = 0; i < N * M; ++i) {
                        if (ref_ids[i] != simd_ids[i]) {
                            fprintf(stderr, "PARITY FAIL wb=%d ab=%d r=%d em=%d idx=%d: ref=%d simd=%d\n",
                                    wb, ab, r, (int)modes[mi], i, ref_ids[i], simd_ids[i]);
                            return 1;
                        }
                    }
                    free(ref_ids);
                    free(simd_ids);
                }
            }
        }

        /* Also verify F16 & BF16 activation parity */
        uint16_t * xf16  = (uint16_t *)malloc((size_t)K * sizeof(uint16_t));
        uint16_t * xbf16 = (uint16_t *)malloc((size_t)K * sizeof(uint16_t));
        for (int32_t j = 0; j < K; ++j) {
            xf16[j]  = popsieve_fp32_to_fp16(X[j]);
            xbf16[j] = popsieve_fp32_to_bf16(X[j]);
        }
        popsieve_tensor t_f16  = { xf16,  POPSIEVE_DTYPE_F16,  1, K, 0 };
        popsieve_tensor t_bf16 = { xbf16, POPSIEVE_DTYPE_BF16, 1, K, 0 };
        int32_t M = 2 * idx.n_waves;
        int32_t * r1 = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        int32_t * s1 = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        popsieve_tensor tr1 = { r1, POPSIEVE_DTYPE_I32, 1, M, 0 };
        popsieve_tensor ts1 = { s1, POPSIEVE_DTYPE_I32, 1, M, 0 };
        popsieve_shortlist_params pf = popsieve_default_shortlist_params();
        if (popsieve_shortlist(&idx, &t_f16, &pf, &tr1, NULL) != POPSIEVE_OK) return 1;
        if (popsieve_shortlist_cpu_simd(&idx, &t_f16, &pf, &ts1) != POPSIEVE_OK) return 1;
        if (memcmp(r1, s1, (size_t)M * sizeof(int32_t)) != 0) return 1;
        if (popsieve_shortlist(&idx, &t_bf16, &pf, &tr1, NULL) != POPSIEVE_OK) return 1;
        if (popsieve_shortlist_cpu_simd(&idx, &t_bf16, &pf, &ts1) != POPSIEVE_OK) return 1;
        if (memcmp(r1, s1, (size_t)M * sizeof(int32_t)) != 0) return 1;
        free(r1); free(s1); free(xf16); free(xbf16);

        popsieve_free_index(&idx);
    }

    free(W);
    free(X);
    printf("PASS: CPU SIMD (%s) 100%% bit-exact parity vs C99 reference (1b/2b, 1..4b acts, full/dyn_x/static_w/hybrid, N=11, r=1..2, F16/BF16, zero/NaN/Inf, K=173)\n",
           popsieve_cpu_simd_name());
    return 0;
}

static int bench_shape(const char * label, int32_t V, int32_t K, int32_t N, int iters) {
    const int32_t Rw      = 256;
    const int32_t n_waves = (V + Rw - 1) / Rw;
    const int32_t V_pad   = n_waves * Rw;
    const int32_t n_words = (K + 31) / 32;

    size_t tbl_elems = (size_t)(n_words + 1) * (size_t)V_pad;
    uint32_t * sign_t  = (uint32_t *)malloc(tbl_elems * sizeof(uint32_t));
    uint32_t * mag_t   = (uint32_t *)malloc(tbl_elems * sizeof(uint32_t));
    float    * we      = (float *)malloc((size_t)n_words * sizeof(float));
    int32_t  * swo     = (int32_t *)malloc((size_t)n_words * sizeof(int32_t));
    float    * X       = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
    int32_t  * out_ids = (int32_t *)malloc((size_t)N * (size_t)(2 * n_waves) * sizeof(int32_t));
    if (!sign_t || !mag_t || !we || !swo || !X || !out_ids) {
        free(sign_t); free(mag_t); free(we); free(swo); free(X); free(out_ids);
        return 1;
    }

    for (size_t i = 0; i < tbl_elems; ++i) {
        sign_t[i] = rng_u32();
        mag_t[i]  = rng_u32() & rng_u32();
    }
    for (int32_t s = 0; s < V_pad; ++s) {
        float alpha = 0.05f;
        memcpy(&sign_t[(size_t)n_words * (size_t)V_pad + (size_t)s], &alpha, sizeof(float));
        mag_t[(size_t)n_words * (size_t)V_pad + (size_t)s] = (uint32_t)(K / 4);
    }
    for (int32_t w = 0; w < n_words; ++w) { we[w] = 1.0f; swo[w] = w; }
    for (int32_t i = 0; i < N * K; ++i) X[i] = rng_f32() * 2.0f;

    popsieve_index idx1 = {0};
    idx1.V = V; idx1.V_limit = V; idx1.V_pad = V_pad; idx1.K = K;
    idx1.n_words = n_words; idx1.n_waves = n_waves; idx1.tile_rows = Rw;
    idx1.weight_bits = 1; idx1.sign_table = sign_t; idx1.mag_table = NULL;
    idx1.word_w_energy = we; idx1.static_word_order = swo;

    popsieve_index idx2 = idx1;
    idx2.weight_bits = 2; idx2.mag_table = mag_t;

    int32_t M = 2 * n_waves;
    popsieve_tensor tX = { X, POPSIEVE_DTYPE_F32, N, K, 0 };
    popsieve_tensor tO = { out_ids, POPSIEVE_DTYPE_I32, N, M, 0 };

    printf("\n=== CPU Benchmark (%s): %s [V=%d, K=%d, N=%d] ===\n",
           popsieve_cpu_simd_name(), label, V, K, N);
    printf("| Config                  | Bytes/step | C99 Ref (ms) | %s SIMD (ms) | Speedup | Eff BW (GB/s) |\n",
           popsieve_cpu_simd_name());
    printf("| ----------------------- | ---------: | -----------: | ------------: | ------: | ------------: |\n");

    struct { const char * name; const popsieve_index * idx; int ab; float sig; int mw; } cfgs[] = {
        { "1b / 3b@3s / full",       &idx1, 3, 3.0f, 0 },
        { "1b / 4b@6s / full",       &idx1, 4, 6.0f, 0 },
        { "1b / 3b@3s / 50% dyn_x",  &idx1, 3, 3.0f, n_words / 2 },
        { "2b / 3b@3s / 50% dyn_x",  &idx2, 3, 3.0f, n_words / 2 },
        { "2b / 4b@6s / 50% dyn_x",  &idx2, 4, 6.0f, n_words / 2 },
        { "2b / 4b@6s / full",       &idx2, 4, 6.0f, 0 },
    };

    int rc = 0;
    for (size_t ci = 0; ci < sizeof(cfgs)/sizeof(cfgs[0]); ++ci) {
        popsieve_shortlist_params p = popsieve_default_shortlist_params();
        p.act_bits    = cfgs[ci].ab;
        p.clip_sigma  = cfgs[ci].sig;
        p.r_per_wave  = 2;
        p.max_words   = cfgs[ci].mw;
        p.energy_mode = (cfgs[ci].mw > 0) ? POPSIEVE_ENERGY_DYNAMIC_X : POPSIEVE_ENERGY_FULL;

        if (popsieve_shortlist(cfgs[ci].idx, &tX, &p, &tO, NULL) != POPSIEVE_OK ||
            popsieve_shortlist_cpu_simd(cfgs[ci].idx, &tX, &p, &tO) != POPSIEVE_OK) {
            rc = 1;
            break;
        }

        double t0 = now_ms();
        for (int it = 0; it < iters; ++it) {
            if (popsieve_shortlist(cfgs[ci].idx, &tX, &p, &tO, NULL) != POPSIEVE_OK) { rc = 1; break; }
        }
        double ref_ms = (now_ms() - t0) / (double)iters;

        t0 = now_ms();
        for (int it = 0; it < iters; ++it) {
            if (popsieve_shortlist_cpu_simd(cfgs[ci].idx, &tX, &p, &tO) != POPSIEVE_OK) { rc = 1; break; }
        }
        double simd_ms = (now_ms() - t0) / (double)iters;
        if (rc != 0) break;

        int32_t active_w = (cfgs[ci].mw > 0) ? cfgs[ci].mw : n_words;
        double bytes = (double)(active_w + 1) * (double)V_pad * 4.0 * (cfgs[ci].idx->weight_bits == 2 ? 2.0 : 1.0);
        double gbs = (bytes / 1e9) / (simd_ms / 1e3);

        printf("| %-23s | %7.1f MiB | %12.2f | %13.2f | %6.2fx | %13.1f |\n",
               cfgs[ci].name, bytes / (1024.0 * 1024.0), ref_ms, simd_ms, ref_ms / simd_ms, gbs);
    }

    free(sign_t); free(mag_t); free(we); free(swo); free(X); free(out_ids);
    return rc;
}

int main(int argc, char ** argv) {
    int parity_only = (argc >= 2 && strcmp(argv[1], "--parity-only") == 0);
    if (verify_parity() != 0) return 1;
    if (parity_only) return 0;
    if (bench_shape("Inkling-2-Mini", 201024, 2304, 1, 10) != 0) return 1;
    if (bench_shape("Qwen4-35B-A3B",  248320, 2048, 1, 10) != 0) return 1;
    if (bench_shape("Inkling-2-Mini", 201024, 2304, 8, 5)  != 0) return 1;
    return 0;
}
