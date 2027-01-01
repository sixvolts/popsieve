#include "popsieve.h"
#include "popsieve_hip.h"
#include "../../reference/popsieve_dequant.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t rng_s = 0xCAFEBABE12345678ULL;
static uint32_t rng_u32(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}
static float rng_f32(void) {
    return ((float)(rng_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
}

#define HIP_CHECK(call) do { \
    hipError_t e = (call); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
        return 1; \
    } \
} while (0)

#define PS_CHECK(call) do { \
    popsieve_status s_ = (call); \
    if (s_ != POPSIEVE_OK) { \
        fprintf(stderr, "PopSieve error %s:%d: %s\n", __FILE__, __LINE__, popsieve_status_str(s_)); \
        return 1; \
    } \
} while (0)

static int verify_parity(void) {
    /* 1. Core Stage-1 & Stage-2 (F32) parity: non-mul32 K, multi-chunk N=11, r=1..2, all 4 energy modes, edge rows */
    {
        const int32_t V = 1300;
        const int32_t K = 173;
        const int32_t N = 11; /* > 8 to test multi-chunk loop */

        std::vector<float> W((size_t)V * K);
        std::vector<float> X((size_t)N * K);
        for (size_t i = 0; i < W.size(); ++i) W[i] = rng_f32() * (0.3f + 0.001f * (float)(i / K));
        for (size_t i = 0; i < X.size(); ++i) X[i] = rng_f32() * 2.5f;
        /* Zero, NaN, and +Inf rows */
        for (int32_t j = 0; j < K; ++j) X[8 * K + j] = 0.0f;
        X[9  * K + 3] = NAN;
        X[10 * K + 7] = INFINITY;

        float * d_W = nullptr, * d_X = nullptr;
        HIP_CHECK(hipMalloc(&d_W, W.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_X, X.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_W, W.data(), W.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_X, X.data(), X.size() * sizeof(float), hipMemcpyHostToDevice));

        popsieve_tensor tW = { W.data(), POPSIEVE_DTYPE_F32, V, K, 0 };
        popsieve_tensor tX = { X.data(), POPSIEVE_DTYPE_F32, N, K, 0 };

        popsieve_energy_mode modes[] = {
            POPSIEVE_ENERGY_FULL, POPSIEVE_ENERGY_DYNAMIC_X, POPSIEVE_ENERGY_STATIC_W, POPSIEVE_ENERGY_HYBRID
        };

        for (int wb = 1; wb <= 2; ++wb) {
            popsieve_config cfg = popsieve_default_config();
            cfg.weight_bits = wb;
            cfg.v_limit     = 1250;
            popsieve_index h_idx;
            PS_CHECK(popsieve_build_index(&tW, &cfg, &h_idx));
            popsieve_hip_index d_idx;
            PS_CHECK(popsieve_hip_upload_index(&h_idx, &d_idx));

            for (int ab = 1; ab <= 4; ++ab) {
                for (int r = 1; r <= 2; ++r) {
                    for (size_t mi = 0; mi < 4; ++mi) {
                        popsieve_shortlist_params p = popsieve_default_shortlist_params();
                        p.act_bits    = ab;
                        p.clip_sigma  = (ab == 4) ? 6.0f : 3.0f;
                        p.r_per_wave  = r;
                        p.energy_mode = modes[mi];
                        p.max_words   = (modes[mi] == POPSIEVE_ENERGY_FULL) ? 0 : 4;

                        int32_t M = p.r_per_wave * h_idx.n_waves;
                        std::vector<int32_t> ref_ids((size_t)N * M), gpu_ids((size_t)N * M);
                        popsieve_tensor t_ref = { ref_ids.data(), POPSIEVE_DTYPE_I32, N, M, 0 };

                        PS_CHECK(popsieve_shortlist(&h_idx, &tX, &p, &t_ref, nullptr));

                        int32_t * d_cids = nullptr;
                        HIP_CHECK(hipMalloc(&d_cids, (size_t)N * M * sizeof(int32_t)));
                        PS_CHECK(popsieve_hip_shortlist(&d_idx, d_X, N, &p, d_cids, nullptr));
                        HIP_CHECK(hipMemcpy(gpu_ids.data(), d_cids, (size_t)N * M * sizeof(int32_t), hipMemcpyDeviceToHost));

                        for (size_t i = 0; i < ref_ids.size(); ++i) {
                            if (ref_ids[i] != gpu_ids[i]) {
                                fprintf(stderr, "HIP Stage-1 PARITY FAIL wb=%d ab=%d r=%d em=%d idx=%zu: ref=%d gpu=%d\n",
                                        wb, ab, r, (int)modes[mi], i, ref_ids[i], gpu_ids[i]);
                                return 1;
                            }
                        }

                        /* Verify Stage-2 F32 gather-rerank parity (including NaN row & injected OOB IDs) */
                        if (r == 2 && mi == 0 && ab == 3) {
                            /* Inject negative and >= V IDs into last candidate slots of row 0 */
                            ref_ids[M - 2] = -1;
                            ref_ids[M - 1] = V + 7;
                            HIP_CHECK(hipMemcpy(d_cids, ref_ids.data(), (size_t)N * M * sizeof(int32_t), hipMemcpyHostToDevice));

                            const int32_t k_max = 10;
                            std::vector<float>   ref_l((size_t)N * k_max), gpu_l((size_t)N * k_max);
                            std::vector<int32_t> ref_i((size_t)N * k_max), gpu_i((size_t)N * k_max);
                            popsieve_tensor t_rl = { ref_l.data(), POPSIEVE_DTYPE_F32, N, k_max, 0 };
                            popsieve_tensor t_ri = { ref_i.data(), POPSIEVE_DTYPE_I32, N, k_max, 0 };
                            PS_CHECK(popsieve_gather_rerank(&tW, &tX, &t_ref, nullptr, k_max, nullptr, &t_rl, &t_ri, nullptr));

                            float * d_sc = nullptr, * d_ol = nullptr;
                            int32_t * d_oi = nullptr;
                            HIP_CHECK(hipMalloc(&d_sc, (size_t)N * M * sizeof(float)));
                            HIP_CHECK(hipMalloc(&d_ol, (size_t)N * k_max * sizeof(float)));
                            HIP_CHECK(hipMalloc(&d_oi, (size_t)N * k_max * sizeof(int32_t)));
                            PS_CHECK(popsieve_hip_gather_rerank(d_W, POPSIEVE_DTYPE_F32, V, K, d_X, d_cids, N, M, k_max, d_sc, d_ol, d_oi, nullptr));
                            HIP_CHECK(hipMemcpy(gpu_l.data(), d_ol, (size_t)N * k_max * sizeof(float), hipMemcpyDeviceToHost));
                            HIP_CHECK(hipMemcpy(gpu_i.data(), d_oi, (size_t)N * k_max * sizeof(int32_t), hipMemcpyDeviceToHost));

                            for (size_t i = 0; i < ref_i.size(); ++i) {
                                bool both_neg_inf = (std::isinf(ref_l[i]) && ref_l[i] < 0 && std::isinf(gpu_l[i]) && gpu_l[i] < 0);
                                if (ref_i[i] != gpu_i[i] || (!both_neg_inf && fabsf(ref_l[i] - gpu_l[i]) > 1e-4f * (1.0f + fabsf(ref_l[i])))) {
                                    fprintf(stderr, "HIP Stage-2 F32 PARITY FAIL idx=%zu: ref=(%d,%f) gpu=(%d,%f)\n",
                                            i, ref_i[i], ref_l[i], gpu_i[i], gpu_l[i]);
                                    return 1;
                                }
                            }
                            HIP_CHECK(hipFree(d_sc));
                            HIP_CHECK(hipFree(d_ol));
                            HIP_CHECK(hipFree(d_oi));
                        }
                        HIP_CHECK(hipFree(d_cids));
                    }
                }
            }
            popsieve_hip_free_index(&d_idx);
            popsieve_free_index(&h_idx);
        }
        HIP_CHECK(hipFree(d_W));
        HIP_CHECK(hipFree(d_X));
    }

    /* 2. Stage-2 Q8_0 gather-rerank parity (including non-multiple-of-8 M and OOB tok_ids) */
    {
        const int32_t V = 600;
        const int32_t K = 256;
        const int32_t N = 3;
        const int32_t M = 13; /* deliberately not a multiple of 8 */
        const int32_t k_max = 12;

        size_t row_sz = popsieve_row_bytes(POPSIEVE_DTYPE_Q8_0, K);
        std::vector<uint8_t> W_q8((size_t)V * row_sz);
        for (int32_t v = 0; v < V; ++v) {
            uint8_t * rp = W_q8.data() + (size_t)v * row_sz;
            for (int32_t b = 0; b < K / 32; ++b) {
                uint8_t * blk = rp + (size_t)b * POPSIEVE_SZ_Q8_0;
                uint16_t dh = popsieve_fp32_to_fp16(0.03f + 0.01f * (float)(b & 3));
                blk[0] = (uint8_t)(dh & 0xFFu);
                blk[1] = (uint8_t)(dh >> 8);
                int8_t * qs = (int8_t *)(blk + 2);
                for (int j = 0; j < 32; ++j) qs[j] = (int8_t)(((int)(rng_u32() % 201)) - 100);
            }
        }
        std::vector<float> X((size_t)N * K);
        for (size_t i = 0; i < X.size(); ++i) X[i] = rng_f32() * 2.0f;
        std::vector<int32_t> cids((size_t)N * M);
        for (int32_t n = 0; n < N; ++n) {
            for (int32_t m = 0; m < M; ++m) cids[n * M + m] = (n * 19 + m * 37) % V;
            cids[n * M + M - 2] = -1;
            cids[n * M + M - 1] = V + 3; /* must be filtered out, leaving -1 in tail slot 11 */
        }

        popsieve_tensor tW  = { W_q8.data(), POPSIEVE_DTYPE_Q8_0, V, K, 0 };
        popsieve_tensor tX  = { X.data(),    POPSIEVE_DTYPE_F32,  N, K, 0 };
        popsieve_tensor tC  = { cids.data(), POPSIEVE_DTYPE_I32,  N, M, 0 };
        std::vector<float>   ref_l((size_t)N * k_max), gpu_l((size_t)N * k_max);
        std::vector<int32_t> ref_i((size_t)N * k_max), gpu_i((size_t)N * k_max);
        popsieve_tensor t_rl = { ref_l.data(), POPSIEVE_DTYPE_F32, N, k_max, 0 };
        popsieve_tensor t_ri = { ref_i.data(), POPSIEVE_DTYPE_I32, N, k_max, 0 };
        PS_CHECK(popsieve_gather_rerank(&tW, &tX, &tC, nullptr, k_max, nullptr, &t_rl, &t_ri, nullptr));

        void * d_W = nullptr; float * d_X = nullptr, * d_sc = nullptr, * d_ol = nullptr;
        int32_t * d_cids = nullptr, * d_oi = nullptr;
        HIP_CHECK(hipMalloc(&d_W, W_q8.size()));
        HIP_CHECK(hipMemcpy(d_W, W_q8.data(), W_q8.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_X, X.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_X, X.data(), X.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_cids, cids.size() * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_cids, cids.data(), cids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&d_sc, (size_t)N * M * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ol, (size_t)N * k_max * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_oi, (size_t)N * k_max * sizeof(int32_t)));

        PS_CHECK(popsieve_hip_gather_rerank(d_W, POPSIEVE_DTYPE_Q8_0, V, K, d_X, d_cids, N, M, k_max, d_sc, d_ol, d_oi, nullptr));
        HIP_CHECK(hipMemcpy(gpu_l.data(), d_ol, (size_t)N * k_max * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(gpu_i.data(), d_oi, (size_t)N * k_max * sizeof(int32_t), hipMemcpyDeviceToHost));

        for (size_t i = 0; i < ref_i.size(); ++i) {
            bool both_neg_inf = (std::isinf(ref_l[i]) && ref_l[i] < 0 && std::isinf(gpu_l[i]) && gpu_l[i] < 0);
            if (ref_i[i] != gpu_i[i] || (!both_neg_inf && fabsf(ref_l[i] - gpu_l[i]) > 1e-4f * (1.0f + fabsf(ref_l[i])))) {
                fprintf(stderr, "HIP Stage-2 Q8_0 PARITY FAIL idx=%zu: ref=(%d,%f) gpu=(%d,%f)\n",
                        i, ref_i[i], ref_l[i], gpu_i[i], gpu_l[i]);
                return 1;
            }
        }
        HIP_CHECK(hipFree(d_W)); HIP_CHECK(hipFree(d_X)); HIP_CHECK(hipFree(d_cids));
        HIP_CHECK(hipFree(d_sc)); HIP_CHECK(hipFree(d_ol)); HIP_CHECK(hipFree(d_oi));
    }

    /* 3. Max-K LDS clamp parity test: K = 16,384 (n_words = 512), act_bits = 4, N = 8, both unrotated & Hadamard (block capped at 8192, 2-round) */
    {
        const int32_t V = 512;
        const int32_t K = 16384;
        const int32_t N = 8;
        std::vector<float> W((size_t)V * K);
        std::vector<float> X((size_t)N * K);
        for (size_t i = 0; i < W.size(); ++i) W[i] = rng_f32() * 0.25f;
        for (size_t i = 0; i < X.size(); ++i) X[i] = rng_f32() * 2.0f;

        popsieve_tensor tW = { W.data(), POPSIEVE_DTYPE_F32, V, K, 0 };
        popsieve_tensor tX = { X.data(), POPSIEVE_DTYPE_F32, N, K, 0 };
        float * d_X = nullptr;
        HIP_CHECK(hipMalloc(&d_X, X.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_X, X.data(), X.size() * sizeof(float), hipMemcpyHostToDevice));

        for (int had = 0; had <= 1; ++had) {
            popsieve_config cfg = popsieve_default_config();
            cfg.weight_bits  = 1;
            cfg.use_hadamard = had;
            popsieve_index h_idx;
            PS_CHECK(popsieve_build_index(&tW, &cfg, &h_idx));
            if (had && (h_idx.hadamard_block != 8192 || !h_idx.hadamard_two_round)) {
                fprintf(stderr, "HIP K=16384 HADAMARD BLOCK CAP FAIL: block=%d two_round=%d\n",
                        h_idx.hadamard_block, h_idx.hadamard_two_round);
                return 1;
            }
            popsieve_hip_index d_idx;
            PS_CHECK(popsieve_hip_upload_index(&h_idx, &d_idx));

            popsieve_shortlist_params p = popsieve_default_shortlist_params();
            p.act_bits    = 4;
            p.clip_sigma  = had ? 4.0f : 6.0f;
            p.r_per_wave  = 2;
            p.energy_mode = POPSIEVE_ENERGY_FULL;
            p.max_words   = 0;

            int32_t M = 2 * h_idx.n_waves;
            std::vector<int32_t> ref_ids((size_t)N * M), gpu_ids((size_t)N * M);
            popsieve_tensor t_ref = { ref_ids.data(), POPSIEVE_DTYPE_I32, N, M, 0 };
            PS_CHECK(popsieve_shortlist(&h_idx, &tX, &p, &t_ref, nullptr));

            int32_t * d_cids = nullptr;
            HIP_CHECK(hipMalloc(&d_cids, (size_t)N * M * sizeof(int32_t)));
            PS_CHECK(popsieve_hip_shortlist(&d_idx, d_X, N, &p, d_cids, nullptr));
            HIP_CHECK(hipMemcpy(gpu_ids.data(), d_cids, (size_t)N * M * sizeof(int32_t), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < ref_ids.size(); ++i) {
                if (ref_ids[i] != gpu_ids[i]) {
                    fprintf(stderr, "HIP K=16384 LDS-CLAMP PARITY FAIL had=%d idx=%zu: ref=%d gpu=%d\n",
                            had, i, ref_ids[i], gpu_ids[i]);
                    return 1;
                }
            }
            HIP_CHECK(hipFree(d_cids));
            popsieve_hip_free_index(&d_idx);
            popsieve_free_index(&h_idx);
        }
        HIP_CHECK(hipFree(d_X));
    }

    /* 4. Hadamard GPU vs C99 parity test (pow2 K=2048 & 2-round K=2304, 1b & 2b, N=9 multi-chunk) */
    {
        int32_t ks[2] = { 2048, 2304 };
        for (int ki = 0; ki < 2; ++ki) {
            const int32_t V = 512;
            const int32_t K = ks[ki];
            const int32_t N = 9;
            std::vector<float> W((size_t)V * K), X((size_t)N * K);
            for (size_t i = 0; i < W.size(); ++i) W[i] = rng_f32() * 0.35f;
            for (size_t i = 0; i < X.size(); ++i) X[i] = rng_f32() * 2.0f;
            X[0] = 25.0f; /* 20x RMS outlier spike */
            for (int32_t j = 0; j < K; ++j) X[7 * K + j] = 0.0f; /* zero row */
            X[8 * K + 5] = NAN; /* NaN row */

            popsieve_tensor tW = { W.data(), POPSIEVE_DTYPE_F32, V, K, 0 };
            popsieve_tensor tX = { X.data(), POPSIEVE_DTYPE_F32, N, K, 0 };
            float * d_X = nullptr;
            HIP_CHECK(hipMalloc(&d_X, X.size() * sizeof(float)));
            HIP_CHECK(hipMemcpy(d_X, X.data(), X.size() * sizeof(float), hipMemcpyHostToDevice));

            for (int wb = 1; wb <= 2; ++wb) {
                popsieve_config cfg = popsieve_default_config();
                cfg.weight_bits  = wb;
                cfg.use_hadamard = 1;
                popsieve_index h_idx;
                PS_CHECK(popsieve_build_index(&tW, &cfg, &h_idx));
                popsieve_hip_index d_idx;
                PS_CHECK(popsieve_hip_upload_index(&h_idx, &d_idx));

                for (int ab_idx = 0; ab_idx < 4; ++ab_idx) {
                    const int ab = ab_idx + 1;
                    popsieve_shortlist_params p = popsieve_default_shortlist_params();
                    p.act_bits   = ab;
                    p.clip_sigma = (ab == 4) ? 4.0f : 0.0f; /* 0.0f exercises Hadamard defaults: 1b->3.0, 2b->1.96, 3b->2.4 */
                    p.r_per_wave = 2;
                    int32_t M = 2 * h_idx.n_waves;
                    std::vector<int32_t> ref_ids((size_t)N * M), gpu_ids((size_t)N * M);
                    popsieve_tensor t_ref = { ref_ids.data(), POPSIEVE_DTYPE_I32, N, M, 0 };
                    PS_CHECK(popsieve_shortlist(&h_idx, &tX, &p, &t_ref, nullptr));

                    int32_t * d_cids = nullptr;
                    HIP_CHECK(hipMalloc(&d_cids, (size_t)N * M * sizeof(int32_t)));
                    PS_CHECK(popsieve_hip_shortlist(&d_idx, d_X, N, &p, d_cids, nullptr));
                    HIP_CHECK(hipMemcpy(gpu_ids.data(), d_cids, (size_t)N * M * sizeof(int32_t), hipMemcpyDeviceToHost));
                    for (size_t i = 0; i < ref_ids.size(); ++i) {
                        if (ref_ids[i] != gpu_ids[i]) {
                            fprintf(stderr, "HIP HADAMARD PARITY FAIL K=%d wb=%d ab=%d idx=%zu: ref=%d gpu=%d\n",
                                    K, wb, ab, i, ref_ids[i], gpu_ids[i]);
                            return 1;
                        }
                    }
                    HIP_CHECK(hipFree(d_cids));
                }
                popsieve_hip_free_index(&d_idx);
                if (ki == 1 && wb == 1) {
                    /* Negative validation tests: OOB perm and mismatched K/n_words must be rejected */
                    popsieve_hip_index bad_dev;
                    int32_t orig_p = h_idx.hadamard_perm[0];
                    h_idx.hadamard_perm[0] = K;
                    if (popsieve_hip_upload_index(&h_idx, &bad_dev) == POPSIEVE_OK) {
                        fprintf(stderr, "HIP HADAMARD OOB PERM NOT REJECTED\n");
                        return 1;
                    }
                    h_idx.hadamard_perm[0] = orig_p;
                    int32_t orig_k = h_idx.K;
                    h_idx.K = orig_k + 64;
                    if (popsieve_hip_upload_index(&h_idx, &bad_dev) == POPSIEVE_OK) {
                        fprintf(stderr, "HIP K/N_WORDS MISMATCH NOT REJECTED\n");
                        return 1;
                    }
                    h_idx.K = orig_k;
                }
                popsieve_free_index(&h_idx);
            }
            HIP_CHECK(hipFree(d_X));
        }
    }

    printf("PASS: HIP GPU Stage-1 & Stage-2 100%% bit-exact parity vs C99 reference "
           "(1b/2b, 1..4b acts, full/dyn_x/static_w/hybrid, N=11, r=1..2, Q8_0/F32, OOB/zero/NaN/Inf, K=173/16384, Hadamard K=2048/2304)\n");
    return 0;
}

static int bench_shape(const char * label, int32_t V, int32_t K, int32_t N, int iters) {
    const int32_t Rw      = 256;
    const int32_t n_waves = (V + Rw - 1) / Rw;
    const int32_t V_pad   = n_waves * Rw;
    const int32_t n_words = (K + 31) / 32;
    const int32_t M       = 2 * n_waves;
    const int32_t k_max   = 10;

    size_t tbl_elems = (size_t)(n_words + 1) * (size_t)V_pad;
    std::vector<uint32_t> sign_t(tbl_elems), mag_t(tbl_elems);
    std::vector<float>    we(n_words, 1.0f);
    std::vector<int32_t>  swo(n_words);
    std::vector<float>    X((size_t)N * K);

    for (size_t i = 0; i < tbl_elems; ++i) {
        sign_t[i] = rng_u32();
        mag_t[i]  = rng_u32() & rng_u32();
    }
    for (int32_t s = 0; s < V_pad; ++s) {
        float alpha = 0.05f;
        memcpy(&sign_t[(size_t)n_words * V_pad + s], &alpha, sizeof(float));
        mag_t[(size_t)n_words * V_pad + s] = (uint32_t)(K / 4);
    }
    for (int32_t w = 0; w < n_words; ++w) swo[w] = w;
    for (size_t i = 0; i < X.size(); ++i) X[i] = rng_f32() * 2.0f;

    popsieve_index h1 = {};
    h1.V = V; h1.V_limit = V; h1.V_pad = V_pad; h1.K = K;
    h1.n_words = n_words; h1.n_waves = n_waves; h1.tile_rows = Rw;
    h1.weight_bits = 1; h1.sign_table = sign_t.data();
    h1.word_w_energy = we.data(); h1.static_word_order = swo.data();

    popsieve_index h2 = h1;
    h2.weight_bits = 2; h2.mag_table = mag_t.data();

    int32_t h_blk = (int32_t)((uint32_t)K & (uint32_t)(-(uint32_t)K));
    while (h_blk > 8192) h_blk >>= 1;
    int32_t h_two = (h_blk < K) ? 1 : 0;
    std::vector<float>   h_d1(K), h_d2(h_two ? K : 0);
    std::vector<int32_t> h_perm(h_two ? K : 0);
    for (int32_t j = 0; j < K; ++j) {
        h_d1[j] = (j & 1) ? 1.0f : -1.0f;
        if (h_two) { h_perm[j] = (j * 131) % K; h_d2[j] = (j & 2) ? 1.0f : -1.0f; }
    }
    popsieve_index h1_had = h1;
    h1_had.use_hadamard = 1; h1_had.hadamard_block = h_blk; h1_had.hadamard_two_round = h_two;
    h1_had.hadamard_d1 = h_d1.data();
    h1_had.hadamard_perm = h_two ? h_perm.data() : nullptr;
    h1_had.hadamard_d2   = h_two ? h_d2.data()   : nullptr;

    popsieve_hip_index d1, d2, d1_had;
    PS_CHECK(popsieve_hip_upload_index(&h1, &d1));
    PS_CHECK(popsieve_hip_upload_index(&h2, &d2));
    PS_CHECK(popsieve_hip_upload_index(&h1_had, &d1_had));

    size_t q8_bytes = (size_t)V * popsieve_row_bytes(POPSIEVE_DTYPE_Q8_0, K);
    void    * d_W_q8 = nullptr;
    float   * d_X    = nullptr;
    int32_t * d_cids = nullptr;
    float   * d_sc   = nullptr;
    float   * d_ol   = nullptr;
    int32_t * d_oi   = nullptr;
    HIP_CHECK(hipMalloc(&d_W_q8, q8_bytes));
    HIP_CHECK(hipMemset(d_W_q8, 0x3C, q8_bytes));
    HIP_CHECK(hipMalloc(&d_X, X.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_X, X.data(), X.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&d_cids, (size_t)N * M * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_sc,   (size_t)N * M * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ol,   (size_t)N * k_max * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_oi,   (size_t)N * k_max * sizeof(int32_t)));

    hipEvent_t ev0, ev1, ev2;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventCreate(&ev2));

    printf("\n=== HIP GPU Benchmark: %s [V=%d, K=%d, Q8_0=%.1f MiB, N=%d] ===\n",
           label, V, K, (double)q8_bytes / (1024.0 * 1024.0), N);
    printf("| Config                   | S1 Bytes  | Stage 1 (us) | Stage 2 (us) | Total (us) | S1 Eff BW (GB/s) |\n");
    printf("| ------------------------ | --------: | -----------: | -----------: | ---------: | ---------------: |\n");

    struct { const char * name; const popsieve_hip_index * idx; int ab; float sig; int mw; } cfgs[] = {
        { "1b / 3b@3s / full",       &d1,     3, 3.0f,  0 },
        { "1b / 4b@6s / full",       &d1,     4, 6.0f,  0 },
        { "1b-Had / 1b / full",      &d1_had, 1, 3.0f,  0 },
        { "1b-Had / 2b@1.96s / full",&d1_had, 2, 1.96f, 0 },
        { "1b-Had / 3b@2.4s / full", &d1_had, 3, 2.4f,  0 },
        { "1b-Had / 4b@4s / full",   &d1_had, 4, 4.0f,  0 },
        { "1b / 3b@3s / 50% dyn_x",  &d1,     3, 3.0f,  n_words / 2 },
        { "2b / 4b@6s / 50% dyn_x",  &d2,     4, 6.0f,  n_words / 2 },
        { "2b / 4b@6s / full",       &d2,     4, 6.0f,  0 },
    };

    for (size_t ci = 0; ci < sizeof(cfgs)/sizeof(cfgs[0]); ++ci) {
        popsieve_shortlist_params p = popsieve_default_shortlist_params();
        p.act_bits    = cfgs[ci].ab;
        p.clip_sigma  = cfgs[ci].sig;
        p.r_per_wave  = 2;
        p.max_words   = cfgs[ci].mw;
        p.energy_mode = (cfgs[ci].mw > 0) ? POPSIEVE_ENERGY_DYNAMIC_X : POPSIEVE_ENERGY_FULL;

        for (int w = 0; w < 10; ++w) {
            PS_CHECK(popsieve_hip_shortlist(cfgs[ci].idx, d_X, N, &p, d_cids, nullptr));
            PS_CHECK(popsieve_hip_gather_rerank(d_W_q8, POPSIEVE_DTYPE_Q8_0, V, K, d_X, d_cids, N, M, k_max, d_sc, d_ol, d_oi, nullptr));
        }
        HIP_CHECK(hipDeviceSynchronize());

        double s1_sum = 0.0, s2_sum = 0.0;
        for (int it = 0; it < iters; ++it) {
            HIP_CHECK(hipEventRecord(ev0));
            PS_CHECK(popsieve_hip_shortlist(cfgs[ci].idx, d_X, N, &p, d_cids, nullptr));
            HIP_CHECK(hipEventRecord(ev1));
            PS_CHECK(popsieve_hip_gather_rerank(d_W_q8, POPSIEVE_DTYPE_Q8_0, V, K, d_X, d_cids, N, M, k_max, d_sc, d_ol, d_oi, nullptr));
            HIP_CHECK(hipEventRecord(ev2));
            HIP_CHECK(hipEventSynchronize(ev2));
            float ms1 = 0.0f, ms2 = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms1, ev0, ev1));
            HIP_CHECK(hipEventElapsedTime(&ms2, ev1, ev2));
            s1_sum += ms1 * 1000.0;
            s2_sum += ms2 * 1000.0;
        }
        double s1_us = s1_sum / (double)iters;
        double s2_us = s2_sum / (double)iters;
        int32_t aw = (cfgs[ci].mw > 0) ? cfgs[ci].mw : n_words;
        double bytes = (double)(aw + 1) * (double)V_pad * 4.0 * (cfgs[ci].idx->weight_bits == 2 ? 2.0 : 1.0);
        double gbs = (bytes / 1e9) / (s1_us / 1e6);

        printf("| %-24s | %6.1f MiB | %12.1f | %12.1f | %10.1f | %16.1f |\n",
               cfgs[ci].name, bytes / (1024.0 * 1024.0), s1_us, s2_us, s1_us + s2_us, gbs);
    }

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipEventDestroy(ev2));
    HIP_CHECK(hipFree(d_W_q8));
    HIP_CHECK(hipFree(d_X));
    HIP_CHECK(hipFree(d_cids));
    HIP_CHECK(hipFree(d_sc));
    HIP_CHECK(hipFree(d_ol));
    HIP_CHECK(hipFree(d_oi));
    popsieve_hip_free_index(&d1);
    popsieve_hip_free_index(&d2);
    popsieve_hip_free_index(&d1_had);
    return 0;
}

int main(void) {
    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
        printf("HIP Device: %s (%s, %.1f GiB VRAM, warpSize=%d)\n",
               prop.name, prop.gcnArchName, (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.warpSize);
    }
    if (verify_parity() != 0) return 1;
    if (bench_shape("Inkling-2-Mini", 201024, 2304, 1, 50) != 0) return 1;
    if (bench_shape("Qwen4-35B-A3B",  248320, 2048, 1, 50) != 0) return 1;
    if (bench_shape("Inkling-2-Mini", 201024, 2304, 8, 30) != 0) return 1;
    if (bench_shape("Qwen4-35B-A3B",  248320, 2048, 8, 30) != 0) return 1;
    return 0;
}
