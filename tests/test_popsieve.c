#include "popsieve.h"
#include "../reference/popsieve_dequant.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static uint32_t rng_u32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static float rng_uniform(void) {
    return (float)(rng_u32() & 0x00FFFFFFu) / (float)0x01000000u;
}

static float rng_normal(void) {
    float u1 = rng_uniform();
    float u2 = rng_uniform();
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

/* Reference exact brute-force score for a 1-bit or 2-bit quantized row (independent of XOR+POPCNT) */
static float brute_force_approx_score(
    const float * w_row,
    const float * x_row,
    int32_t       K,
    int32_t       weight_bits,
    int32_t       act_bits,
    float         clip_sigma,
    float         tau_ratio) {
    double sum_sq = 0.0;
    for (int32_t j = 0; j < K; ++j) sum_sq += (double)x_row[j] * (double)x_row[j];
    float rms = (float)sqrt(sum_sq / (double)K);
    if (rms <= 0.0f) return 0.0f;
    float c = clip_sigma * rms;
    int32_t levels = 1 << act_bits;
    float delta_x = c / (float)levels;

    double abs_sum = 0.0;
    for (int32_t j = 0; j < K; ++j) abs_sum += fabs((double)w_row[j]);
    float mean_abs = (float)(abs_sum / (double)K);
    float tau_v = tau_ratio * mean_abs;

    int32_t hi_cnt = 0;
    if (weight_bits == 2) {
        for (int32_t j = 0; j < K; ++j) {
            if (fabsf(w_row[j]) > tau_v) hi_cnt++;
        }
    }
    float scale = (weight_bits == 1)
                  ? mean_abs
                  : (float)(abs_sum / (double)((int64_t)K + 2 * (int64_t)hi_cnt));

    double dot = 0.0;
    for (int32_t j = 0; j < K; ++j) {
        float xv = x_row[j];
        if (xv >  c) xv =  c;
        if (xv < -c) xv = -c;
        int32_t u = (int32_t)floorf(((xv + c) / (2.0f * c)) * (float)levels);
        if (u < 0) u = 0;
        if (u >= levels) u = levels - 1;
        int32_t qx = 2 * u - (levels - 1);
        int32_t qw;
        if (weight_bits == 1) {
            qw = (w_row[j] >= 0.0f) ? 1 : -1;
        } else {
            int32_t mag = (fabsf(w_row[j]) > tau_v) ? 3 : 1;
            qw = (w_row[j] >= 0.0f) ? mag : -mag;
        }
        dot += (double)(qw * qx);
    }
    return scale * delta_x * (float)dot;
}

/* Test 1: Exact algebraic equivalence of XOR+POPCNT (1-bit) and XOR+AND+POPCNT (2-bit) vs brute force,
 * including non-multiple-of-32 K and non-multiple-of-256 V! */
static int test_bitwise_exactness(void) {
    const int32_t V = 600;
    const int32_t K = 173; /* deliberately not a multiple of 32 */
    const int32_t N = 4;

    float * W_data = (float *)malloc((size_t)V * (size_t)K * sizeof(float));
    float * X_data = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
    CHECK(W_data && X_data, "alloc");

    for (int32_t i = 0; i < V * K; ++i) W_data[i] = rng_normal() * (0.2f + (float)(i / K) * 0.002f);
    for (int32_t i = 0; i < N * K; ++i) X_data[i] = rng_normal();
    /* Make row N-1 all zeros to test zero-activation safety */
    for (int32_t j = 0; j < K; ++j) X_data[(N - 1) * K + j] = 0.0f;

    popsieve_tensor W = { W_data, POPSIEVE_DTYPE_F32, V, K, 0 };
    popsieve_tensor X = { X_data, POPSIEVE_DTYPE_F32, N, K, 0 };

    for (int32_t wb = 1; wb <= 2; ++wb) {
        popsieve_config cfg = popsieve_default_config();
        cfg.weight_bits = wb;
        cfg.tile_rows   = 256;
        popsieve_index idx;
        CHECK(popsieve_build_index(&W, &cfg, &idx) == POPSIEVE_OK, "build_index");

        float * base_f32 = (float *)malloc((size_t)N * (size_t)idx.V_pad * sizeof(float));
        popsieve_tensor out_base = { base_f32, POPSIEVE_DTYPE_F32, N, idx.V_pad, 0 };

        for (int32_t ab = 1; ab <= 4; ++ab) {
            CHECK(popsieve_base_approx(&idx, &X, ab, 3.0f, &out_base, NULL) == POPSIEVE_OK, "base_approx");
            for (int32_t n = 0; n < N; ++n) {
                for (int32_t orig_row = 0; orig_row < V; ++orig_row) {
                    int32_t local = orig_row / idx.n_waves;
                    int32_t wave  = orig_row % idx.n_waves;
                    int32_t slot  = wave * idx.tile_rows + local;
                    float got = base_f32[(size_t)n * (size_t)idx.V_pad + (size_t)slot];
                    float ref = brute_force_approx_score(
                        W_data + (size_t)orig_row * (size_t)K,
                        X_data + (size_t)n * (size_t)K,
                        K, wb, ab, 3.0f, 1.2302f);
                    float diff = fabsf(got - ref);
                    if (!(diff <= 1e-4f * (1.0f + fabsf(ref)))) {
                        fprintf(stderr, "Mismatch wb=%d ab=%d n=%d v=%d: got=%f ref=%f\n",
                                wb, ab, n, orig_row, got, ref);
                        free(base_f32);
                        popsieve_free_index(&idx);
                        free(W_data); free(X_data);
                        return 1;
                    }
                }
            }
        }
        free(base_f32);
        popsieve_free_index(&idx);
    }

    free(W_data);
    free(X_data);
    printf("PASS: test_bitwise_exactness (1b/2b weights x 1..4b acts, K=173, V=600, zero-row)\n");
    return 0;
}

/* Test 2: Quantized formats (F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, Q8_K) roundtrip & Stage-2 parity */
static int test_dequant_formats(void) {
    const int32_t V = 64;
    const int32_t K = 256;

    /* F16 + BF16 exact conversion sanity */
    float vals[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.25f, -12.5f, 65504.0f, 1e-5f };
    for (size_t i = 0; i < sizeof(vals)/sizeof(vals[0]); ++i) {
        uint16_t h = popsieve_fp32_to_fp16(vals[i]);
        float    r = popsieve_fp16_to_fp32(h);
        CHECK(fabsf(r - vals[i]) <= 1e-2f * (1.0f + fabsf(vals[i])), "fp16 roundtrip");
        uint16_t b = popsieve_fp32_to_bf16(vals[i]);
        float    rb = popsieve_bf16_to_fp32(b);
        CHECK(fabsf(rb - vals[i]) <= 1e-2f * (1.0f + fabsf(vals[i])), "bf16 roundtrip");
    }

    /* Synthesize a valid Q8_0 tensor and verify dequant + full_gemv_topk vs F32 */
    size_t q8_row_sz = popsieve_row_bytes(POPSIEVE_DTYPE_Q8_0, K);
    CHECK(q8_row_sz == (size_t)(K / 32) * POPSIEVE_SZ_Q8_0, "q8_0 row_bytes");
    uint8_t * W_q8 = (uint8_t *)malloc((size_t)V * q8_row_sz);
    float   * W_f32 = (float *)malloc((size_t)V * (size_t)K * sizeof(float));
    float   * X_f32 = (float *)malloc(2 * (size_t)K * sizeof(float));
    CHECK(W_q8 && W_f32 && X_f32, "alloc q8");

    for (int32_t v = 0; v < V; ++v) {
        uint8_t * row = W_q8 + (size_t)v * q8_row_sz;
        for (int32_t b = 0; b < K / 32; ++b) {
            uint8_t * blk = row + (size_t)b * POPSIEVE_SZ_Q8_0;
            uint16_t dh = popsieve_fp32_to_fp16(0.05f + 0.01f * (float)(b & 3));
            blk[0] = (uint8_t)(dh & 0xFFu);
            blk[1] = (uint8_t)(dh >> 8);
            int8_t * qs = (int8_t *)(blk + 2);
            for (int j = 0; j < 32; ++j) {
                qs[j] = (int8_t)(((int)(rng_u32() % 201)) - 100);
            }
        }
    }
    for (int32_t i = 0; i < 2 * K; ++i) X_f32[i] = rng_normal();

    popsieve_tensor t_q8 = { W_q8, POPSIEVE_DTYPE_Q8_0, V, K, 0 };
    int32_t all_rows[64];
    for (int32_t v = 0; v < V; ++v) all_rows[v] = v;
    CHECK(popsieve_dequant_rows(&t_q8, all_rows, V, W_f32) == POPSIEVE_OK, "dequant_rows q8_0");

    popsieve_tensor t_f32 = { W_f32, POPSIEVE_DTYPE_F32, V, K, 0 };
    popsieve_tensor t_x   = { X_f32, POPSIEVE_DTYPE_F32, 2, K, 0 };

    float   l_q8[10], l_f32[10];
    int32_t id_q8[10], id_f32[10];
    popsieve_tensor ol_q8  = { l_q8,  POPSIEVE_DTYPE_F32, 2, 5, 0 };
    popsieve_tensor oi_q8  = { id_q8, POPSIEVE_DTYPE_I32, 2, 5, 0 };
    popsieve_tensor ol_f32 = { l_f32, POPSIEVE_DTYPE_F32, 2, 5, 0 };
    popsieve_tensor oi_f32 = { id_f32, POPSIEVE_DTYPE_I32, 2, 5, 0 };

    CHECK(popsieve_full_gemv_topk(&t_q8,  &t_x, NULL, 5, NULL, &ol_q8,  &oi_q8)  == POPSIEVE_OK, "full q8");
    CHECK(popsieve_full_gemv_topk(&t_f32, &t_x, NULL, 5, NULL, &ol_f32, &oi_f32) == POPSIEVE_OK, "full f32");

    for (int i = 0; i < 10; ++i) {
        CHECK(id_q8[i] == id_f32[i], "q8 vs f32 topk id match");
        CHECK(fabsf(l_q8[i] - l_f32[i]) < 1e-5f, "q8 vs f32 topk logit match");
    }

    /* Non-zero golden-value tests for Q4_0, Q4_K, Q5_K, Q6_K, Q8_K */
    {
        float out[256];

        /* Q4_0: d=0.5, qs[j] = 0x97 => lo=7 (-1), hi=9 (+1) */
        uint8_t q4_0_blk[POPSIEVE_SZ_Q4_0];
        uint16_t d_half = popsieve_fp32_to_fp16(0.5f);
        q4_0_blk[0] = (uint8_t)(d_half & 0xFFu);
        q4_0_blk[1] = (uint8_t)(d_half >> 8);
        memset(q4_0_blk + 2, 0x97u, 16);
        CHECK(popsieve_dequant_row(q4_0_blk, POPSIEVE_DTYPE_Q4_0, 32, out) == 1, "q4_0 dequant");
        for (int j = 0; j < 16; ++j) {
            CHECK(fabsf(out[j]      - (-0.5f)) < 1e-5f, "q4_0 lo");
            CHECK(fabsf(out[j + 16] - (+0.5f)) < 1e-5f, "q4_0 hi");
        }

        /* Q4_K: test lower AND upper 2 bits of scales[0..7] (is=4..7 uses high 2 bits of scales[0..7]) */
        uint8_t q4k_blk[POPSIEVE_SZ_Q4_K];
        memset(q4k_blk, 0, sizeof(q4k_blk));
        uint16_t h_one = popsieve_fp32_to_fp16(1.0f);
        q4k_blk[0] = (uint8_t)(h_one & 0xFFu);  q4k_blk[1] = (uint8_t)(h_one >> 8);
        q4k_blk[2] = (uint8_t)(d_half & 0xFFu); q4k_blk[3] = (uint8_t)(d_half >> 8);
        for (int i = 0; i < 4; ++i) q4k_blk[4 + i] = (uint8_t)(2u | (1u << 6)); /* j<4: sc=2; high2=1 => j>=4 adds 16 to sc */
        for (int i = 4; i < 8; ++i) q4k_blk[4 + i] = (uint8_t)(1u | (2u << 6)); /* j<4: m=1;  high2=2 => j>=4 adds 32 to m */
        for (int i = 8; i < 12; ++i) q4k_blk[4 + i] = 0x32u;                    /* j>=4 low4: sc|=2 -> 18, m|=3 -> 35 */
        memset(q4k_blk + 16, 0x53u, 128);
        CHECK(popsieve_dequant_row(q4k_blk, POPSIEVE_DTYPE_Q4_K, 256, out) == 1, "q4_K dequant");
        /* j=0..31: d1=2, m1=0.5, q=3 => 2*3 - 0.5 = 5.5 */
        CHECK(fabsf(out[0]   - 5.5f) < 1e-5f, "q4_K sub0");
        /* j=32..63: d2=2, m2=0.5, q=5 => 2*5 - 0.5 = 9.5 */
        CHECK(fabsf(out[32]  - 9.5f) < 1e-5f, "q4_K sub1");
        /* j=128..159 (is=4): sc=18, m=35 => d1=18, m1=17.5, q=3 => 18*3 - 17.5 = 36.5 */
        CHECK(fabsf(out[128] - 36.5f) < 1e-5f, "q4_K sub4 upper scale/min bits");
        /* j=160..191 (is=5): sc=18, m=35 => d2=18, m2=17.5, q=5 => 18*5 - 17.5 = 72.5 */
        CHECK(fabsf(out[160] - 72.5f) < 1e-5f, "q4_K sub5 upper scale/min bits");

        /* Q5_K: qh = 0x81 (bit 0 => sub0 +16, bit 7 => sub7 +16, all others +0) */
        uint8_t q5k_blk[POPSIEVE_SZ_Q5_K];
        memset(q5k_blk, 0, sizeof(q5k_blk));
        memcpy(q5k_blk, q4k_blk, 16);
        memset(q5k_blk + 16, 0x81u, 32);
        memset(q5k_blk + 48, 0x53u, 128);
        CHECK(popsieve_dequant_row(q5k_blk, POPSIEVE_DTYPE_Q5_K, 256, out) == 1, "q5_K dequant");
        /* sub0: q = 3 + 16 = 19 => 2*19 - 0.5 = 37.5 */
        CHECK(fabsf(out[0]   - 37.5f) < 1e-5f, "q5_K sub0 with high bit");
        /* sub1: q = 5 + 0 = 5 => 2*5 - 0.5 = 9.5 */
        CHECK(fabsf(out[32]  -  9.5f) < 1e-5f, "q5_K sub1 without high bit");
        /* sub7 (j=224..255, is=7): sc=18, m=35 => d2=18, m2=17.5, q = 5 + 16 = 21 => 18*21 - 17.5 = 360.5 */
        CHECK(fabsf(out[224] - 360.5f) < 1e-4f, "q5_K sub7 shifted u2 high bit");

        /* Q6_K: d=0.5, distinct scales across is=0/1 and n=0/128 */
        uint8_t q6k_blk[POPSIEVE_SZ_Q6_K];
        memset(q6k_blk, 0, sizeof(q6k_blk));
        memset(q6k_blk + 0,   0x21u, 128);
        memset(q6k_blk + 128, 0xE4u, 64);
        for (int i = 0; i < 8; ++i)  q6k_blk[192 + i] = (uint8_t)(int8_t)((i & 1) ? 4 : 2);
        for (int i = 8; i < 16; ++i) q6k_blk[192 + i] = (uint8_t)(int8_t)(-2);
        q6k_blk[208] = (uint8_t)(d_half & 0xFFu);
        q6k_blk[209] = (uint8_t)(d_half >> 8);
        CHECK(popsieve_dequant_row(q6k_blk, POPSIEVE_DTYPE_Q6_K, 256, out) == 1, "q6_K dequant");
        /* n=0, l=0 (is=0, sc=2 -> d*sc=1.0): q1=-31, q2=-15, q3=+2, q4=+18 */
        CHECK(fabsf(out[0]   - (-31.0f)) < 1e-5f, "q6_K n0 is0 q1");
        CHECK(fabsf(out[32]  - (-15.0f)) < 1e-5f, "q6_K n0 is0 q2");
        CHECK(fabsf(out[64]  - ( +2.0f)) < 1e-5f, "q6_K n0 is0 q3");
        CHECK(fabsf(out[96]  - (+18.0f)) < 1e-5f, "q6_K n0 is0 q4");
        /* n=0, l=16 (is=1, sc=4 -> d*sc=2.0): q1=-31 => -62 */
        CHECK(fabsf(out[16]  - (-62.0f)) < 1e-5f, "q6_K n0 is1 q1");
        /* n=128, l=0 (sc=-2 -> d*sc=-1.0): q1=-31 => +31, q4=+18 => -18 */
        CHECK(fabsf(out[128] - (+31.0f)) < 1e-5f, "q6_K n128 q1");
        CHECK(fabsf(out[224] - (-18.0f)) < 1e-5f, "q6_K n128 q4");

        /* Q8_K: d=0.25f, qs[j] = -4 => -1.0f */
        uint8_t q8k_blk[POPSIEVE_SZ_Q8_K];
        memset(q8k_blk, 0, sizeof(q8k_blk));
        uint32_t d_u32 = popsieve_f32_to_u32(0.25f);
        q8k_blk[0] = (uint8_t)(d_u32 & 0xFFu);
        q8k_blk[1] = (uint8_t)((d_u32 >> 8) & 0xFFu);
        q8k_blk[2] = (uint8_t)((d_u32 >> 16) & 0xFFu);
        q8k_blk[3] = (uint8_t)((d_u32 >> 24) & 0xFFu);
        memset(q8k_blk + 4, (uint8_t)(int8_t)-4, 256);
        CHECK(popsieve_dequant_row(q8k_blk, POPSIEVE_DTYPE_Q8_K, 256, out) == 1, "q8_K dequant");
        CHECK(fabsf(out[0]   - (-1.0f)) < 1e-5f, "q8_K elem0");
        CHECK(fabsf(out[255] - (-1.0f)) < 1e-5f, "q8_K elem255");
    }

    free(W_q8);
    free(W_f32);
    free(X_f32);
    printf("PASS: test_dequant_formats (F16, BF16, Q8_0 parity, Q4_0/Q4_K/Q5_K/Q6_K/Q8_K golden)\n");
    return 0;
}

/* Test 3: End-to-end shortlist + Stage-2 rerank recall, mixed per-row k, epilog, V_limit, and energy modes */
static int test_end_to_end_recall_and_features(void) {
    const int32_t V       = 4096;
    const int32_t V_limit = 3900; /* test V_limit < V masking */
    const int32_t K       = 1024;
    const int32_t N       = 16;

    float * W_data = (float *)malloc((size_t)V * (size_t)K * sizeof(float));
    float * X_data = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
    float * bias   = (float *)malloc((size_t)V * sizeof(float));
    CHECK(W_data && X_data && bias, "alloc e2e");

    for (int32_t v = 0; v < V; ++v) {
        float row_scale = 0.5f + 1.5f * rng_uniform();
        for (int32_t j = 0; j < K; ++j) {
            W_data[(size_t)v * (size_t)K + (size_t)j] = rng_normal() * row_scale;
        }
        bias[v] = 0.1f * rng_normal();
    }

    /* Construct queries strongly aligned with target tokens in [0, V_limit) + noise */
    int32_t target_tokens[16];
    for (int32_t n = 0; n < N; ++n) {
        int32_t tok = (int32_t)(rng_u32() % (uint32_t)V_limit);
        target_tokens[n] = tok;
        for (int32_t j = 0; j < K; ++j) {
            X_data[(size_t)n * (size_t)K + (size_t)j] =
                W_data[(size_t)tok * (size_t)K + (size_t)j] * 0.35f + rng_normal() * 0.6f;
        }
    }

    popsieve_tensor W_lim = { W_data, POPSIEVE_DTYPE_F32, V_limit, K, 0 };
    popsieve_tensor W_all = { W_data, POPSIEVE_DTYPE_F32, V, K, 0 };
    popsieve_tensor X     = { X_data, POPSIEVE_DTYPE_F32, N, K, 0 };

    popsieve_epilog epilog = { bias, 0.8f, 30.0f };
    int32_t row_k[16];
    for (int32_t n = 0; n < N; ++n) row_k[n] = (n % 3 == 0) ? 1 : ((n % 3 == 1) ? 5 : 10);
    const int32_t k_max = 10;

    float   ref_logits[16 * 10];
    int32_t ref_ids[16 * 10];
    popsieve_tensor t_ref_l = { ref_logits, POPSIEVE_DTYPE_F32, N, k_max, 0 };
    popsieve_tensor t_ref_i = { ref_ids,    POPSIEVE_DTYPE_I32, N, k_max, 0 };
    CHECK(popsieve_full_gemv_topk(&W_lim, &X, row_k, k_max, &epilog, &t_ref_l, &t_ref_i) == POPSIEVE_OK, "ref topk");

    /* Build index on full V with v_limit = V_limit */
    popsieve_config cfg = popsieve_default_config();
    cfg.weight_bits = 1;
    cfg.v_limit     = V_limit;
    popsieve_index idx;
    CHECK(popsieve_build_index(&W_all, &cfg, &idx) == POPSIEVE_OK, "build e2e index");

    popsieve_energy_mode modes[] = {
        POPSIEVE_ENERGY_FULL, POPSIEVE_ENERGY_DYNAMIC_X, POPSIEVE_ENERGY_STATIC_W, POPSIEVE_ENERGY_HYBRID
    };

    for (size_t mi = 0; mi < 4; ++mi) {
        popsieve_shortlist_params p = popsieve_default_shortlist_params();
        p.act_bits    = 3;
        p.r_per_wave  = 2;
        p.energy_mode = modes[mi];
        p.max_words   = (modes[mi] == POPSIEVE_ENERGY_FULL) ? 0 : 24; /* 768 of 1024 dims */

        int32_t M = p.r_per_wave * idx.n_waves;
        int32_t * cids = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        popsieve_tensor t_cids = { cids, POPSIEVE_DTYPE_I32, N, M, 0 };
        CHECK(popsieve_shortlist(&idx, &X, &p, &t_cids, NULL) == POPSIEVE_OK, "shortlist");

        /* Verify V_limit masking, non-negative IDs, and strict uniqueness per row */
        uint8_t * seen = (uint8_t *)calloc((size_t)V_limit, 1);
        CHECK(seen != NULL, "calloc seen");
        for (int32_t n = 0; n < N; ++n) {
            memset(seen, 0, (size_t)V_limit);
            for (int32_t m = 0; m < M; ++m) {
                int32_t id = cids[n * M + m];
                CHECK(id >= 0 && id < V_limit, "v_limit and non-negative respected");
                CHECK(seen[id] == 0, "candidate uniqueness per row");
                seen[id] = 1;
            }
        }
        free(seen);

        float   got_logits[16 * 10];
        int32_t got_ids[16 * 10];
        popsieve_tensor t_got_l = { got_logits, POPSIEVE_DTYPE_F32, N, k_max, 0 };
        popsieve_tensor t_got_i = { got_ids,    POPSIEVE_DTYPE_I32, N, k_max, 0 };
        CHECK(popsieve_gather_rerank(&W_all, &X, &t_cids, row_k, k_max, &epilog, &t_got_l, &t_got_i, NULL) == POPSIEVE_OK, "rerank");

        int32_t top1_hits = 0;
        for (int32_t n = 0; n < N; ++n) {
            if (got_ids[n * k_max] == ref_ids[n * k_max]) {
                top1_hits++;
                CHECK(fabsf(got_logits[n * k_max] - ref_logits[n * k_max]) < 1e-4f, "exact Stage-2 logit");
            }
            /* Check unused mixed-k tail slots are cleanly masked */
            for (int32_t k = row_k[n]; k < k_max; ++k) {
                CHECK(got_ids[n * k_max + k] == -1, "mixed-k tail id == -1");
                CHECK(got_logits[n * k_max + k] == -INFINITY, "mixed-k tail logit == -inf");
            }
        }
        CHECK(top1_hits == N, "100% top-1 recall on peaked synthetic queries");
        free(cids);
    }

    (void)target_tokens;
    popsieve_free_index(&idx);
    free(W_data);
    free(X_data);
    free(bias);
    printf("PASS: test_end_to_end_recall_and_features (all 4 energy modes, V_limit, mixed row_k, epilog)\n");
    return 0;
}

/* Test 4: Joint additive head (DSpark-style 1b base + 2b Markov delta + bias) */
static int test_joint_additive_head(void) {
    const int32_t V = 2048;
    const int32_t K = 512;
    const int32_t R = 128;
    const int32_t N = 8;

    float * W_base  = (float *)malloc((size_t)V * (size_t)K * sizeof(float));
    float * W_delta = (float *)malloc((size_t)V * (size_t)R * sizeof(float));
    float * X_data  = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
    float * H_data  = (float *)malloc((size_t)N * (size_t)R * sizeof(float));
    float * bias    = (float *)malloc((size_t)V * sizeof(float));
    CHECK(W_base && W_delta && X_data && H_data && bias, "alloc joint");

    for (int32_t i = 0; i < V * K; ++i) W_base[i]  = rng_normal() * 0.4f;
    for (int32_t i = 0; i < V * R; ++i) W_delta[i] = rng_normal() * 0.9f;
    for (int32_t v = 0; v < V; ++v) bias[v] = rng_normal() * 0.5f;

    /* Make delta strongly shift the winner away from base alone */
    for (int32_t n = 0; n < N; ++n) {
        int32_t base_tok  = (int32_t)(rng_u32() % (uint32_t)V);
        int32_t delta_tok = (int32_t)(rng_u32() % (uint32_t)V);
        for (int32_t j = 0; j < K; ++j) {
            X_data[n * K + j] = W_base[base_tok * K + j] * 0.15f + rng_normal() * 0.5f;
        }
        for (int32_t j = 0; j < R; ++j) {
            H_data[n * R + j] = W_delta[delta_tok * R + j] * 0.9f + rng_normal() * 0.2f;
        }
    }

    popsieve_tensor t_Wb = { W_base,  POPSIEVE_DTYPE_F32, V, K, 0 };
    popsieve_tensor t_Wd = { W_delta, POPSIEVE_DTYPE_F32, V, R, 0 };
    popsieve_tensor t_X  = { X_data,  POPSIEVE_DTYPE_F32, N, K, 0 };
    popsieve_tensor t_H  = { H_data,  POPSIEVE_DTYPE_F32, N, R, 0 };

    popsieve_config cfg_b = popsieve_default_config();
    cfg_b.weight_bits = 1;
    popsieve_config cfg_d = popsieve_default_config();
    cfg_d.weight_bits = 2;

    popsieve_index idx_b, idx_d;
    CHECK(popsieve_build_index(&t_Wb, &cfg_b, &idx_b) == POPSIEVE_OK, "build base idx");
    CHECK(popsieve_build_index(&t_Wd, &cfg_d, &idx_d) == POPSIEVE_OK, "build delta 2b idx");

    uint16_t * approx_f16 = (uint16_t *)malloc((size_t)N * (size_t)idx_b.V_pad * sizeof(uint16_t));
    float    * bias_perm  = (float *)malloc((size_t)idx_d.V_pad * sizeof(float));
    CHECK(approx_f16 && bias_perm, "alloc joint bufs");
    CHECK(popsieve_permute_bias(&idx_d, bias, bias_perm) == POPSIEVE_OK, "permute bias");

    popsieve_tensor t_approx = { approx_f16, POPSIEVE_DTYPE_F16, N, idx_b.V_pad, 0 };
    CHECK(popsieve_base_approx(&idx_b, &t_X, 3, 3.0f, &t_approx, NULL) == POPSIEVE_OK, "base_approx f16");

    popsieve_shortlist_params p = popsieve_default_shortlist_params();
    p.r_per_wave = 2;
    int32_t M = p.r_per_wave * idx_d.n_waves;
    int32_t * cids = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
    popsieve_tensor t_cids = { cids, POPSIEVE_DTYPE_I32, N, M, 0 };
    CHECK(popsieve_joint_shortlist(&t_approx, &idx_d, &t_H, bias_perm, &p, &t_cids, NULL) == POPSIEVE_OK, "joint shortlist");

    popsieve_epilog ep = { bias, 1.0f, 0.0f };
    float   got_l[8];
    int32_t got_i[8];
    popsieve_tensor t_gl = { got_l, POPSIEVE_DTYPE_F32, N, 1, 0 };
    popsieve_tensor t_gi = { got_i, POPSIEVE_DTYPE_I32, N, 1, 0 };
    CHECK(popsieve_joint_gather_rerank(&t_Wb, &t_X, &t_Wd, &t_H, &t_cids, NULL, 1, &ep, &t_gl, &t_gi, NULL) == POPSIEVE_OK, "joint rerank");

    /* Compare against exact brute force joint top-1 */
    int hits = 0;
    for (int32_t n = 0; n < N; ++n) {
        float   best_s  = -INFINITY;
        int32_t best_id = -1;
        for (int32_t v = 0; v < V; ++v) {
            float z = bias[v];
            for (int32_t j = 0; j < K; ++j) z += W_base[v * K + j]  * X_data[n * K + j];
            for (int32_t j = 0; j < R; ++j) z += W_delta[v * R + j] * H_data[n * R + j];
            if (z > best_s) { best_s = z; best_id = v; }
        }
        if (got_i[n] == best_id) {
            hits++;
            CHECK(fabsf(got_l[n] - best_s) < 1e-4f, "exact joint logit");
        }
    }
    CHECK(hits == N, "100% top-1 joint recall");

    free(cids); free(approx_f16); free(bias_perm);
    popsieve_free_index(&idx_b); popsieve_free_index(&idx_d);
    free(W_base); free(W_delta); free(X_data); free(H_data); free(bias);
    printf("PASS: test_joint_additive_head (1b F16 base + 2b Markov delta + bias)\n");
    return 0;
}

/* Test 5: Edge cases & validation (NaN/Inf/large-finite activations, F16/BF16 acts,
 * invalid strides/args, partial-word non-mul32 K, uninitialized permute_bias) */
static int test_edge_cases_and_validation(void) {
    const int32_t V = 300;
    const int32_t K = 77; /* non-multiple of 32 */
    float * W_data = (float *)malloc((size_t)V * (size_t)K * sizeof(float));
    float * X_data = (float *)malloc(4 * (size_t)K * sizeof(float));
    CHECK(W_data && X_data, "alloc edge");

    for (int32_t i = 0; i < V * K; ++i) W_data[i] = rng_normal() * 0.5f;
    for (int32_t i = 0; i < 4 * K; ++i) X_data[i] = rng_normal();
    /* Row 0: NaN element; Row 1: +Inf element; Row 2: large finite (1e30f); Row 3: normal */
    X_data[0 * K + 3] = NAN;
    X_data[1 * K + 5] = INFINITY;
    for (int32_t j = 0; j < K; ++j) X_data[2 * K + j] = (j & 1 ? 1.0f : -1.0f) * 1e30f;

    popsieve_tensor W = { W_data, POPSIEVE_DTYPE_F32, V, K, 0 };
    popsieve_tensor X = { X_data, POPSIEVE_DTYPE_F32, 4, K, 0 };

    /* Invalid stride must be rejected */
    popsieve_tensor W_bad_stride = W;
    W_bad_stride.row_stride_bytes = 4; /* too small */
    popsieve_index idx_bad;
    CHECK(popsieve_build_index(&W_bad_stride, NULL, &idx_bad) == POPSIEVE_ERR_SHAPE, "reject tiny stride");

    /* Uninitialized index permute_bias must be rejected */
    popsieve_index zero_idx;
    memset(&zero_idx, 0, sizeof(zero_idx));
    float dummy[4] = {0};
    CHECK(popsieve_permute_bias(&zero_idx, dummy, dummy) == POPSIEVE_ERR_INVALID_ARG, "reject zero index permute_bias");

    popsieve_config cfg = popsieve_default_config();
    cfg.weight_bits = 2;
    popsieve_index idx;
    CHECK(popsieve_build_index(&W, &cfg, &idx) == POPSIEVE_OK, "build 2b non-mul32");

    /* Invalid energy_mode / max_words / NaN clip_sigma rejected */
    int32_t M = 2 * idx.n_waves;
    int32_t * cids = (int32_t *)malloc(4 * (size_t)M * sizeof(int32_t));
    popsieve_tensor t_cids = { cids, POPSIEVE_DTYPE_I32, 4, M, 0 };
    popsieve_shortlist_params p = popsieve_default_shortlist_params();
    p.energy_mode = (popsieve_energy_mode)99;
    CHECK(popsieve_shortlist(&idx, &X, &p, &t_cids, NULL) == POPSIEVE_ERR_INVALID_ARG, "reject bad energy_mode");
    p = popsieve_default_shortlist_params();
    p.max_words = -1;
    CHECK(popsieve_shortlist(&idx, &X, &p, &t_cids, NULL) == POPSIEVE_ERR_INVALID_ARG, "reject neg max_words");
    p = popsieve_default_shortlist_params();
    p.clip_sigma = NAN;
    CHECK(popsieve_shortlist(&idx, &X, &p, &t_cids, NULL) == POPSIEVE_ERR_INVALID_ARG, "reject NaN clip_sigma");

    /* NaN / Inf / 1e30 activations + partial max_words on non-mul32 K + huge micro_batch */
    p = popsieve_default_shortlist_params();
    p.max_words   = 2;
    p.energy_mode = POPSIEVE_ENERGY_DYNAMIC_X;
    p.micro_batch = 1000000; /* must clamp to N=4 without OOM */
    CHECK(popsieve_shortlist(&idx, &X, &p, &t_cids, NULL) == POPSIEVE_OK, "shortlist NaN/Inf/1e30/huge micro_batch");
    for (int32_t i = 0; i < 4 * M; ++i) {
        CHECK(cids[i] >= 0 && cids[i] < V, "valid candidate IDs on NaN/Inf/1e30");
    }

    /* F16 and BF16 activation parity on row 3 */
    uint16_t * x_f16  = (uint16_t *)malloc((size_t)K * sizeof(uint16_t));
    uint16_t * x_bf16 = (uint16_t *)malloc((size_t)K * sizeof(uint16_t));
    for (int32_t j = 0; j < K; ++j) {
        x_f16[j]  = popsieve_fp32_to_fp16(X_data[3 * K + j]);
        x_bf16[j] = popsieve_fp32_to_bf16(X_data[3 * K + j]);
    }
    popsieve_tensor t_xf16  = { x_f16,  POPSIEVE_DTYPE_F16,  1, K, 0 };
    popsieve_tensor t_xbf16 = { x_bf16, POPSIEVE_DTYPE_BF16, 1, K, 0 };
    int32_t c_one[8];
    popsieve_tensor t_cone = { c_one, POPSIEVE_DTYPE_I32, 1, M, 0 };
    p.max_words = 0;
    CHECK(popsieve_shortlist(&idx, &t_xf16,  &p, &t_cone, NULL) == POPSIEVE_OK, "shortlist F16 acts");
    CHECK(popsieve_shortlist(&idx, &t_xbf16, &p, &t_cone, NULL) == POPSIEVE_OK, "shortlist BF16 acts");

    /* Stage-2 NaN protection: row 0 has NaN in X => logits are NaN => popsieve_topk_insert must not write NaN */
    float   ol[4 * 2];
    int32_t oi[4 * 2];
    popsieve_tensor t_ol = { ol, POPSIEVE_DTYPE_F32, 4, 2, 0 };
    popsieve_tensor t_oi = { oi, POPSIEVE_DTYPE_I32, 4, 2, 0 };
    CHECK(popsieve_gather_rerank(&W, &X, &t_cids, NULL, 2, NULL, &t_ol, &t_oi, NULL) == POPSIEVE_OK, "rerank with NaN row");
    CHECK(oi[0] == -1 && ol[0] == -INFINITY, "NaN row produces clean empty top-k instead of NaN");
    CHECK(oi[3 * 2] >= 0 && isfinite(ol[3 * 2]), "normal row produces finite top-k");

    free(x_f16); free(x_bf16); free(cids);
    popsieve_free_index(&idx);
    free(W_data); free(X_data);
    printf("PASS: test_edge_cases_and_validation (NaN/Inf/1e30, F16/BF16 acts, bad args/strides)\n");
    return 0;
}

/* Test 6: Orthogonal Walsh-Hadamard rotation (single-round power-of-2 & 2-round block-Hadamard),
 * dot-product preservation, outlier flattening, odd-K rejection, and Stage-1/2 end-to-end recall! */
static int test_hadamard_rotation(void) {
    /* Odd K with use_hadamard=1 must be rejected cleanly */
    {
        float w_odd[32 * 33] = {0};
        popsieve_tensor t_odd = { w_odd, POPSIEVE_DTYPE_F32, 32, 33, 0 };
        popsieve_config cfg = popsieve_default_config();
        cfg.use_hadamard = 1;
        popsieve_index idx_odd;
        CHECK(popsieve_build_index(&t_odd, &cfg, &idx_odd) == POPSIEVE_ERR_UNSUPPORTED, "reject odd K hadamard");
    }

    int32_t ks[2] = { 256, 384 }; /* 256 = single-round pow2, 384 = 3*128 two-round block-Hadamard */
    for (int ki = 0; ki < 2; ++ki) {
        const int32_t V = 1024;
        const int32_t K = ks[ki];
        const int32_t N = 8;

        float * W_data = (float *)malloc((size_t)V * (size_t)K * sizeof(float));
        float * X_data = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
        CHECK(W_data && X_data, "alloc hadamard");
        for (int32_t i = 0; i < V * K; ++i) W_data[i] = rng_normal() * 0.4f;
        for (int32_t n = 0; n < N; ++n) {
            int32_t tok = (int32_t)(rng_u32() % (uint32_t)V);
            for (int32_t j = 0; j < K; ++j) {
                X_data[n * K + j] = W_data[tok * K + j] * 0.45f + rng_normal() * 0.4f;
            }
            /* Inject huge 20x RMS outlier channel into X */
            X_data[n * K + 0] += 20.0f;
            W_data[tok * K + 0] += 2.0f;
        }

        popsieve_tensor tW = { W_data, POPSIEVE_DTYPE_F32, V, K, 0 };
        popsieve_tensor tX = { X_data, POPSIEVE_DTYPE_F32, N, K, 0 };

        popsieve_config cfg = popsieve_default_config();
        cfg.weight_bits   = 1;
        cfg.use_hadamard  = 1;
        cfg.hadamard_seed = 42;
        popsieve_index idx;
        CHECK(popsieve_build_index(&tW, &cfg, &idx) == POPSIEVE_OK, "build hadamard index");
        CHECK(idx.use_hadamard == 1, "use_hadamard set");
        CHECK(idx.hadamard_two_round == (ki == 1 ? 1 : 0), "two_round flag");

        /* Verify exact orthogonality (dot product preservation), multi-row OpenMP & in-place paths, and outlier flattening */
        float * w0_rot  = (float *)malloc((size_t)K * sizeof(float));
        float * x_rot_o = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
        float * x_rot_i = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
        CHECK(w0_rot && x_rot_o && x_rot_i, "alloc rot bufs");
        CHECK(popsieve_hadamard_apply(&idx, W_data, w0_rot, 1) == POPSIEVE_OK, "hadamard_apply W0");
        CHECK(popsieve_hadamard_apply(&idx, X_data, x_rot_o, N) == POPSIEVE_OK, "hadamard_apply X multi-row");
        memcpy(x_rot_i, X_data, (size_t)N * (size_t)K * sizeof(float));
        CHECK(popsieve_hadamard_apply(&idx, x_rot_i, x_rot_i, N) == POPSIEVE_OK, "hadamard_apply X in-place");
        CHECK(memcmp(x_rot_o, x_rot_i, (size_t)N * (size_t)K * sizeof(float)) == 0, "hadamard in-place == out-of-place");
        /* Partial overlap must be rejected cleanly */
        CHECK(popsieve_hadamard_apply(&idx, x_rot_i, x_rot_i + 1, N - 1) == POPSIEVE_ERR_INVALID_ARG, "reject partial overlap");

        double d_orig = 0.0, d_rot = 0.0;
        float max_orig = 0.0f, max_rot = 0.0f;
        for (int32_t j = 0; j < K; ++j) {
            d_orig += (double)W_data[j] * (double)X_data[j];
            d_rot  += (double)w0_rot[j] * (double)x_rot_o[j];
            if (fabsf(X_data[j]) > max_orig) max_orig = fabsf(X_data[j]);
            if (fabsf(x_rot_o[j]) > max_rot) max_rot  = fabsf(x_rot_o[j]);
        }
        CHECK(fabs(d_orig - d_rot) < 1e-3 * (1.0 + fabs(d_orig)), "hadamard exact dot preservation");
        CHECK(max_rot < 0.5f * max_orig, "hadamard flattens 20x outlier spike");
        free(w0_rot); free(x_rot_o); free(x_rot_i);

        /* Verify popsieve_base_approx with Hadamard index */
        float * base_z = (float *)malloc((size_t)N * (size_t)idx.V_pad * sizeof(float));
        CHECK(base_z != NULL, "alloc base_z");
        popsieve_tensor t_base = { base_z, POPSIEVE_DTYPE_F32, N, idx.V_pad, 0 };
        CHECK(popsieve_base_approx(&idx, &tX, 3, 3.0f, &t_base, NULL) == POPSIEVE_OK, "hadamard base_approx");
        free(base_z);

        /* Negative validation: non-pow2 hadamard_block & OOB perm must be rejected */
        if (ki == 1) {
            popsieve_index bad_idx = idx;
            bad_idx.hadamard_block = 6;
            float dummy_out[384];
            CHECK(popsieve_hadamard_apply(&bad_idx, X_data, dummy_out, 1) == POPSIEVE_ERR_INVALID_ARG, "reject non-pow2 block");
            int32_t orig_p = idx.hadamard_perm[0];
            idx.hadamard_perm[0] = K;
            CHECK(popsieve_hadamard_apply(&idx, X_data, dummy_out, 1) == POPSIEVE_ERR_INVALID_ARG, "reject OOB perm");
            idx.hadamard_perm[0] = orig_p;
        }

        /* Verify end-to-end Stage 1 (rotated) + Stage 2 (unmodified original W & X) exact top-1 */
        int32_t M = 2 * idx.n_waves;
        int32_t * cids = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
        popsieve_tensor t_cids = { cids, POPSIEVE_DTYPE_I32, N, M, 0 };
        popsieve_shortlist_params p = popsieve_default_shortlist_params();
        p.act_bits   = 4;
        p.clip_sigma = 4.0f;
        CHECK(popsieve_shortlist(&idx, &tX, &p, &t_cids, NULL) == POPSIEVE_OK, "hadamard shortlist");

        float   ref_l[8], got_l[8];
        int32_t ref_i[8], got_i[8];
        popsieve_tensor t_rl = { ref_l, POPSIEVE_DTYPE_F32, N, 1, 0 };
        popsieve_tensor t_ri = { ref_i, POPSIEVE_DTYPE_I32, N, 1, 0 };
        popsieve_tensor t_gl = { got_l, POPSIEVE_DTYPE_F32, N, 1, 0 };
        popsieve_tensor t_gi = { got_i, POPSIEVE_DTYPE_I32, N, 1, 0 };
        CHECK(popsieve_full_gemv_topk(&tW, &tX, NULL, 1, NULL, &t_rl, &t_ri) == POPSIEVE_OK, "ref top1");
        CHECK(popsieve_gather_rerank(&tW, &tX, &t_cids, NULL, 1, NULL, &t_gl, &t_gi, NULL) == POPSIEVE_OK, "hadamard rerank");

        for (int32_t n = 0; n < N; ++n) {
            CHECK(got_i[n] == ref_i[n], "hadamard top-1 exact hit");
            CHECK(fabsf(got_l[n] - ref_l[n]) < 1e-4f, "hadamard Stage-2 exact logit");
        }

        free(cids);
        popsieve_free_index(&idx);
        free(W_data); free(X_data);
    }
    printf("PASS: test_hadamard_rotation (pow2 K=256, 2-round K=384, orthogonality, outlier flattening, Stage-2 parity)\n");
    return 0;
}

/* Test 7: Recommended config/params, empirical score_gain, calibrated joint shortlist, & extreme-scale FWHT */
static int test_calibration_and_recommendations(void) {
    /* Recommended helpers */
    popsieve_config rcfg = popsieve_recommended_config();
    CHECK(rcfg.use_hadamard == 1, "recommended_config enables Hadamard");

    const int32_t V = 1024, K = 384, R = 128, N = 8;
    float * Wb   = (float *)malloc((size_t)V * (size_t)K * sizeof(float));
    float * Wd   = (float *)malloc((size_t)V * (size_t)R * sizeof(float));
    float * X    = (float *)malloc((size_t)N * (size_t)K * sizeof(float));
    float * H    = (float *)malloc((size_t)N * (size_t)R * sizeof(float));
    float * bias = (float *)malloc((size_t)V * sizeof(float));
    CHECK(Wb && Wd && X && H && bias, "alloc calib test");

    for (int32_t i = 0; i < V * K; ++i) Wb[i] = rng_normal() * 0.35f;
    for (int32_t i = 0; i < V * R; ++i) Wd[i] = rng_normal() * 0.35f;
    for (int32_t v = 0; v < V; ++v) bias[v] = rng_normal() * 1.5f;

    for (int32_t n = 0; n < N; ++n) {
        int32_t tok = (int32_t)(rng_u32() % (uint32_t)V);
        for (int32_t j = 0; j < K; ++j) X[n * K + j] = Wb[tok * K + j] * 0.5f + rng_normal() * 0.25f;
        for (int32_t j = 0; j < R; ++j) H[n * R + j] = Wd[tok * R + j] * 0.6f + rng_normal() * 0.25f;
    }

    popsieve_tensor tWb = { Wb, POPSIEVE_DTYPE_F32, V, K, 0 };
    popsieve_tensor tWd = { Wd, POPSIEVE_DTYPE_F32, V, R, 0 };
    popsieve_tensor tX  = { X,  POPSIEVE_DTYPE_F32, N, K, 0 };
    popsieve_tensor tH  = { H,  POPSIEVE_DTYPE_F32, N, R, 0 };

    popsieve_config cfg_b = popsieve_recommended_config();
    cfg_b.weight_bits = 1;
    popsieve_config cfg_d = popsieve_default_config();
    cfg_d.weight_bits = 2;

    popsieve_index idx_b, idx_d;
    CHECK(popsieve_build_index(&tWb, &cfg_b, &idx_b) == POPSIEVE_OK, "build 1b had base");
    CHECK(popsieve_build_index(&tWd, &cfg_d, &idx_d) == POPSIEVE_OK, "build 2b delta");
    /* Gaussian 1b gain ~= pi/2 (~1.57), 2b gain ~= 1.15-1.20 */
    CHECK(idx_b.score_gain > 1.40f && idx_b.score_gain < 1.75f, "1b empirical score_gain near pi/2");
    CHECK(idx_d.score_gain > 1.05f && idx_d.score_gain < 1.30f, "2b empirical score_gain near 1.15");

    popsieve_shortlist_params rp = popsieve_recommended_shortlist_params(&idx_b);
    CHECK(rp.energy_mode == POPSIEVE_ENERGY_FULL && fabsf(rp.clip_sigma - 2.4f) < 1e-5f,
          "recommended params select FULL + 2.4sigma for Hadamard");

    /* N-adaptive activation precision helper (N<=2 -> 3b@2.4s, N>=3 prob -> 2b@1.96s, N>=3 greedy -> 1b) */
    popsieve_shortlist_params ap1 = popsieve_adaptive_shortlist_params(&idx_b, 1, 0);
    popsieve_shortlist_params ap2 = popsieve_adaptive_shortlist_params(&idx_b, 2, 1);
    popsieve_shortlist_params ap0 = popsieve_adaptive_shortlist_params(&idx_b, 0, 1);
    popsieve_shortlist_params ap_null = popsieve_adaptive_shortlist_params(NULL, 6, 1);
    popsieve_shortlist_params ap6_prob = popsieve_adaptive_shortlist_params(&idx_b, 6, 0);
    popsieve_shortlist_params ap6_grd  = popsieve_adaptive_shortlist_params(&idx_b, 6, 1);
    popsieve_shortlist_params ap6_nohad = popsieve_adaptive_shortlist_params(&idx_d, 6, 1);
    CHECK(ap1.act_bits == 3 && fabsf(ap1.clip_sigma - 2.4f) < 1e-5f && ap1.energy_mode == POPSIEVE_ENERGY_FULL,
          "adaptive N=1 selects 3b@2.4s FULL");
    CHECK(ap2.act_bits == 3 && fabsf(ap2.clip_sigma - 2.4f) < 1e-5f,
          "adaptive N=2 greedy still selects 3b@2.4s (HBM-bound regime)");
    CHECK(ap0.act_bits == 3 && fabsf(ap0.clip_sigma - 2.4f) < 1e-5f,
          "adaptive N<=0 selects 3b@2.4s");
    CHECK(ap_null.act_bits == 3 && fabsf(ap_null.clip_sigma - 3.0f) < 1e-5f && ap_null.energy_mode == POPSIEVE_ENERGY_DYNAMIC_X,
          "adaptive NULL index returns default 3b DYNAMIC_X");
    CHECK(ap6_prob.act_bits == 2 && fabsf(ap6_prob.clip_sigma - 1.96f) < 1e-5f && ap6_prob.energy_mode == POPSIEVE_ENERGY_FULL,
          "adaptive N=6 prob selects 2b@1.96s FULL");
    CHECK(ap6_grd.act_bits == 1 && fabsf(ap6_grd.clip_sigma - 3.0f) < 1e-5f && ap6_grd.energy_mode == POPSIEVE_ENERGY_FULL,
          "adaptive N=6 greedy selects 1b FULL");
    CHECK(ap6_nohad.act_bits == 3 && fabsf(ap6_nohad.clip_sigma - 3.0f) < 1e-5f && ap6_nohad.energy_mode == POPSIEVE_ENERGY_DYNAMIC_X,
          "adaptive unrotated stays 3b DYNAMIC_X");

    /* Verify clip_sigma<=0 defaults to 1.96f for 2-bit Hadamard in popsieve_shortlist & popsieve_base_approx */
    {
        int32_t M_b = 2 * idx_b.n_waves;
        int32_t * ids_auto = (int32_t *)malloc((size_t)N * (size_t)M_b * sizeof(int32_t));
        int32_t * ids_196  = (int32_t *)malloc((size_t)N * (size_t)M_b * sizeof(int32_t));
        float * base_auto  = (float *)malloc((size_t)N * (size_t)idx_b.V_pad * sizeof(float));
        float * base_196   = (float *)malloc((size_t)N * (size_t)idx_b.V_pad * sizeof(float));
        CHECK(ids_auto && ids_196 && base_auto && base_196, "alloc 2b default clip check");
        popsieve_tensor t_ia = { ids_auto, POPSIEVE_DTYPE_I32, N, M_b, 0 };
        popsieve_tensor t_ie = { ids_196,  POPSIEVE_DTYPE_I32, N, M_b, 0 };
        popsieve_tensor t_ba = { base_auto, POPSIEVE_DTYPE_F32, N, idx_b.V_pad, 0 };
        popsieve_tensor t_be = { base_196,  POPSIEVE_DTYPE_F32, N, idx_b.V_pad, 0 };
        popsieve_shortlist_params p2a = ap6_prob; p2a.clip_sigma = 0.0f;
        CHECK(popsieve_shortlist(&idx_b, &tX, &p2a, &t_ia, NULL) == POPSIEVE_OK, "shortlist 2b auto clip");
        CHECK(popsieve_shortlist(&idx_b, &tX, &ap6_prob, &t_ie, NULL) == POPSIEVE_OK, "shortlist 2b 1.96s");
        CHECK(memcmp(ids_auto, ids_196, (size_t)N * (size_t)M_b * sizeof(int32_t)) == 0, "2b Had default clip == 1.96f");
        CHECK(popsieve_base_approx(&idx_b, &tX, 2, 0.0f, &t_ba, NULL) == POPSIEVE_OK, "base_approx 2b auto clip");
        CHECK(popsieve_base_approx(&idx_b, &tX, 2, 1.96f, &t_be, NULL) == POPSIEVE_OK, "base_approx 2b 1.96s");
        CHECK(memcmp(base_auto, base_196, (size_t)N * (size_t)idx_b.V_pad * sizeof(float)) == 0, "base_approx 2b Had default clip == 1.96f");
        free(ids_auto); free(ids_196); free(base_auto); free(base_196);
    }

    /* Extreme-magnitude FWHT overflow/underflow safety (1e37f and 1e-34f) */
    float * x_ext = (float *)malloc((size_t)2 * (size_t)K * sizeof(float));
    float * y_ext = (float *)malloc((size_t)2 * (size_t)K * sizeof(float));
    CHECK(x_ext && y_ext, "alloc extreme");
    for (int32_t j = 0; j < K; ++j) {
        x_ext[j]     = ((j & 1) ? 1.0f : -1.0f) * 1e37f;
        x_ext[K + j] = ((j & 1) ? 1.0f : -1.0f) * 1e-34f;
    }
    CHECK(popsieve_hadamard_apply(&idx_b, x_ext, y_ext, 2) == POPSIEVE_OK, "hadamard extreme scale");
    for (int32_t j = 0; j < 2 * K; ++j) {
        CHECK(isfinite(y_ext[j]), "hadamard extreme output finite");
    }
    free(x_ext); free(y_ext);

    /* Calibrated joint shortlist */
    float * approx_f32 = (float *)malloc((size_t)N * (size_t)idx_b.V_pad * sizeof(float));
    float * bias_perm  = (float *)malloc((size_t)idx_d.V_pad * sizeof(float));
    int32_t M = 2 * idx_d.n_waves;
    int32_t * cids = (int32_t *)malloc((size_t)N * (size_t)M * sizeof(int32_t));
    CHECK(approx_f32 && bias_perm && cids, "alloc calib joint");
    CHECK(popsieve_permute_bias(&idx_d, bias, bias_perm) == POPSIEVE_OK, "permute bias");
    popsieve_tensor t_approx = { approx_f32, POPSIEVE_DTYPE_F32, N, idx_b.V_pad, 0 };
    popsieve_tensor t_cids   = { cids, POPSIEVE_DTYPE_I32, N, M, 0 };
    CHECK(popsieve_base_approx(&idx_b, &tX, 3, 2.4f, &t_approx, NULL) == POPSIEVE_OK, "base_approx 2.4s");
    popsieve_shortlist_params jp = popsieve_default_shortlist_params();
    jp.r_per_wave = 2;
    CHECK(popsieve_joint_shortlist_calibrated(&t_approx, &idx_b, &idx_d, &tH, bias_perm, &jp, &t_cids, NULL) == POPSIEVE_OK,
          "joint_shortlist_calibrated");

    popsieve_epilog ep = { bias, 1.0f, 0.0f };
    float got_l[8]; int32_t got_i[8];
    popsieve_tensor t_gl = { got_l, POPSIEVE_DTYPE_F32, N, 1, 0 };
    popsieve_tensor t_gi = { got_i, POPSIEVE_DTYPE_I32, N, 1, 0 };
    CHECK(popsieve_joint_gather_rerank(&tWb, &tX, &tWd, &tH, &t_cids, NULL, 1, &ep, &t_gl, &t_gi, NULL) == POPSIEVE_OK, "calib rerank");
    for (int32_t n = 0; n < N; ++n) {
        float best_s = -INFINITY; int32_t best_id = -1;
        for (int32_t v = 0; v < V; ++v) {
            float z = bias[v];
            for (int32_t j = 0; j < K; ++j) z += Wb[v * K + j] * X[n * K + j];
            for (int32_t j = 0; j < R; ++j) z += Wd[v * R + j] * H[n * R + j];
            if (z > best_s) { best_s = z; best_id = v; }
        }
        CHECK(got_i[n] == best_id, "calibrated joint top-1 exact hit");
    }

    free(cids); free(bias_perm); free(approx_f32);
    popsieve_free_index(&idx_b); popsieve_free_index(&idx_d);
    free(Wb); free(Wd); free(X); free(H); free(bias);
    printf("PASS: test_calibration_and_recommendations (score_gain, 2.4sigma, calibrated joint, 1e37f/1e-34f FWHT)\n");
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_bitwise_exactness();
    rc |= test_dequant_formats();
    rc |= test_end_to_end_recall_and_features();
    rc |= test_joint_additive_head();
    rc |= test_edge_cases_and_validation();
    rc |= test_hadamard_rotation();
    rc |= test_calibration_and_recommendations();
    if (rc == 0) {
        printf("\nALL POPSIEVE C99 TESTS PASSED!\n");
    }
    return rc;
}
