/*
 * Native EdgeFace XS inference with 512 output components.
 * The default build accepts original EFXS and compact EFQ1 weights.
 * Build the CLI with make cli or the float reference with make cli-fp32.
 */

#include <stdio.h>
#include <limits.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef __AVX2__
#include <immintrin.h>
#ifdef __wasm_simd128__
#include "../include/wasm_compat.h"
#endif
#endif

/* Weight decryption (optional, linked from crypto/weight_crypto.c) */
#ifndef NO_CRYPTO
extern int weight_decrypt_inplace(uint8_t* raw, size_t raw_size, const char* license);
#endif

/* External ops */
extern void layer_norm_fp32(const float*, int, int, const float*, const float*, float, float*);
#ifdef __AVX2__
extern __m256 _mm256_exp_ps(__m256 x);
#endif
extern void gelu_fp32(float*, int);
extern void softmax_fp32(float*, int, int);
extern void matmul_fp32(const float*, const float*, float*, int, int, int);
extern void l2_normalize_fp32(float*, int, int, float);
extern void depthwise_conv_nxn_hwc_fp32(const float*, int, int, int, const float*, const float*, int, float*);

/* ============ Weight loader ============ */
#include "edgeface_packed.h"

typedef struct {
    float** tensors;   /* array of float pointers */
    int n_tensors;
    int compact_file;
    uint8_t* raw;      /* File image during loading, retained tensors after packing. */
    size_t raw_size;
    /* INT8 pre-packed MatMul weights */
    QuantScratch scratch;
    float *workspace;
    /* FP32 pre-packed MatMul weights */
    float* cached_position;
    PackedFP32* fp;    /* array, indexed same as tensors */
} Weights;

/* Float counts for the tensors read by the fixed EdgeFace XS graph. */
static const uint32_t xs_floats[] = {
    1536, 32, 32, 32, 288, 32, 32, 32, 608, 2432, 128, 1,
    1, 1, 2432, 608, 32, 32, 288, 32, 32, 32, 608, 2432,
    128, 2432, 608, 32, 32, 288, 32, 32, 32, 608, 2432, 128,
    2432, 608, 32, 32, 32, 32, 8192, 64, 1600, 64, 64, 64,
    2432, 9728, 256, 9728, 2432, 64, 64, 1600, 64, 64, 64, 2432,
    9728, 256, 9728, 2432, 64, 64, 288, 32, 3, 12544, 4096, 64,
    64, 64, 2432, 7296, 192, 5, 1, 1, 1, 1, 1, 1,
    4, 4, 3, 2432, 2432, 64, 64, 4, 64, 64, 2432, 9728,
    256, 9728, 2432, 64, 64, 64, 64, 25600, 100, 4900, 100, 100,
    100, 6000, 24000, 400, 24000, 6000, 100, 100, 4900, 100, 100, 100,
    6000, 24000, 400, 24000, 6000, 100, 100, 4900, 100, 100, 100, 6000,
    24000, 400, 24000, 6000, 100, 100, 4900, 100, 100, 100, 6000, 24000,
    400, 24000, 6000, 100, 100, 4900, 100, 100, 100, 6000, 24000, 400,
    24000, 6000, 100, 100, 4900, 100, 100, 100, 6000, 24000, 400, 24000,
    6000, 100, 100, 4900, 100, 100, 100, 6000, 24000, 400, 24000, 6000,
    100, 100, 4900, 100, 100, 100, 6000, 24000, 400, 24000, 6000, 100,
    100, 306, 34, 306, 34, 3, 100, 100, 6000, 18000, 300, 5,
    4, 4, 3, 6000, 6000, 100, 100, 4, 100, 100, 6000, 24000,
    400, 24000, 6000, 100, 100, 100, 100, 76800, 192, 15552, 192, 192,
    192, 22080, 88320, 768, 88320, 22080, 192, 192, 15552, 192, 192, 192,
    22080, 88320, 768, 88320, 22080, 192, 192, 432, 48, 432, 48, 432,
    48, 3, 192, 192, 22080, 66240, 576, 5, 4, 4, 3, 22080,
    22080, 192, 192, 4, 192, 192, 22080, 88320, 768, 88320, 22080, 192,
    192, 2, 1, 1, 192, 192, 2, 22080, 58880, 512,
};

typedef struct { int index, k, n, rows; } Projection;
static const Projection projections[] = {
    {8, 32, 19, 784}, {9, 19, 128, 784}, {14, 128, 19, 784}, {15, 19, 32, 784},
    {22, 32, 19, 784}, {23, 19, 128, 784}, {25, 128, 19, 784}, {26, 19, 32, 784},
    {33, 32, 19, 784}, {34, 19, 128, 784}, {36, 128, 19, 784}, {37, 19, 32, 784},
    {48, 64, 38, 196}, {49, 38, 256, 196}, {51, 256, 38, 196}, {52, 38, 64, 196},
    {59, 64, 38, 196}, {60, 38, 256, 196}, {62, 256, 38, 196}, {63, 38, 64, 196},
    {74, 64, 38, 196}, {75, 38, 192, 196}, {87, 64, 38, 196}, {88, 38, 64, 196},
    {94, 64, 38, 196}, {95, 38, 256, 196}, {97, 256, 38, 196}, {98, 38, 64, 196},
    {109, 100, 60, 49}, {110, 60, 400, 49}, {112, 400, 60, 49}, {113, 60, 100, 49},
    {120, 100, 60, 49}, {121, 60, 400, 49}, {123, 400, 60, 49}, {124, 60, 100, 49},
    {131, 100, 60, 49}, {132, 60, 400, 49}, {134, 400, 60, 49}, {135, 60, 100, 49},
    {142, 100, 60, 49}, {143, 60, 400, 49}, {145, 400, 60, 49}, {146, 60, 100, 49},
    {153, 100, 60, 49}, {154, 60, 400, 49}, {156, 400, 60, 49}, {157, 60, 100, 49},
    {164, 100, 60, 49}, {165, 60, 400, 49}, {167, 400, 60, 49}, {168, 60, 100, 49},
    {175, 100, 60, 49}, {176, 60, 400, 49}, {178, 400, 60, 49}, {179, 60, 100, 49},
    {186, 100, 60, 49}, {187, 60, 400, 49}, {189, 400, 60, 49}, {190, 60, 100, 49},
    {200, 100, 60, 49}, {201, 60, 300, 49}, {207, 100, 60, 49}, {208, 60, 100, 49},
    {214, 100, 60, 49}, {215, 60, 400, 49}, {217, 400, 60, 49}, {218, 60, 100, 49},
    {229, 192, 115, 9}, {230, 115, 768, 9}, {232, 768, 115, 9}, {233, 115, 192, 9},
    {240, 192, 115, 9}, {241, 115, 768, 9}, {243, 768, 115, 9}, {244, 115, 192, 9},
    {256, 192, 115, 9}, {257, 115, 576, 9}, {263, 192, 115, 9}, {264, 115, 192, 9},
    {270, 192, 115, 9}, {271, 115, 768, 9}, {273, 768, 115, 9}, {274, 115, 192, 9},
};

#define XS_COUNT (sizeof(xs_floats) / sizeof(xs_floats[0]))

#ifndef FACEX_FP32_ONLY
/* This selection defines the EFQ1 layout. Version the format before changing it. */
static int quantized(const Projection* p) {
    return p->n >= 8 && p->k * p->n >= 4096;
}

static const Projection* compact_projection(size_t index) {
    for (size_t i = 0; i < sizeof(projections)/sizeof(*projections); i++) {
        const Projection* p = &projections[i];
        if ((size_t)p->index == index && quantized(p)) return p;
    }
    return NULL;
}

/* EFQ1 stores scales followed by signed channel rows, independent of SIMD
 * packing. All other tensors retain their original float representation. */
static size_t compact_bytes(size_t index) {
    const Projection* p = compact_projection(index);
    return p ? p->n * (sizeof(float) + (size_t)p->k) : xs_floats[index] * sizeof(float);
}

#if defined(__PCLMUL__) && defined(__SSE2__)
#include <wmmintrin.h>

/* Fold a reflected 128 bit block into a later block in GF(2). For a gap
 * of n bits, the low and high multipliers are the 64 bit reversals of
 * x^(n+63) and x^(n-1) modulo 0x104c11db7. The one bit offset accounts
 * for the 127 significant bits of a carryless product. */
static inline __m128i xs_crc_fold(__m128i a, __m128i b, __m128i factors) {
    __m128i lo = _mm_clmulepi64_si128(a, factors, 0x00);
    __m128i hi = _mm_clmulepi64_si128(a, factors, 0x11);
    return _mm_xor_si128(b, _mm_xor_si128(lo, hi));
}

static uint32_t xs_crc32(const uint8_t* bytes, size_t size) {
    uint32_t crc = UINT32_MAX;
    uint8_t tail[16 + 63];
    if (size >= 64) {
        const __m128i step = _mm_set_epi64x(0xcad38e8f00000000ULL, 0x653d982200000000ULL);
        const __m128i join = _mm_set_epi64x(0x9ba54c6f00000000ULL, 0x65673b4600000000ULL);
        __m128i lanes[4];
        memcpy(lanes, bytes, 64);
        lanes[0] = _mm_xor_si128(lanes[0], _mm_cvtsi32_si128(-1));
        bytes += 64;
        size -= 64;
        while (size >= 64) {
            for (int i = 0; i < 4; i++) {
                __m128i block;
                memcpy(&block, bytes + 16 * i, 16);
                lanes[i] = xs_crc_fold(lanes[i], block, step);
            }
            bytes += 64;
            size -= 64;
        }
        for (int i = 1; i < 4; i++)
            lanes[0] = xs_crc_fold(lanes[0], lanes[i], join);

        /* The initial state is already folded into the first lane. */
        memcpy(tail, lanes, 16);
        memcpy(tail + 16, bytes, size);
        bytes = tail;
        size += 16;
        crc = 0;
    }
    for (size_t i = 0; i < size; i++) {
        crc ^= bytes[i];
        for (int bit = 0; bit < 8; bit++)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    }
    return ~crc;
}
#else
static uint32_t xs_crc32(const uint8_t* bytes, size_t size) {
    uint32_t table[8][256];
    for (unsigned i = 0; i < 256; i++) {
        uint32_t x = i;
        for (int bit = 0; bit < 8; bit++) x = (x >> 1) ^ ((x & 1) ? 0xedb88320u : 0);
        table[0][i] = x;
    }
    /* Each successive table advances a byte contribution by eight bits.
     * This lets the CPU evaluate eight lookups independently per block. */
    for (int t = 1; t < 8; t++) {
        for (unsigned i = 0; i < 256; i++) {
            uint32_t x = table[t - 1][i];
            table[t][i] = table[0][x & 255] ^ (x >> 8);
        }
    }
    uint32_t crc = UINT32_MAX;
    while (size >= 8) {
        crc = table[7][(crc ^ bytes[0]) & 255] ^
              table[6][((crc >> 8) ^ bytes[1]) & 255] ^
              table[5][((crc >> 16) ^ bytes[2]) & 255] ^
              table[4][(crc >> 24) ^ bytes[3]] ^
              table[3][bytes[4]] ^ table[2][bytes[5]] ^
              table[1][bytes[6]] ^ table[0][bytes[7]];
        bytes += 8;
        size -= 8;
    }
    for (size_t i = 0; i < size; i++) crc = table[0][(crc ^ bytes[i]) & 255] ^ (crc >> 8);
    return ~crc;
}
#endif

static int quantize_projection(const float* input, int K, int N, float* scales, int8_t* rows) {
    for (int n = 0; n < N; n++) {
        float mx = 0;
        for (int k = 0; k < K; k++) {
            float v = fabsf(input[k * N + n]);
            if (!isfinite(v)) return -1;
            if (v > mx) mx = v;
        }
        scales[n] = (mx > 1e-8f) ? mx / 127.0f : 1e-8f;
        for (int k = 0; k < K; k++) {
            float v = input[k * N + n] / scales[n];
            int q = (int)(v + (v >= 0 ? 0.5f : -0.5f));
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            rows[n * K + k] = (int8_t)q;
        }
    }
    return 0;
}
#endif

static int load_weights(const char* path, Weights* w, const char* license_key) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;

    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long length = ftell(f);
    if (length < 8) { fclose(f); return -1; }
    rewind(f);
    w->raw_size = (size_t)length;
    w->raw = malloc(w->raw_size);
    int ok = w->raw && fread(w->raw, 1, w->raw_size, f) == w->raw_size;
    fclose(f);
    if (!ok) return -1;

    uint8_t* payload = w->raw;
    size_t size = w->raw_size;
#ifndef NO_CRYPTO
    if (size >= 20 && memcmp(payload, "EFXE", 4) == 0) {
        if (!license_key || !*license_key) return -3;
        int rc = weight_decrypt_inplace(payload, size, license_key);
        if (rc) return rc;
        payload += 20;
        size -= 20;
    }
#endif
    if (size < 8) return -1;
    w->compact_file = memcmp(payload, "EFQ1", 4) == 0;
    if (w->compact_file) {
#ifdef FACEX_FP32_ONLY
        fprintf(stderr, "Compact weights require the default mixed precision build\n");
        return -1;
#else
        if (size < 12) return -1;
        size -= 4;
        uint32_t stored;
        memcpy(&stored, payload + size, 4);
        if (xs_crc32(payload, size) != stored) return -1;
#endif
    } else if (memcmp(payload, "EFXS", 4) != 0) return -1;
    uint32_t n;
    memcpy(&n, payload + 4, sizeof(n));
    const size_t required_count = XS_COUNT;
    if (w->compact_file && n != required_count) return -1;
    if (n < required_count || n > (size - 8) / 4 || n > INT_MAX) return -1;
    w->n_tensors = (int)n;
    w->tensors = calloc(n, sizeof(*w->tensors));
    if (!w->tensors) return -1;
    size_t off = 8;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t bytes;
        if (size-off < sizeof(bytes)) return -1;
        memcpy(&bytes, payload+off, sizeof(bytes));
        off += sizeof(bytes);
        if (bytes > size - off || bytes % sizeof(float)) return -1;
#ifndef FACEX_FP32_ONLY
        if (w->compact_file && bytes != compact_bytes(i)) return -1;
#endif
        if (!w->compact_file && i < required_count && bytes / sizeof(float) < xs_floats[i])
            return -1;
        w->tensors[i] = (float*)(payload+off);
        off += bytes;
    }
    return w->compact_file && off != size ? -1 : 0;
}

#define W(idx) (weights->tensors[idx])

/* Forward declarations */
static void matmul_wp(const float* A, float* C,
                      int M, int K, int N, const PackedFP32* fp);
static void matmul_wpb(const float* A, float* C, const float* bias,
                       int M, int K, int N, const PackedFP32* fp);

/* ============ XCA (Cross-Covariance Attention) Block ============ */
/* EdgeFace XCA: Split+DW conv → pos embed →
 * LN → QKV project → reshape [n_heads, head_dim, HW] →
 * L2 norm Q,K along HW → Q@K^T * temperature → softmax → @V →
 * reshape → project → gamma_xca * output + residual → LN → MLP → gamma + residual */

/* DW conv for XCA: CASCADED structure.
 * Split channels → Conv(split_0) → result_0
 * → result_0 + split_1 → Conv → result_1
 * → result_1 + split_2 → Conv → result_2
 * → Concat [result_0, result_1, ..., result_{n-1}, split_last_unchanged]
 * Input/output in NCHW. Each conv weight is [split_ch, 1, K, K] DW conv. */
static void xca_dw_conv_nchw(const float* in_nchw, int C, int H, int W,
                              int n_splits, const int* split_sizes,
                              int n_convs, const float** conv_ws, const float** conv_bs,
                              int K, float* out_nchw, float* conv_scratch) {
    int HW = H * W;
    int pad = K / 2;
    int ch_offset = 0;
    float* prev_result = NULL; /* pointer to previous conv result in out_nchw */

    for (int s = 0; s < n_splits; s++) {
        int sc = split_sizes[s];
        if (s < n_convs && conv_ws[s]) {
            const float* w = conv_ws[s]; /* [sc, 1, K, K] */
            const float* b = conv_bs[s]; /* [sc] */

            /* Prepare input: for first conv, use split directly.
             * For subsequent convs, input = prev_result + current_split */
            const float* conv_in;
            if (s == 0) {
                conv_in = in_nchw + (size_t)ch_offset * HW; /* split_0 */
            } else {
                /* Add prev_result + current_split → scratch */
                const float* split_data = in_nchw + (size_t)ch_offset * HW;
                for (int i = 0; i < sc * HW; i++)
                    conv_scratch[i] = prev_result[i] + split_data[i];
                conv_in = conv_scratch;
            }

            /* DW conv */
            float* result = out_nchw + (size_t)ch_offset * HW;
            for (int c = 0; c < sc; c++) {
                for (int oy = 0; oy < H; oy++)
                    for (int ox = 0; ox < W; ox++) {
                        float sum = b ? b[c] : 0;
                        for (int ky = 0; ky < K; ky++) {
                            int iy = oy - pad + ky;
                            if (iy < 0 || iy >= H) continue;
                            for (int kx = 0; kx < K; kx++) {
                                int ix = ox - pad + kx;
                                if (ix < 0 || ix >= W) continue;
                                sum += conv_in[c * HW + iy * W + ix] *
                                       w[(c * K + ky) * K + kx];
                            }
                        }
                        result[c * HW + oy * W + ox] = sum;
                    }
            }
            prev_result = result;
        } else {
            /* Copy unchanged */
            memcpy(out_nchw + (size_t)ch_offset * HW,
                   in_nchw + (size_t)ch_offset * HW,
                   (size_t)sc * HW * sizeof(float));
        }
        ch_offset += sc;
    }
}

void xca_block(float* x_hwc, int H, int W, int C,
                      const float* gamma_xca, const float* gamma,
                      /* DW conv for split heads */
                      int n_dw_splits, const int* dw_split_sizes,
                      int n_dw_convs, const float** dw_ws, const float** dw_bs, int dw_K,
                      /* Position embedding: Conv1x1 on CONSTANT pos map */
                      const float* pos_const_nchw, /* [1,C,H,W] or NULL */
                      const float* pos_w, const float* pos_b, /* Conv1x1 [C,C,1,1] OIHW */
                      /* XCA attention */
                      const float* xca_ln_w, const float* xca_ln_b,
                      const float* qkv_w0, const float* qkv_w1, const float* qkv_b,
                      const float* temperature, int n_heads,
                      const float* proj_w0, const float* proj_w1, const float* proj_b,
                      /* Post-attention MLP */
                      const float* ln_w, const float* ln_b,
                      const float* mlp_w0, const float* mlp_w1, const float* mlp_b1,
                      const float* mlp_w2, const float* mlp_w3, const float* mlp_b3,
                      int rank, int hidden,
                      float* tmp,
                      const PackedFP32* fp_qkv0, const PackedFP32* fp_qkv1,
                      const PackedFP32* fp_proj0, const PackedFP32* fp_proj1,
                      const PackedFP32* fp_mlp0, const PackedFP32* fp_mlp1,
                      const PackedFP32* fp_mlp2, const PackedFP32* fp_mlp3)
{
    int HW = H * W;
    int head_dim = C / n_heads;

    /* Workspace layout: residual, nchw buf, qkv, attention scratch */
    float* residual = tmp;
    float* nchw_buf = residual + HW * C;
    float* t1 = nchw_buf + C * HW;  /* after NCHW buffer */
    float* t2 = t1 + HW * C * 3 + HW * rank; /* scratch */

    /* Save ORIGINAL input as residual for MLP at the end */
    float* residual_orig = residual;
    float* residual_dw = nchw_buf; /* reuse nchw_buf for second residual after DW section */
    memcpy(residual_orig, x_hwc, (size_t)HW * C * sizeof(float));

    /* 1. DW conv: HWC→NCHW, split/conv/concat, NCHW→HWC */
    if (n_dw_convs > 0 && dw_ws) {
        /* HWC → NCHW (use t1 as temp) */
        float* nchw_in = t1;
        for (int hw = 0; hw < HW; hw++)
            for (int c = 0; c < C; c++)
                nchw_in[c * HW + hw] = x_hwc[hw * C + c];

        float* nchw_out = nchw_in + C * HW; /* separate output */
        float* conv_scratch = nchw_out + C * HW; /* scratch for cascaded adds */
        xca_dw_conv_nchw(nchw_in, C, H, W, n_dw_splits, dw_split_sizes,
                         n_dw_convs, dw_ws, dw_bs, dw_K, nchw_out, conv_scratch);

        /* NCHW → HWC */
        for (int hw = 0; hw < HW; hw++)
            for (int c = 0; c < C; c++)
                x_hwc[hw * C + c] = nchw_out[c * HW + hw];
    }

    /* 2. Position embedding: add pre-computed constant (cached at load time) */
    if (pos_const_nchw) {
        /* pos_const_nchw now points to pre-computed [HW, C] HWC result */
        int i = 0;
#ifdef __AVX2__
        for (; i + 8 <= HW * C; i += 8) {
            __m256 v = _mm256_add_ps(_mm256_loadu_ps(x_hwc + i), _mm256_loadu_ps(pos_const_nchw + i));
            _mm256_storeu_ps(x_hwc + i, v);
        }
#endif
        for (; i < HW * C; i++) x_hwc[i] += pos_const_nchw[i];
    }

    /* Save x_after_dw_pos as residual for attention */
    memcpy(residual_dw, x_hwc, (size_t)HW * C * sizeof(float));

    /* 3. LayerNorm */
    layer_norm_fp32(x_hwc, HW, C, xca_ln_w, xca_ln_b, 1e-6f, x_hwc);

    /* 4. QKV projection: LoRaLin [HW,C] → [HW,3C] */
    int qkv_dim = C * 3;
    float* qkv = t1;
    float* qkv_temp = t1 + HW * qkv_dim;
    matmul_wp(x_hwc, qkv_temp, HW, C, rank, fp_qkv0);
    matmul_wp(qkv_temp, qkv, HW, rank, qkv_dim, fp_qkv1);
    /* Add bias */
    for (int hw = 0; hw < HW; hw++)
        for (int d = 0; d < qkv_dim; d++)
            qkv[hw * qkv_dim + d] += qkv_b[d];

    /* 5. Reshape QKV: [HW, 3C] → [HW, 3, n_heads, head_dim] →
     *    transpose to [3, n_heads, head_dim, HW] → split Q,K,V */
    /* Each Q,K,V: [n_heads, head_dim, HW] */
    float* Q_nhd = t2;  /* [n_heads, head_dim, HW] */
    float* K_nhd = Q_nhd + n_heads * head_dim * HW;
    float* V_nhd = K_nhd + n_heads * head_dim * HW;

    /* QKV layout from LoRaLin: [HW, 3*C] where 3*C = Q0..QC, K0..KC, V0..VC
     * But ONNX reshape is [HW, 3, n_heads, head_dim], so element at
     * qkv[hw, q, h, d] = qkv_flat[hw * 3*n_heads*head_dim + q*n_heads*head_dim + h*head_dim + d]
     * Transpose to [q, h, d, hw]: Q[h,d,hw] = qkv[hw, 0, h, d] */
    for (int hw = 0; hw < HW; hw++)
        for (int h = 0; h < n_heads; h++)
            for (int d = 0; d < head_dim; d++) {
                int qkv_idx = hw * qkv_dim + 0 * C + h * head_dim + d;
                Q_nhd[h * head_dim * HW + d * HW + hw] = qkv[qkv_idx];
                qkv_idx = hw * qkv_dim + 1 * C + h * head_dim + d;
                K_nhd[h * head_dim * HW + d * HW + hw] = qkv[qkv_idx];
                qkv_idx = hw * qkv_dim + 2 * C + h * head_dim + d;
                V_nhd[h * head_dim * HW + d * HW + hw] = qkv[qkv_idx];
            }

    /* 6. L2 normalize Q and K along HW dim — AVX2 vectorized */
    for (int h = 0; h < n_heads; h++)
        for (int d = 0; d < head_dim; d++) {
            float* q_row = Q_nhd + h * head_dim * HW + d * HW;
            float* k_row = K_nhd + h * head_dim * HW + d * HW;
            float q_norm = 0, k_norm = 0;
            int hw = 0;
#ifdef __AVX2__
            __m256 vqn = _mm256_setzero_ps(), vkn = _mm256_setzero_ps();
            for (; hw + 8 <= HW; hw += 8) {
                __m256 q = _mm256_loadu_ps(q_row + hw);
                __m256 k = _mm256_loadu_ps(k_row + hw);
                vqn = _mm256_fmadd_ps(q, q, vqn);
                vkn = _mm256_fmadd_ps(k, k, vkn);
            }
            /* Horizontal sum */
            __m128 lo, hi;
            lo = _mm256_castps256_ps128(vqn); hi = _mm256_extractf128_ps(vqn, 1);
            lo = _mm_add_ps(lo, hi); lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
            q_norm = _mm_cvtss_f32(lo);
            lo = _mm256_castps256_ps128(vkn); hi = _mm256_extractf128_ps(vkn, 1);
            lo = _mm_add_ps(lo, hi); lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
            k_norm = _mm_cvtss_f32(lo);
#endif
            for (; hw < HW; hw++) { q_norm += q_row[hw]*q_row[hw]; k_norm += k_row[hw]*k_row[hw]; }
            float q_inv = 1.0f / sqrtf(q_norm > 1e-24f ? q_norm : 1e-24f);
            float k_inv = 1.0f / sqrtf(k_norm > 1e-24f ? k_norm : 1e-24f);
            hw = 0;
#ifdef __AVX2__
            __m256 vqi = _mm256_set1_ps(q_inv), vki = _mm256_set1_ps(k_inv);
            for (; hw + 8 <= HW; hw += 8) {
                _mm256_storeu_ps(q_row + hw, _mm256_mul_ps(_mm256_loadu_ps(q_row + hw), vqi));
                _mm256_storeu_ps(k_row + hw, _mm256_mul_ps(_mm256_loadu_ps(k_row + hw), vki));
            }
#endif
            for (; hw < HW; hw++) { q_row[hw] *= q_inv; k_row[hw] *= k_inv; }
        }

    /* 7. Per-head channel attention using matmul_fp32 for Q@K^T and attn@V */
    float* attn_buf = V_nhd + n_heads * head_dim * HW;
    /* Transpose K: [head_dim, HW] → [HW, head_dim] for matmul compatibility */
    float* K_T = attn_buf + n_heads * head_dim * head_dim; /* temp [HW, head_dim] per head */
    for (int h = 0; h < n_heads; h++) {
        float* Q_h = Q_nhd + h * head_dim * HW;  /* [head_dim, HW] */
        float* K_h = K_nhd + h * head_dim * HW;  /* [head_dim, HW] */
        float* A_h = attn_buf + h * head_dim * head_dim; /* [head_dim, head_dim] */

        /* Transpose K_h [head_dim, HW] → K_T [HW, head_dim] */
        for (int d = 0; d < head_dim; d++)
            for (int s = 0; s < HW; s++)
                K_T[s * head_dim + d] = K_h[d * HW + s];

        /* A = Q @ K^T: [head_dim, HW] @ [HW, head_dim] = [head_dim, head_dim] */
        matmul_fp32(Q_h, K_T, A_h, head_dim, HW, head_dim);

        /* Scale by temperature */
        if (temperature) {
            float temp = temperature[h];
#ifdef __AVX2__
            __m256 vt = _mm256_set1_ps(temp);
            int i = 0;
            for (; i + 8 <= head_dim * head_dim; i += 8)
                _mm256_storeu_ps(A_h + i, _mm256_mul_ps(_mm256_loadu_ps(A_h + i), vt));
            for (; i < head_dim * head_dim; i++) A_h[i] *= temp;
#else
            for (int i = 0; i < head_dim * head_dim; i++) A_h[i] *= temp;
#endif
        }

        /* Softmax per row */
        softmax_fp32(A_h, head_dim, head_dim);

        /* out = A @ V: [head_dim, head_dim] @ [head_dim, HW] = [head_dim, HW] */
        float* V_h = V_nhd + h * head_dim * HW;
        float* out_h = Q_nhd + h * head_dim * HW; /* reuse Q buffer */
        matmul_fp32(A_h, V_h, out_h, head_dim, head_dim, HW);
    }

    /* 8. Reshape attention output: [n_heads, head_dim, HW] → [HW, C] */
    for (int hw = 0; hw < HW; hw++)
        for (int h = 0; h < n_heads; h++)
            for (int d = 0; d < head_dim; d++)
                x_hwc[hw * C + h * head_dim + d] = Q_nhd[h * head_dim * HW + d * HW + hw];

    /* 9. Output projection: LoRaLin [HW,C] → [HW,C] */
    float* proj_temp = t1;
    matmul_wp(x_hwc, proj_temp, HW, C, rank, fp_proj0);
    matmul_wp(proj_temp, x_hwc, HW, rank, C, fp_proj1);
    for (int hw = 0; hw < HW; hw++)
        for (int c = 0; c < C; c++)
            x_hwc[hw*C+c] += proj_b[c];

    /* 10. gamma_xca * output + residual_dw (attention residual = after DW+pos) */
    for (int hw = 0; hw < HW; hw++)
        for (int c = 0; c < C; c++)
            x_hwc[hw*C+c] = x_hwc[hw*C+c] * gamma_xca[c] + residual_dw[hw*C+c];

    /* 11. LN + MLP + gamma + residual_orig (MLP residual = original block input) */
    layer_norm_fp32(x_hwc, HW, C, ln_w, ln_b, 1e-6f, x_hwc);

    float* mt1 = t1;
    float* mt2 = mt1 + HW * rank;
    matmul_wp(x_hwc, mt1, HW, C, rank, fp_mlp0);
    matmul_wp(mt1, mt2, HW, rank, hidden, fp_mlp1);
    for (int hw = 0; hw < HW; hw++)
        for (int h_ = 0; h_ < hidden; h_++)
            mt2[hw*hidden+h_] += mlp_b1[h_];
    gelu_fp32(mt2, HW * hidden);
    matmul_wp(mt2, mt1, HW, hidden, rank, fp_mlp2);
    matmul_wp(mt1, x_hwc, HW, rank, C, fp_mlp3);
    for (int hw = 0; hw < HW; hw++)
        for (int c = 0; c < C; c++)
            x_hwc[hw*C+c] = (x_hwc[hw*C+c] + mlp_b3[c]) * gamma[c] + residual_orig[hw*C+c];
}

/* ============ Conv2D FP32 (HWC in → HWC out) ============ */
/* Standard conv with OIHW weights, operating on HWC tensors.
 * AVX2 optimized: vectorize across output channels (Cout). */
/* conv2d_hwc with pre-transposed weights in [Cin*KK, Cout] layout.
 * At load time, call conv2d_hwc_reorder_weights() to transpose OIHW → [Cin*KK, Cout]. */
static int reorder_conv_weights(float* w, int Cout, int Cin, int KK) {
    /* In-place transpose from [Cout, Cin*KK] to [Cin*KK, Cout] */
    float* tmp = (float*)malloc((size_t)Cout * Cin * KK * sizeof(float));
    if (!tmp) return -1;
    memcpy(tmp, w, (size_t)Cout * Cin * KK * sizeof(float));
    for (int co = 0; co < Cout; co++)
        for (int ci_ki = 0; ci_ki < Cin * KK; ci_ki++)
            w[ci_ki * Cout + co] = tmp[co * Cin * KK + ci_ki];
    free(tmp);
    return 0;
}

void conv2d_hwc_reorder_weights(float* w, int Cout, int Cin, int KK) {
    (void)reorder_conv_weights(w, Cout, Cin, KK);
}

#ifdef __AVX512F__
/* Accumulate an entire downsample pixel before writing it. The tap and
 * channel order matches the general convolution, including the bias. */
static inline void downsample_pixel(const float* in, int cin, int width,
                                    const float* weights, const float* bias,
                                    int cout, float* out) {
    int blocks = (cout + 15) / 16;
    __mmask16 last = 0xffffu >> (16 * blocks - cout);
    __m512 acc[12];
    for (int b = 0; b < blocks; b++)
        acc[b] = _mm512_maskz_loadu_ps(b + 1 == blocks ? last : 0xffff, bias + b * 16);
    for (int tap = 0; tap < 4; tap++) {
        const float* src = in + ((tap / 2) * width + tap % 2) * cin;
        for (int c = 0; c < cin; c++) {
            __m512 x = _mm512_set1_ps(src[c]);
            const float* row = weights + (4 * c + tap) * cout;
            for (int b = 0; b < blocks; b++) {
                __mmask16 mask = b + 1 == blocks ? last : 0xffff;
                acc[b] = _mm512_fmadd_ps(x, _mm512_maskz_loadu_ps(mask, row + b * 16), acc[b]);
            }
        }
    }
    for (int b = 0; b < blocks; b++)
        _mm512_mask_storeu_ps(out + b * 16, b + 1 == blocks ? last : 0xffff, acc[b]);
}
#endif

void conv2d_hwc(const float* in_hwc, int Cin, int H, int W,
                       const float* w, /* REORDERED to [Cin*KK, Cout] */
                       const float* b, int Cout, int K, int stride,
                       float* out_hwc) {
    int Ho = (H - K) / stride + 1, Wo = (W - K) / stride + 1;
    int KK = K * K;
    for (int oy = 0; oy < Ho; oy++)
        for (int ox = 0; ox < Wo; ox++) {
            float* o = out_hwc + ((size_t)oy * Wo + ox) * Cout;
#ifdef __AVX512F__
            if (K == 2 && stride == 2 && b) {
                const float* input = in_hwc + ((size_t)oy * W + ox) * 2 * Cin;
                switch (Cout) {
                    case 64: downsample_pixel(input, Cin, W, w, b, 64, o); continue;
                    case 100: downsample_pixel(input, Cin, W, w, b, 100, o); continue;
                    case 192: downsample_pixel(input, Cin, W, w, b, 192, o); continue;
                }
            }
#endif
            int co = 0;
#ifdef __AVX2__
            for (; co + 8 <= Cout; co += 8)
                _mm256_storeu_ps(o + co, b ? _mm256_loadu_ps(b + co) : _mm256_setzero_ps());
#endif
            for (; co < Cout; co++) o[co] = b ? b[co] : 0;
            for (int ky = 0; ky < K; ky++)
                for (int kx = 0; kx < K; kx++) {
                    int iy = oy * stride + ky, ix = ox * stride + kx;
                    const float* inp = in_hwc + ((size_t)iy * W + ix) * Cin;
                    int ki = ky * K + kx;
                    for (int ci = 0; ci < Cin; ci++) {
                        float in_val = inp[ci];
                        /* Reordered w: w[(ci*KK+ki)*Cout + co] — CONTIGUOUS along Cout! */
                        const float* wrow = w + (size_t)(ci * KK + ki) * Cout;
                        co = 0;
#ifdef __AVX512F__
                        __m512 va512 = _mm512_set1_ps(in_val);
                        for (; co + 16 <= Cout; co += 16)
                            _mm512_storeu_ps(o+co, _mm512_fmadd_ps(va512,
                                _mm512_loadu_ps(wrow+co), _mm512_loadu_ps(o+co)));
#endif
#ifdef __AVX2__
                        __m256 va = _mm256_set1_ps(in_val);
                        for (; co + 8 <= Cout; co += 8)
                            _mm256_storeu_ps(o+co, _mm256_fmadd_ps(va,
                                _mm256_loadu_ps(wrow+co), _mm256_loadu_ps(o+co)));
#endif
                        for (; co < Cout; co++) o[co] += in_val * wrow[co];
                    }
                }
        }
}

/* ============ Conv2D FP32 (NCHW) ============ */
static void conv2d(const float* in, int Cin, int H, int W,
                   const float* w, const float* b, int Cout, int K, int stride,
                   float* out) {
    int Ho = (H - K) / stride + 1, Wo = (W - K) / stride + 1;
    for (int co = 0; co < Cout; co++) {
        float bias = b ? b[co] : 0;
        for (int oy = 0; oy < Ho; oy++)
            for (int ox = 0; ox < Wo; ox++) {
                float sum = bias;
                for (int ci = 0; ci < Cin; ci++)
                    for (int ky = 0; ky < K; ky++)
                        for (int kx = 0; kx < K; kx++)
                            sum += in[((size_t)ci*H + oy*stride+ky)*W + ox*stride+kx] *
                                   w[(((size_t)co*Cin+ci)*K+ky)*K+kx];
                out[((size_t)co*Ho+oy)*Wo+ox] = sum;
            }
    }
}

/* ============ MatMul with optional INT8 acceleration ============ */
/* Use matmul that checks for pre-packed FP32 or INT8 weights */
extern void matmul_fp32_packed(const float*, const float*, float*, int, int, int);

/* Packed FP32 matmul — uses pre-packed weights for cache-friendly access.
 * Optional bias: added to each output row during store (avoids separate pass). */
extern void matmul_fp32_packed_bias(const float*, const float*, const float*, float*, int, int, int);

extern void matmul_specialized(const float*, const float*, float*, int, int, int);
extern void matmul_jit_or_packed(const float*, const float*, float*, int, int, int);


/* Zero-overhead matmul: INT8 when available, FP32 fallback */
static inline void matmul_wp(const float* A, float* C,
                             int M, int K, int N, const PackedFP32* fp)
{
#ifndef FACEX_FP32_ONLY
    if (fp->quant.packed) {
#ifdef __AVX512VNNI__
        matmul_projection_vnni(A, C, M, K, N, &fp->quant, fp->scratch);
#else
        matmul_dynamic_int8(A, M, K, N, fp->quant.packed, fp->quant.col_sums,
                            fp->quant.w_scales, C, fp->scratch);
#endif
        return;
    }
#endif
    matmul_fp32_packed(A, fp->data, C, M, fp->K, fp->N);
}
static void matmul_wpb(const float* A, float* C, const float* bias,
                       int M, int K, int N, const PackedFP32* fp)
{
    if (fp && fp->data)
        matmul_fp32_packed_bias(A, fp->data, bias, C, M, K, N);
}

/* ============ Threaded MLP worker (file scope for proper compilation) ============ */
#include "threadpool.h"
typedef struct {
    float *x, *t1, *t2, *residual;
    const float *gamma, *mlp_b1, *mlp_b3;
    const PackedFP32 *fp0, *fp1, *fp2, *fp3;
    int C, rank, hidden;
} MlpCtx;

static void _mlp_rows(void* ctx_, int start, int end) {
    MlpCtx* g = (MlpCtx*)ctx_;
    int rows = end - start;
    if (rows <= 0) return;
    float* x_s = g->x + start * g->C;
    float* t1_s = g->t1 + start * g->rank;
    float* t2_s = g->t2 + start * g->hidden;
    float* res_s = g->residual + start * g->C;
    matmul_fp32_packed(x_s, g->fp0->data, t1_s, rows, g->fp0->K, g->fp0->N);
    matmul_fp32_packed(t1_s, g->fp1->data, t2_s, rows, g->fp1->K, g->fp1->N);
    for (int r = 0; r < rows; r++) {
        float* row = t2_s + r * g->hidden;
        for (int h = 0; h < g->hidden; h++) row[h] += g->mlp_b1[h];
    }
    gelu_fp32(t2_s, rows * g->hidden);
    matmul_fp32_packed(t2_s, g->fp2->data, t1_s, rows, g->fp2->K, g->fp2->N);
    matmul_fp32_packed(t1_s, g->fp3->data, x_s, rows, g->fp3->K, g->fp3->N);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < g->C; c++)
            x_s[r*g->C+c] = (x_s[r*g->C+c] + g->mlp_b3[c]) * g->gamma[c] + res_s[r*g->C+c];
}

/* ============ ConvNeXt Block (HWC in/out, NCHW for DW) ============ */
/* x[HW,C] → LN → DW Conv → gamma*x → LN → MLP(4 MatMul) → +residual */
void convnext_block(float* x_hwc, int H, int W, int C,
                           const float* gamma,
                           const float* dw_w, const float* dw_b, int K,
                           const float* ln_w, const float* ln_b,
                           const float* mlp_w0, const float* mlp_w1,
                           const float* mlp_b1,
                           const float* mlp_w2, const float* mlp_w3,
                           const float* mlp_b3,
                           int rank, int hidden,
                           float* tmp,
                           const PackedFP32* fp0, const PackedFP32* fp1,
                           const PackedFP32* fp2, const PackedFP32* fp3)
{
    int HW = H * W;
    /* The skip input stays intact until its own final output element is written. */
    const float* residual = x_hwc;
    float* dw_out = tmp;
    float* t1 = dw_out + HW * C;
    float* t2 = t1 + HW * rank;

    /* DW Conv: output to dw_out, then use dw_out for LN+MLP (avoids memcpy!) */
    depthwise_conv_nxn_hwc_fp32(x_hwc, H, W, C, dw_w, dw_b, K, dw_out);
    /* No memcpy — use dw_out directly for subsequent ops */

    /* LayerNorm on dw_out (in-place) */
    layer_norm_fp32(dw_out, HW, C, ln_w, ln_b, 1e-6f, dw_out);

    {
        /* Single-threaded MLP operating on dw_out */
        matmul_wp(dw_out, t1, HW, C, rank, fp0);
        matmul_wp(t1, t2, HW, rank, hidden, fp1);
        /* Bias + GELU */
        for (int hw = 0; hw < HW; hw++) {
            float* row = t2 + hw * hidden;
            int h = 0;
#ifdef __AVX512F__
            for (; h + 16 <= hidden; h += 16)
                _mm512_storeu_ps(row+h, _mm512_add_ps(_mm512_loadu_ps(row+h), _mm512_loadu_ps(mlp_b1+h)));
#elif defined(__AVX2__)
            for (; h + 8 <= hidden; h += 8)
                _mm256_storeu_ps(row+h, _mm256_add_ps(_mm256_loadu_ps(row+h), _mm256_loadu_ps(mlp_b1+h)));
#endif
            for (; h < hidden; h++) row[h] += mlp_b1[h];
        }
        gelu_fp32(t2, HW * hidden);
        matmul_wp(t2, t1, HW, hidden, rank, fp2);
        matmul_wp(t1, dw_out, HW, rank, C, fp3); /* → dw_out, not x_hwc */
        /* Fused bias + gamma + residual with AVX-512 */
        for (int hw = 0; hw < HW; hw++) {
            int c = 0;
#ifdef __AVX512F__
            for (; c + 16 <= C; c += 16) {
                __m512 v = _mm512_loadu_ps(dw_out + hw*C + c);
                v = _mm512_add_ps(v, _mm512_loadu_ps(mlp_b3 + c));
                v = _mm512_fmadd_ps(v, _mm512_loadu_ps(gamma + c), _mm512_loadu_ps(residual + hw*C + c));
                _mm512_storeu_ps(x_hwc + hw*C + c, v);
            }
#endif
#ifdef __AVX2__
            for (; c + 8 <= C; c += 8) {
                __m256 v = _mm256_loadu_ps(dw_out + hw*C + c);
                v = _mm256_add_ps(v, _mm256_loadu_ps(mlp_b3 + c));
                v = _mm256_fmadd_ps(v, _mm256_loadu_ps(gamma + c), _mm256_loadu_ps(residual + hw*C + c));
                _mm256_storeu_ps(x_hwc + hw*C + c, v);
            }
#endif
            for (; c < C; c++)
                x_hwc[hw*C+c] = (dw_out[hw*C+c] + mlp_b3[c]) * gamma[c] + residual[hw*C+c];
        }
    }
}

/* ============ Forward Pass ============ */
static void edgeface_forward(const float* input_chw, /* [3, 112, 112] */
                             Weights* weights,
                             float* embedding) /* [512] */
{
    float *x = weights->workspace;
    float *work = x + 784 * 32;

    /* === STEM: Conv 3→32 4×4 s4 → output directly in HWC === */
    {
        const float* sw_rearr = W(0);
        const float* sb = W(1);

#ifdef __AVX512F__
        /* Four adjacent patches share each filter load. */
        for (int oy = 0; oy < 28; oy++) {
            for (int ox = 0; ox < 28; ox += 4) {
                __m512 lo[4], hi[4];
                for (int r = 0; r < 4; r++) {
                    lo[r] = _mm512_loadu_ps(sb);
                    hi[r] = _mm512_loadu_ps(sb + 16);
                }
                for (int k = 0; k < 48; k++) {
                    const float* src = input_chw + (k / 16) * 112 * 112 +
                                       (oy * 4 + (k / 4) % 4) * 112 + ox * 4 + k % 4;
                    __m512 w0 = _mm512_loadu_ps(sw_rearr + k * 32);
                    __m512 w1 = _mm512_loadu_ps(sw_rearr + k * 32 + 16);
                    for (int r = 0; r < 4; r++) {
                        __m512 v = _mm512_set1_ps(src[r * 4]);
                        lo[r] = _mm512_fmadd_ps(v, w0, lo[r]);
                        hi[r] = _mm512_fmadd_ps(v, w1, hi[r]);
                    }
                }
                for (int r = 0; r < 4; r++) {
                    float* dst = x + (oy * 28 + ox + r) * 32;
                    _mm512_storeu_ps(dst, lo[r]);
                    _mm512_storeu_ps(dst + 16, hi[r]);
                }
            }
        }
#else
        for (int oy = 0; oy < 28; oy++)
            for (int ox = 0; ox < 28; ox++) {
                float* o = x + (oy * 28 + ox) * 32;
                int co = 0;
#ifdef __AVX2__
                for (; co + 8 <= 32; co += 8)
                    _mm256_storeu_ps(o + co, _mm256_loadu_ps(sb + co));
#endif
                for (; co < 32; co++) o[co] = sb[co];

                for (int ci = 0; ci < 3; ci++)
                    for (int ky = 0; ky < 4; ky++)
                        for (int kx = 0; kx < 4; kx++) {
                            float iv = input_chw[(size_t)ci*112*112 + (oy*4+ky)*112 + ox*4+kx];
                            const float* wrow = sw_rearr + (ci*16 + ky*4 + kx) * 32;
                            co = 0;
#ifdef __AVX2__
                            __m256 va = _mm256_set1_ps(iv);
                            for (; co + 8 <= 32; co += 8)
                                _mm256_storeu_ps(o+co, _mm256_fmadd_ps(va, _mm256_loadu_ps(wrow+co),
                                    _mm256_loadu_ps(o+co)));
#endif
                            for (; co < 32; co++)
                                o[co] += iv * wrow[co];
                        }
            }
#endif
    }

    layer_norm_fp32(x, 784, 32, W(2), W(3), 1e-6f, x);

    /* === STAGE 0: 3 ConvNeXt blocks (C=32, K=3, rank=19, hidden=128) === */
    /* Block 0: gamma=17, dw_w=4, dw_b=5, ln_w=6, ln_b=7,
     *          mlp_w0=8[32,19], mlp_w1=9[19,128], mlp_b1=10,
     *          mlp_w2=14[128,19], mlp_w3=15[19,32], mlp_b3=16 */
    /* Test: INT8 for first block only, FP32 for rest */
    #define FP(i) (&weights->fp[i])

    /* TEST: first block INT8 to verify correctness */
    convnext_block(x, 28,28,32, W(17), W(4),W(5),3, W(6),W(7),
                   W(8),W(9),W(10), W(14),W(15),W(16), 19,128, work,
                   FP(8),FP(9),FP(14),FP(15));

    convnext_block(x, 28,28,32, W(28), W(18),W(19),3, W(20),W(21),
                   W(22),W(23),W(24), W(25),W(26),W(27), 19,128, work,
                   FP(22),FP(23),FP(25),FP(26));

    convnext_block(x, 28,28,32, W(39), W(29),W(30),3, W(31),W(32),
                   W(33),W(34),W(35), W(36),W(37),W(38), 19,128, work,
                   FP(33),FP(34),FP(36),FP(37));
    /* === DOWNSAMPLE 0→1: LN(40,41) + Conv 32→64 2×2 s2 (42,43) — all HWC === */
    layer_norm_fp32(x, 784, 32, W(40), W(41), 1e-6f, x);
    {
        float tmp_hwc[196 * 64];
        conv2d_hwc(x, 32, 28, 28, W(42), W(43), 64, 2, 2, tmp_hwc);
        memcpy(x, tmp_hwc, 196 * 64 * sizeof(float));
    }

    /* === STAGE 1: 2 ConvNeXt blocks (C=64, K=5, rank=38, hidden=256) === */
    /* x already has enough space for all stages */

    convnext_block(x, 14,14,64, W(54), W(44),W(45),5, W(46),W(47),
                   W(48),W(49),W(50), W(51),W(52),W(53), 38,256, work,
                   FP(48),FP(49),FP(51),FP(52));
    convnext_block(x, 14,14,64, W(65), W(55),W(56),5, W(57),W(58),
                   W(59),W(60),W(61), W(62),W(63),W(64), 38,256, work,
                   FP(59),FP(60),FP(62),FP(63));

    /* Stage 1 XCA attention (tensors 66-100) */
    /* DW: split [32,32], conv first 32 only. Pos: Conv1x1(const[69],W70,W71). */
    {
        int s1_dw_splits[] = {32, 32};
        const float* s1_dw_ws[] = {W(66)};
        const float* s1_dw_bs[] = {W(67)};
        xca_block(x, 14,14,64,
                  W(90)/*gamma_xca*/, W(100)/*gamma*/,
                  2, s1_dw_splits, 1, s1_dw_ws, s1_dw_bs, 3, /* DW conv */
                  W(69)/*pos_const_nchw*/, W(70), W(71), /* pos embed */
                  W(72),W(73), /* xca LN */
                  W(74),W(75),W(76), /* QKV LoRaLin + bias (192 = 3×64) */
                  W(85), 4, /* temperature, n_heads */
                  W(87),W(88),W(89), /* proj LoRaLin + bias */
                  W(92),W(93), /* post-attn LN */
                  W(94),W(95),W(96), W(97),W(98),W(99), /* MLP */
                  38, 256, work,
                  FP(74),FP(75),FP(87),FP(88),
                  FP(94),FP(95),FP(97),FP(98));
    }

    /* === DOWNSAMPLE 1→2: LN(101,102) + Conv 64→100 2×2 s2 (103,104) — HWC === */
    layer_norm_fp32(x, 196, 64, W(101), W(102), 1e-6f, x);
    {
        float tmp_hwc[49 * 100];
        conv2d_hwc(x, 64, 14, 14, W(103), W(104), 100, 2, 2, tmp_hwc);
        memcpy(x, tmp_hwc, 49 * 100 * sizeof(float));
    }

    /* === STAGE 2: 8 ConvNeXt blocks === */
    for (int b = 0; b < 8; b++) {
        int base = 105 + b * 11;
        convnext_block(x, 7,7,100, W(base+10), W(base),W(base+1),7,
                       W(base+2),W(base+3),
                       W(base+4),W(base+5),W(base+6), W(base+7),W(base+8),W(base+9),
                       60,400, work,
                       FP(base+4),FP(base+5),FP(base+7),FP(base+8));
    }

    /* Stage 2 XCA attention (tensors 193-220) */
    /* DW: split [34,34,32], conv first 2 splits. No pos embed. */
    {
        int s2_dw_splits[] = {34, 34, 32};
        const float* s2_dw_ws[] = {W(193), W(195)};
        const float* s2_dw_bs[] = {W(194), W(196)};
        xca_block(x, 7,7,100,
                  W(210), W(220),
                  3, s2_dw_splits, 2, s2_dw_ws, s2_dw_bs, 3, /* DW conv */
                  NULL, NULL, NULL, /* No pos embed */
                  W(198),W(199),
                  W(200),W(201),W(202),
                  W(205), 4,
                  W(207),W(208),W(209),
                  W(212),W(213),
                  W(214),W(215),W(216), W(217),W(218),W(219),
                  60, 400, work,
                  FP(200),FP(201),FP(207),FP(208),
                  FP(214),FP(215),FP(217),FP(218));
    }

    /* === DOWNSAMPLE 2→3: LN(221,222) + Conv 100→192 2×2 s2 (223,224) — HWC === */
    layer_norm_fp32(x, 49, 100, W(221), W(222), 1e-6f, x);
    {
        int Ho = (7-2)/2+1; /* =3 */
        float tmp_hwc[9 * 192]; /* 3×3 × 192 */
        conv2d_hwc(x, 100, 7, 7, W(223), W(224), 192, 2, 2, tmp_hwc);
        memcpy(x, tmp_hwc, (size_t)Ho * Ho * 192 * sizeof(float));
    }
    int H3 = 3, W3 = 3;

    /* === STAGE 3: 2 ConvNeXt blocks (C=192, K=9, rank=115, hidden=768) === */
    /* Block 0: tensors 225-235 */
    convnext_block(x, H3,W3,192, W(235), W(225),W(226),9, W(227),W(228),
                   W(229),W(230),W(231), W(232),W(233),W(234), 115,768, work,
                   FP(229),FP(230),FP(232),FP(233));
    convnext_block(x, H3,W3,192, W(246), W(236),W(237),9, W(238),W(239),
                   W(240),W(241),W(242), W(243),W(244),W(245), 115,768, work,
                   FP(240),FP(241),FP(243),FP(244));

    /* Stage 3 XCA attention (tensors 247-276) */
    /* DW: split [48,48,48,48], conv first 3 splits. No pos embed. */
    {
        int s3_dw_splits[] = {48, 48, 48, 48};
        const float* s3_dw_ws[] = {W(247), W(249), W(251)};
        const float* s3_dw_bs[] = {W(248), W(250), W(252)};
        xca_block(x, H3,W3,192,
                  W(266), W(276),
                  4, s3_dw_splits, 3, s3_dw_ws, s3_dw_bs, 3, /* DW conv */
                  NULL, NULL, NULL, /* No pos embed */
                  W(254),W(255),
                  W(256),W(257),W(258),
                  W(261), 4,
                  W(263),W(264),W(265),
                  W(268),W(269),
                  W(270),W(271),W(272), W(273),W(274),W(275),
                  115, 768, work,
                  FP(256),FP(257),FP(263),FP(264),
                  FP(270),FP(271),FP(273),FP(274));
    }

    /* === HEAD: ReduceMean + LN + FC(192→115) + FC(115→512) === */
    /* Global average pool: x[H3*W3, 192] → mean across positions → [192] */
    float pooled[192];
    int HW3 = H3 * W3;
    for (int c = 0; c < 192; c++) {
        float sum = 0;
        for (int hw = 0; hw < HW3; hw++) sum += x[hw * 192 + c];
        pooled[c] = sum / HW3;
    }

    /* LN(280,281) */
    layer_norm_fp32(pooled, 1, 192, W(280), W(281), 1e-6f, pooled);

    /* FC: 192→115 (W283 = [115,192] transposed → use as [192,115] directly) */
    /* W283 stored as Gemm transB: W[n,k]. We need pooled[k]*W[n,k] = pooled @ W^T.
     * But our packed matmul does A[M,K] @ B[K,N]. Here A=pooled[1,192], need B=[192,115].
     * W283 is [115,192] — this is the TRANSPOSED version. Need to transpose at load time
     * or use it as-is with a transposed dot product. Since M=1, just use vectorized dots. */
    float fc1[115];
    {
        const float* wt = W(283); /* [115, 192] = w[n, k] */
        for (int n = 0; n < 115; n++) {
            float sum = 0;
            int k = 0;
#ifdef __AVX2__
            __m256 vs = _mm256_setzero_ps();
            for (; k + 8 <= 192; k += 8)
                vs = _mm256_fmadd_ps(_mm256_loadu_ps(pooled+k), _mm256_loadu_ps(wt+n*192+k), vs);
            /* Horizontal sum */
            __m128 lo = _mm256_castps256_ps128(vs);
            __m128 hi = _mm256_extractf128_ps(vs, 1);
            lo = _mm_add_ps(lo, hi);
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
            sum = _mm_cvtss_f32(lo);
#endif
            for (; k < 192; k++) sum += pooled[k] * wt[n*192+k];
            fc1[n] = sum;
        }
    }

    /* FC: 115→512 + bias */
    {
        const float* wt = W(284); /* [512, 115] = w[n, k] */
        const float* bias = W(285);
        for (int n = 0; n < 512; n++) {
            float sum = bias[n];
            int k = 0;
#ifdef __AVX2__
            __m256 vs = _mm256_setzero_ps();
            for (; k + 8 <= 115; k += 8)
                vs = _mm256_fmadd_ps(_mm256_loadu_ps(fc1+k), _mm256_loadu_ps(wt+n*115+k), vs);
            __m128 lo = _mm256_castps256_ps128(vs);
            __m128 hi = _mm256_extractf128_ps(vs, 1);
            lo = _mm_add_ps(lo, hi);
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
            sum += _mm_cvtss_f32(lo);
#endif
            for (; k < 115; k++) sum += fc1[k] * wt[n*115+k];
            embedding[n] = sum;
        }
    }

}

/* ============ Engine Init (used by both main and library API) ============ */
static void release_weights(Weights* w) {
    for (int i = 0; w->fp && i < w->n_tensors; i++) {
        free(w->fp[i].quant.packed);
        free(w->fp[i].quant.w_scales);
        free(w->fp[i].quant.col_sums);
#ifdef _WIN32
        _aligned_free(w->fp[i].data);
#else
        free(w->fp[i].data);
#endif
    }
    free(w->scratch.input);
    free(w->scratch.output);
    free(w->workspace);
    free(w->fp);
    free(w->cached_position);
    free(w->tensors);
    free(w->raw);
    memset(w, 0, sizeof(*w));
}

/* Packed projections own their data. The remaining tensors occur in file
 * order, so moving them toward the start never overwrites an unread tensor.
 * Both plain and decrypted inputs have passed the same size checks here. */
static void compact_weights(Weights* w) {
    const size_t count = XS_COUNT;
    size_t used = 0;
    for (size_t i = 0; i < count; i++) {
        if (w->fp[i].data || w->fp[i].quant.packed) continue;
        size_t bytes = xs_floats[i] * sizeof(float);
        memmove(w->raw + used, w->tensors[i], bytes);
        used += bytes;
    }

    /* A failed shrink leaves the original allocation usable. Rebuild every
     * pointer even when the allocator returns the same address. */
    uint8_t* smaller = realloc(w->raw, used);
    if (smaller) {
        w->raw = smaller;
        w->raw_size = used;
    }
    size_t offset = 0;
    for (int i = 0; i < w->n_tensors; i++) {
        w->tensors[i] = NULL;
        if ((size_t)i >= count || w->fp[i].data || w->fp[i].quant.packed) continue;
        w->tensors[i] = (float*)(w->raw + offset);
        offset += xs_floats[i] * sizeof(float);
    }
}

static int engine_init(const char* weights_path, Weights* weights, const char* license_key) {
    memset(weights, 0, sizeof(*weights));
    if (load_weights(weights_path, weights, license_key) != 0) {
        fprintf(stderr, "Failed to load %s\n", weights_path);
        goto fail;
    }
    weights->fp = (PackedFP32*)calloc(weights->n_tensors, sizeof(PackedFP32));
    if (!weights->fp) goto fail;

    weights->workspace = malloc((size_t)784 * (32 + 32 + 19 + 128) * sizeof(float));
    if (!weights->workspace) goto fail;
    extern void pack_b_fp32(const float*, int, int, float*);
    extern int packed_b_fp32_size(int, int);
#ifndef FACEX_FP32_ONLY
    size_t input_size = 0;
#ifndef __AVX512VNNI__
    extern void pack_weights_4x8c8(const int8_t*, const float*, int, int, void*, int32_t*);
    extern int packed_weights_size_4x8c8(int, int);
    size_t output_size = 0;
#endif
#endif
    for (size_t i = 0; i < sizeof(projections)/sizeof(*projections); i++) {
        int idx = projections[i].index, K = projections[i].k, N = projections[i].n;
        PackedFP32 *fp = &weights->fp[idx];
        fp->K = K;
        fp->N = N;
#ifndef FACEX_FP32_ONLY
        if (quantized(&projections[i])) {
            float* scales = malloc(N * sizeof(float));
            fp->quant.w_scales = scales;
            if (!scales) goto fail;
            const float* tensor = weights->tensors[idx];
            int8_t* temporary = NULL;
            const int8_t* rows_data;
            if (weights->compact_file) {
                memcpy(scales, tensor, N * sizeof(float));
                for (int n = 0; n < N; n++)
                    if (!isfinite(scales[n]) || scales[n] <= 0) goto fail;
                rows_data = (const int8_t*)(tensor + N);
            } else {
                temporary = malloc((size_t)N * K);
                if (!temporary) goto fail;
                if (quantize_projection(tensor, K, N, scales, temporary) != 0) {
                    free(temporary);
                    goto fail;
                }
                rows_data = temporary;
            }

#ifdef __AVX512VNNI__
            if (pack_projection_vnni(&fp->quant, rows_data, K, N) != 0) {
                free(temporary);
                goto fail;
            }
#else
            int pw_size = packed_weights_size_4x8c8(K, N);
            void* packed = malloc(pw_size);
            int32_t* col_sums = (int32_t*)calloc(((N+7)&~7), sizeof(int32_t));
            fp->quant.packed = packed;
            fp->quant.col_sums = col_sums;
            if (!packed || !col_sums) { free(temporary); goto fail; }
            pack_weights_4x8c8(rows_data, NULL, K, N, packed, col_sums);
#endif
            free(temporary);
            fp->scratch = &weights->scratch;
            size_t rows = projections[i].rows;
            size_t a = rows * ((K + 7) & ~7);
            if (a > input_size) input_size = a;
#ifndef __AVX512VNNI__
            if (rows * N > output_size) output_size = rows * N;
#endif
            continue;
        }
#endif
        size_t bytes = (size_t)packed_b_fp32_size(K, N) * sizeof(float);
#ifdef _WIN32
        fp->data = _aligned_malloc(bytes, 64);
#else
        fp->data = aligned_alloc(64, (bytes + 63) & ~(size_t)63);
#endif
        if (!fp->data) goto fail;
        pack_b_fp32(weights->tensors[idx], K, N, fp->data);
    }
#ifndef FACEX_FP32_ONLY
    weights->scratch.input = malloc(input_size);
    if (!weights->scratch.input) goto fail;
#ifndef __AVX512VNNI__
    weights->scratch.output = malloc(output_size * sizeof(int32_t));
    if (!weights->scratch.output) goto fail;
#endif
#endif

    compact_weights(weights);

    /* DW weights are [C, K*K] stored contiguously. Transpose to [K*K, C] */
    {
        /* Stage 0: C=32, K=3, indices 4,18,29 */
        int stage0_dw[] = {4, 18, 29};
        for (int j = 0; j < 3; j++) {
            int idx = stage0_dw[j]; int C = 32, KK = 9;
            float* tmp = (float*)malloc(C * KK * sizeof(float));
            if (!tmp) goto fail;
            memcpy(tmp, weights->tensors[idx], C * KK * sizeof(float));
            for (int c = 0; c < C; c++)
                for (int ki = 0; ki < KK; ki++)
                    weights->tensors[idx][ki * C + c] = tmp[c * KK + ki];
            free(tmp);
        }
        /* Stage 1: C=64, K=5, indices 44,55 */
        int stage1_dw[] = {44, 55};
        for (int j = 0; j < 2; j++) {
            int idx = stage1_dw[j]; int C = 64, KK = 25;
            float* tmp = (float*)malloc(C * KK * sizeof(float));
            if (!tmp) goto fail;
            memcpy(tmp, weights->tensors[idx], C * KK * sizeof(float));
            for (int c = 0; c < C; c++)
                for (int ki = 0; ki < KK; ki++)
                    weights->tensors[idx][ki * C + c] = tmp[c * KK + ki];
            free(tmp);
        }
        /* Stage 2: C=100, K=7, indices 105..182 (every 11) */
        for (int b = 0; b < 8; b++) {
            int idx = 105 + b * 11; int C = 100, KK = 49;
            float* tmp = (float*)malloc(C * KK * sizeof(float));
            if (!tmp) goto fail;
            memcpy(tmp, weights->tensors[idx], C * KK * sizeof(float));
            for (int c = 0; c < C; c++)
                for (int ki = 0; ki < KK; ki++)
                    weights->tensors[idx][ki * C + c] = tmp[c * KK + ki];
            free(tmp);
        }
        /* Stage 3: C=192, K=9, indices 225, 236 */
        int stage3_dw[] = {225, 236};
        for (int j = 0; j < 2; j++) {
            int idx = stage3_dw[j]; int C = 192, KK = 81;
            float* tmp = (float*)malloc(C * KK * sizeof(float));
            if (!tmp) goto fail;
            memcpy(tmp, weights->tensors[idx], C * KK * sizeof(float));
            for (int c = 0; c < C; c++)
                for (int ki = 0; ki < KK; ki++)
                    weights->tensors[idx][ki * C + c] = tmp[c * KK + ki];
            free(tmp);
        }
    }

    /* Reorder downsample conv weights: OIHW [Cout,Cin,K,K] → [Cin*KK, Cout] for AVX2 */
    if (reorder_conv_weights(weights->tensors[0], 32, 3, 16) ||
        reorder_conv_weights(weights->tensors[42], 64, 32, 4) ||
        reorder_conv_weights(weights->tensors[103], 100, 64, 4) ||
        reorder_conv_weights(weights->tensors[223], 192, 100, 4)) goto fail;

    /* Register JIT kernels for small-K matmuls (optional — link jit_gemm.c) */
#ifdef USE_JIT
    {
        extern void jit_register(int, int);
        int jit_sizes[][2] = {
            {32,19},{19,128},{128,19},{19,32},
            {64,38},{38,256},{256,38},{38,64},
            {38,192},{60,400},{60,100},{60,300},
            {-1,-1}
        };
        for (int i = 0; jit_sizes[i][0] > 0; i++)
            jit_register(jit_sizes[i][0], jit_sizes[i][1]);
    }
#endif

    /* Pre-compute stage 1 position embedding: Conv1x1(const[69], W70, W71) → [196, 64] HWC */
    /* This is constant — same result every forward pass. Cache it in tensor 69's slot. */
    {
        int HW = 196, C = 64;
        float* pos_cached = (float*)malloc((size_t)HW * C * sizeof(float));
        if (!pos_cached) goto fail;
        weights->cached_position = pos_cached;
        const float* pos_const = weights->tensors[69]; /* [1, 64, 14, 14] NCHW */
        const float* pos_w = weights->tensors[70];      /* [64, 64, 1, 1] = [Cout, Cin] */
        const float* pos_b = weights->tensors[71];      /* [64] */
        for (int hw = 0; hw < HW; hw++)
            for (int co = 0; co < C; co++) {
                float sum = pos_b[co];
                for (int ci = 0; ci < C; ci++)
                    sum += pos_const[ci * HW + hw] * pos_w[co * C + ci];
                pos_cached[hw * C + co] = sum;
            }
        weights->tensors[69] = pos_cached; /* Replace with pre-computed HWC result */
    }

    return 0;
fail:
    release_weights(weights);
    return -1;
}

/* ============ Main ============ */
#if !defined(FACEX_LIB) || defined(FACEX_BUILD_CLI)
#ifndef FACEX_FP32_ONLY
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

static FILE* create_compact_file(const char* path) {
#ifdef _WIN32
    return fopen(path, "wbx");
#else
    /* Enforce exclusive creation even on systems that ignore extra fopen flags. */
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0666);
    if (fd < 0) return NULL;
    FILE* f = fdopen(fd, "wb");
    if (!f) {
        close(fd);
        remove(path);
    }
    return f;
#endif
}

static int export_compact(const char* input, const char* output) {
    Weights w = {0};
    uint8_t* file = NULL;
    int ok = 0;
    /* Only convert plain XS files. Never remove an encrypted container. */
    if (load_weights(input, &w, NULL) != 0 || w.compact_file) goto done;
    size_t size = 12;
    for (size_t i = 0; i < XS_COUNT; i++) size += 4 + compact_bytes(i);
    file = malloc(size);
    if (!file) goto done;
    memcpy(file, "EFQ1", 4);
    uint32_t count = XS_COUNT;
    memcpy(file + 4, &count, 4);
    size_t offset = 8;
    for (size_t i = 0; i < XS_COUNT; i++) {
        const Projection* p = compact_projection(i);
        uint32_t bytes = (uint32_t)compact_bytes(i);
        memcpy(file + offset, &bytes, 4);
        offset += 4;
        if (p) {
            float* scales = (float*)(file + offset);
            int8_t* rows = (int8_t*)(scales + p->n);
            if (quantize_projection(w.tensors[i], p->k, p->n, scales, rows) != 0) goto done;
        } else {
            memcpy(file + offset, w.tensors[i], bytes);
        }
        offset += bytes;
    }
    uint32_t crc = xs_crc32(file, offset);
    memcpy(file + offset, &crc, 4);
    FILE* f = create_compact_file(output);
    if (!f) {
        perror(output);
        goto done;
    }
    ok = fwrite(file, 1, size, f) == size;
    if (fclose(f) != 0) ok = 0;
    if (!ok) remove(output);
done:
    free(file);
    release_weights(&w);
    if (!ok) fprintf(stderr, "Could not export compact XS weights\n");
    return ok ? 0 : 1;
}
#endif

int main(int argc, char** argv) {
#ifdef FACEX_BUILD_CLI
    extern int facex_cli_detect(int, char **);
    if (argc > 1 && !strcmp(argv[1], "--detect")) return facex_cli_detect(argc, argv);
#endif
    const char* license_key = NULL;
    const char* weights_path = "data/edgeface_xs_fp32.bin";
    if (argc > 1) weights_path = argv[1];

    if (argc > 2 && strcmp(argv[2], "--export-compact") == 0) {
#ifndef FACEX_FP32_ONLY
        if (argc == 4) return export_compact(weights_path, argv[3]);
#endif
        fprintf(stderr, "Use facex-cli INPUT --export-compact NEW_FILE with the default build\n");
        return 1;
    }

    /* Parse --license KEY from args or LICENSE_KEY env */
    for (int i = 1; i < argc - 1; i++) {
        if (strcmp(argv[i], "--license") == 0) {
            license_key = argv[i + 1];
            break;
        }
    }
    if (!license_key) license_key = getenv("LICENSE_KEY");

    Weights weights;
    if (engine_init(weights_path, &weights, license_key) != 0) {
        fprintf(stderr, "Failed to load %s\n", weights_path);
        return 1;
    }

    /* Load input: if --stdin, read 112*112*3 floats (CHW, [-1,1] normalized) */
    float input[3 * 112 * 112];
    if (argc > 2 && strcmp(argv[2], "--stdin") == 0) {
        #ifdef _WIN32
        _setmode(_fileno(stdin), 0x8000); /* _O_BINARY */
        #endif
        size_t rd = fread(input, sizeof(float), 3*112*112, stdin);
        if (rd != 3*112*112) {
            fprintf(stderr, "Expected %d floats, got %zu\n", 3*112*112, rd);
            release_weights(&weights);
            return 1;
        }
    } else {
        for (int i = 0; i < 3*112*112; i++)
            input[i] = (float)(i % 256) / 128.0f - 1.0f;
    }

    float embedding[512];

    /* Mode selection */
    const char* mode = (argc > 2) ? argv[2] : "";
    int is_server = (strcmp(mode, "--server") == 0);
    int is_batch = (strcmp(mode, "--batch") == 0);

    if (is_server || is_batch) {
        #ifdef _WIN32
        _setmode(_fileno(stdin), 0x8000);
        _setmode(_fileno(stdout), 0x8000);
        #endif
        float hwc_buf[3 * 112 * 112];
        /* --server: reads HWC float32, converts to CHW (Go server protocol)
         * --batch:  reads CHW float32 directly (Python test protocol) */
        while (1) {
            float* read_buf = is_server ? hwc_buf : input;
            size_t bytes = fread(read_buf, 1, sizeof(input), stdin);
            if (bytes == 0 && feof(stdin)) break;
            if (bytes != sizeof(input)) {
                fputs("Incomplete embedding request\n", stderr);
                release_weights(&weights);
                return 1;
            }
            if (is_server) {
                /* HWC → CHW conversion */
                for (int h = 0; h < 112; h++)
                    for (int w = 0; w < 112; w++)
                        for (int c = 0; c < 3; c++)
                            input[c * 112 * 112 + h * 112 + w] = hwc_buf[(h * 112 + w) * 3 + c];
            }
            edgeface_forward(input, &weights, embedding);
            if (fwrite(embedding, sizeof(float), 512, stdout) != 512 || fflush(stdout) != 0) {
                release_weights(&weights);
                return 1;
            }
        }
    } else {
        /* Single image: warmup + benchmark */
        edgeface_forward(input, &weights, embedding);

        struct timespec t0, t1;
        int ITERS = 200;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < ITERS; i++)
            edgeface_forward(input, &weights, embedding);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = ((t1.tv_sec-t0.tv_sec)*1e3 + (t1.tv_nsec-t0.tv_nsec)/1e6) / ITERS;

        fprintf(stderr, "EdgeFace-XS forward: %.2f ms\n", ms);
        fprintf(stderr, "Embedding[0..4]: %.4f %.4f %.4f %.4f %.4f\n",
                embedding[0], embedding[1], embedding[2], embedding[3], embedding[4]);
        #ifdef _WIN32
        _setmode(_fileno(stdout), 0x8000);
        #endif
        fwrite(embedding, sizeof(float), 512, stdout);
        fflush(stdout);
    }

    release_weights(&weights);
    return 0;
}
#endif /* FACEX_LIB */
