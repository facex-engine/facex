/* Check the public packer and its consumers against direct products.
 * Non-multiple panel widths and short row tiles exercise both tails. */
#include "../src/edgeface_packed.h"
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void pack_b_fp32(const float*, int, int, float*);
int packed_b_fp32_size(int, int);
void matmul_fp32_packed(const float*, const float*, float*, int, int, int);
void matmul_fp32_packed_bias(const float*, const float*, const float*, float*, int, int, int);
void matmul_bias_gelu_packed(const float*, const float*, const float*, float*, int, int, int);

void pack_weights_4x8c8(const int8_t*, const float*, int, int, void*, int32_t*);
int packed_weights_size_4x8c8(int, int);
void int8_gemm_4x8c8(const int8_t*, int, int, int, const void*, int32_t*, const int32_t*);

/* Cover direct full panels and the temporary tail, including unaligned rows.
 * Use the entire signed range so saturation cannot hide behind small inputs. */
static int check_int8(void) {
    enum { K = 24, M = 9, N = 25 };
    int8_t a[M*K], w[N*K];
    int32_t sums[32], storage[M*N+2];
    for (int i = 0; i < M*K; i++) a[i] = (int8_t)((i*37 % 256) - 128);
    for (int i = 0; i < N*K; i++) w[i] = (int8_t)((i*79 % 256) - 128);
    void* packed = malloc(packed_weights_size_4x8c8(K, N));
    if (!packed) return 1;
    for (int n = 1; n <= N; n++) {
        pack_weights_4x8c8(w, NULL, K, n, packed, sums);
        for (int m = 1; m <= M; m++) {
            for (int i = 0; i < M*N+2; i++) storage[i] = INT32_MIN;
            int8_gemm_4x8c8(a, m, K, n, packed, storage + 1, sums);
            if (storage[0] != INT32_MIN || storage[1+m*n] != INT32_MIN) {
                fprintf(stderr, "INT8 output boundary changed for %d by %d\n", m, n);
                free(packed);
                return 1;
            }
            for (int r = 0; r < m; r++) {
                for (int c = 0; c < n; c++) {
                    int32_t expected = 0;
                    for (int k = 0; k < K; k++) expected += a[r*K+k] * w[c*K+k];
                    if (storage[1+r*n+c] != expected) {
                        fprintf(stderr, "INT8 mismatch at %d,%d for %d by %d\n", r, c, m, n);
                        free(packed);
                        return 1;
                    }
                }
            }
        }
    }
    free(packed);
    return 0;
}

void depthwise_conv_nxn_hwc_fp32(const float*, int, int, int, const float*,
                                 const float*, int, float*);

static int check_depthwise(int channels, int kernel, int with_bias) {
    enum { H = 3, W = 5 };
    float input[H*W*192], weights[9*9*192], bias[192], out[H*W*192+1];
    for (int i = 0; i < H*W*channels; i++) input[i] = (i%17 - 8) * 0.125f;
    for (int i = 0; i < kernel*kernel*channels; i++) weights[i] = (i%13 - 6) * 0.25f;
    for (int i = 0; i < channels; i++) bias[i] = (i%5 - 2) * 0.5f;
    out[H*W*channels] = 12345.0f;
    depthwise_conv_nxn_hwc_fp32(input, H, W, channels, weights,
                               with_bias ? bias : NULL, kernel, out);
    if (out[H*W*channels] != 12345.0f) return 1;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            for (int c = 0; c < channels; c++) {
                float ref = with_bias ? bias[c] : 0;
                for (int t = 0; t < kernel*kernel; t++) {
                    int iy = y + t/kernel - kernel/2, ix = x + t%kernel - kernel/2;
                    if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                        ref += input[(iy*W+ix)*channels+c] * weights[t*channels+c];
                }
                if (out[(y*W+x)*channels+c] != ref) {
                    fprintf(stderr, "Depthwise mismatch for C=%d K=%d at %d,%d,%d\n",
                            channels, kernel, y, x, c);
                    return 1;
                }
            }
        }
    }
    return 0;
}

#ifdef __AVX512VNNI__
/* Compare the fused dot product to the original two step implementation.
 * Odd inner dimensions exercise padding and short final output panels. */
static int check_projection(void) {
    enum { M = 17, K = 23, N = 65, stride = 24 };
    float input[M*K], scales[N], expected[M*N], actual[M*N+1];
    int8_t rows[N*K], bytes[M*stride];
    int32_t sums[72], accum[M*N];
    QuantScratch scratch = {bytes, accum};
    for (int i = 0; i < M*K; i++) input[i] = (i*17 % 127 - 63) / 13.0f;
    for (int i = 0; i < N*K; i++) rows[i] = (int8_t)(i*79 % 256 - 128);
    for (int i = 0; i < N; i++) scales[i] = (i + 1) / 157.0f;
    for (int n = 1; n <= N; n++) {
        PackedMM q = {.w_scales = scales};
        void* packed = malloc(packed_weights_size_4x8c8(K, n));
        if (!packed || pack_projection_vnni(&q, rows, K, n)) return 1;
        pack_weights_4x8c8(rows, NULL, K, n, packed, sums);
        for (int m = 1; m <= M; m++) {
            actual[m*n] = 12345.0f;
            matmul_dynamic_int8(input, m, K, n, packed, sums, scales, expected, &scratch);
            matmul_projection_vnni(input, actual, m, K, n, &q, &scratch);
            if (actual[m*n] != 12345.0f || memcmp(expected, actual, m*n*sizeof(float))) {
                fprintf(stderr, "Projection mismatch for %d by %d\n", m, n);
                return 1;
            }
        }
        free(packed);
        free(q.packed);
        free(q.col_sums);
    }
    return 0;
}
#endif

int main(void) {
#ifdef __AVX512VNNI__
    if (check_projection()) return 1;
#endif
    if (check_int8()) return 1;
    for (int bias = 0; bias <= 1; bias++) {
        if (check_depthwise(32, 3, bias) || check_depthwise(64, 5, bias) ||
            check_depthwise(100, 7, bias) || check_depthwise(192, 9, bias) ||
            check_depthwise(37, 3, bias)) return 1;
    }
    const int widths[] = {1, 5, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 60, 64, 65};
    const int inner[] = {1, 3, 8, 19};
    unsigned checked = 0, failed = 0;
    for (size_t i = 0; i < sizeof(widths)/sizeof(widths[0]); i++)
        for (size_t j = 0; j < sizeof(inner)/sizeof(inner[0]); j++)
            for (int m = 1; m <= 17; m++) {
                int k = inner[j], n = widths[i];
                float a[17*19], b[19*65], bias[65], c[17*65+1];
                size_t bytes = (size_t)packed_b_fp32_size(k,n) * sizeof(float);
                void* storage = malloc(bytes + 63);
                if (!storage) return 2;
                float* p = (float*)(((uintptr_t)storage + 63) & ~(uintptr_t)63);
                for (int t=0; t<m*k; t++) a[t]=(t%11-5)*0.125f;
                for (int t=0; t<k*n; t++) b[t]=(t%13-6)*0.25f;
                for (int t=0; t<n; t++) bias[t]=(t%5-2)*0.25f;
                pack_b_fp32(b,k,n,p);
                for (int op=0; op<3; op++) {
                    c[m*n] = 12345.0f;
                    if (op==0) matmul_fp32_packed(a,p,c,m,k,n);
                    if (op==1) matmul_fp32_packed_bias(a,p,bias,c,m,k,n);
                    if (op==2) matmul_bias_gelu_packed(a,p,bias,c,m,k,n);
                    if (c[m*n] != 12345.0f) failed++;
                    for (int r=0; r<m; r++) for (int col=0; col<n; col++) {
                        float ref=op ? bias[col] : 0;
                        for (int h=0; h<k; h++) ref+=a[r*k+h]*b[h*n+col];
                        if (op==2) ref*=0.5f*(1.0f+erff(ref*0.70710678118f));
                        float tol=op==2 ? 0.001f : 0.00001f;
                        if (!(fabsf(c[r*n+col]-ref)<=tol)) {
                            if (failed++==0) fprintf(stderr,"M=%d K=%d N=%d op=%d got=%g expected=%g\n",m,k,n,op,c[r*n+col],ref);
                        }
                        checked++;
                    }
                }
                free(storage);
            }
    printf("%u packed outputs, %u mismatches\n",checked,failed);
    return failed != 0;
}
