#include <stddef.h>

/* Compile with -O3 -fno-fast-math -ffp-contract=off. A WebAssembly build also
   needs -msimd128. This source describes the candidate at the algorithm level. */
typedef float Float4 __attribute__((vector_size(16)));

static inline Float4 load4(const float *src) {
    Float4 value;
    __builtin_memcpy(&value, src, sizeof(value));
    return value;
}

static inline __attribute__((always_inline)) void
project_shape(const float *a, const float *packed, float *out, int rows, int inner, int cols) {
    /* EdgeFace packs eight adjacent output columns together for each source
       value. Four rows share the same two weight vectors without splitting
       the accumulation over the inner dimension. */
    for (int first = 0; first < rows; first += 4) {
        if (first + 4 > rows) {
            /* Overlap the last full tile so the inner loop has one shape.
               Repeated stores recompute the same rows from immutable inputs. */
            first = rows - 4;
        }
        for (int col = 0; col < cols; col += 8) {
            int remaining = cols - col;
            const float *panel = packed + (size_t)col * inner;
            Float4 lo[4] = {0}, hi[4] = {0};
            for (int k = 0; k < inner; k++) {
                Float4 left = load4(panel + k * 8);
                Float4 right = {0};
                if (remaining > 4) right = load4(panel + k * 8 + 4);
                for (int row = 0; row < 4; row++) {
                    float x = a[(first + row) * inner + k];
                    Float4 scale = {x, x, x, x};
                    lo[row] += scale * left;
                    if (remaining > 4) hi[row] += scale * right;
                }
            }
            for (int row = 0; row < 4; row++) {
                float *dst = out + (first + row) * cols + col;
                size_t left_count = remaining < 4 ? remaining : 4;
                __builtin_memcpy(dst, &lo[row], left_count * sizeof(float));
                if (remaining > 4) {
                    size_t right_count = remaining < 8 ? remaining - 4 : 4;
                    __builtin_memcpy(dst + 4, &hi[row], right_count * sizeof(float));
                }
            }
        }
    }
}

/* Each case passes constant strides to the compiler. The caller keeps its
   ordinary packed projection for any shape absent from this model profile. */
int facex_try_projection(const float *a, const float *packed, float *out,
                         int rows, int inner, int cols) {
#define SHAPE(m, k, n)                              \
    if (rows == (m) && inner == (k) && cols == (n)) { \
        project_shape(a, packed, out, m, k, n);      \
        return 1;                                    \
    }
    SHAPE(784, 32, 19)
    SHAPE(784, 19, 128)
    SHAPE(784, 128, 19)
    SHAPE(784, 19, 32)
    SHAPE(196, 64, 38)
    SHAPE(196, 38, 256)
    SHAPE(196, 256, 38)
    SHAPE(196, 38, 64)
    SHAPE(196, 38, 192)
    SHAPE(49, 100, 60)
    SHAPE(49, 60, 400)
    SHAPE(49, 400, 60)
    SHAPE(49, 60, 100)
    SHAPE(49, 60, 300)
    SHAPE(9, 192, 115)
    SHAPE(9, 115, 768)
    SHAPE(9, 768, 115)
    SHAPE(9, 115, 192)
    SHAPE(9, 115, 576)
#undef SHAPE
    return 0;
}
