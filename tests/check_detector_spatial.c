/* Exercise the detector's internal spatial kernels without a model file. */
#include "../src/detect.c"

enum { CHANNELS = 3, FILTERS = 2, MAX_H = 9, MAX_W = 35 };

/* Products are exact in float, but the wide exponent range makes addition
 * order observable under both fused and separately rounded multiply-add. */
static float sample(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    int mantissa = (int)(*state >> 24) - 128;
    int exponent = (int)((*state >> 16) & 15u) - 10;
    return ldexpf((float)mantissa, exponent);
}

/* Visit only the input coordinates inside the receptive field. */
static float reference(const float *in, const float *weights, float sum,
                       int channels, int h, int w, int cy, int cx) {
    for (int c = 0; c < channels; ++c)
        for (int y = cy > 0 ? cy - 1 : 0; y <= cy + 1 && y < h; ++y)
            for (int x = cx > 0 ? cx - 1 : 0; x <= cx + 1 && x < w; ++x) {
                int tap = (y - cy + 1) * 3 + (x - cx + 1);
                sum += in[(c*h + y)*w + x] * weights[c*9 + tap];
            }
    return sum;
}

static int check(const char *kernel, int h, int w, int c, int y, int x,
                 float actual, float expected) {
    if (memcmp(&actual, &expected, sizeof(float)) == 0) return 1;
    fprintf(stderr, "%s %dx%d [%d,%d,%d]: got %a, expected %a\n",
            kernel, h, w, c, y, x, (double)actual, (double)expected);
    return 0;
}

static int check_shape(int h, int w, int use_bias) {
    float input[CHANNELS*MAX_H*MAX_W], weights[FILTERS*CHANNELS*9];
    float bias[FILTERS] = {0.3f, -0.7f};
    uint32_t state = 73u;
    for (int i = 0; i < CHANNELS*h*w; ++i) input[i] = sample(&state);
    for (int i = 0; i < FILTERS*CHANNELS*9; ++i) weights[i] = sample(&state);

    const float guard = 12345.5f;
    int oh = (h+1)/2, ow = (w+1)/2, count = FILTERS*oh*ow;
    float out[2 + FILTERS*((MAX_H+1)/2)*((MAX_W+1)/2)];
    for (int i = 1; i <= count; ++i) out[i] = NAN;
    out[0] = out[count+1] = guard;
    conv2d(input, CHANNELS, h, w, weights, use_bias ? bias : NULL,
           FILTERS, 3, 2, 1, out+1);
    if (!check("conv2d guard", h, w, 0, 0, -1, out[0], guard) ||
        !check("conv2d guard", h, w, FILTERS, 0, 0, out[count+1], guard)) return 0;
    for (int c = 0; c < FILTERS; ++c)
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x) {
                float expected = reference(input, weights + c*CHANNELS*9,
                        use_bias ? bias[c] : 0, CHANNELS, h, w, 2*y, 2*x);
                if (!check("conv2d", h, w, c, y, x,
                           out[1 + (c*oh + y)*ow + x], expected)) return 0;
            }

    for (int y = 0; y < h; ++y) {
        float row[MAX_W+2], b = use_bias ? bias[0] : 0;
        for (int i = 1; i <= w; ++i) row[i] = NAN;
        row[0] = row[w+1] = guard;
        dw_row(input, h, w, weights, b, y, row+1);
        if (!check("dw_row guard", h, w, 0, y, -1, row[0], guard) ||
            !check("dw_row guard", h, w, 0, y, w, row[w+1], guard)) return 0;
        for (int x = 0; x < w; ++x) {
            float expected = reference(input, weights, b, 1, h, w, y, x);
            if (!check("dw_row", h, w, 0, y, x, row[x+1], expected)) return 0;
        }
    }
    return 1;
}

int main(void) {
    const int widths[] = {1, 2, 3, 4, 7, 8, 9, 10, 15, 16, 17, 18, 19,
                          31, 32, 33, 34, MAX_W};
    for (int h = 1; h <= MAX_H; ++h)
        for (size_t i = 0; i < sizeof(widths)/sizeof(widths[0]); ++i)
            for (int b = 0; b <= 1; ++b)
                if (!check_shape(h, widths[i], b)) return 1;
    puts("detector spatial kernels passed");
    return 0;
}
