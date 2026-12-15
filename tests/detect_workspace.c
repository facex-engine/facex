#define _POSIX_C_SOURCE 200809L
#include "detect.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

Detect *reference_detect_init(const char *);
int reference_detect_run_threshold(Detect *, const uint8_t *, int, int, DetectFace *, int, float);
void reference_detect_free(Detect *);

void *__real_malloc(size_t);
void *__real_calloc(size_t, size_t);
void *__real_realloc(void *, size_t);

static int tracking, allocations;
static size_t requested;

void *__wrap_malloc(size_t bytes) {
    if (tracking) { allocations++; requested += bytes; }
    return __real_malloc(bytes);
}
void *__wrap_calloc(size_t count, size_t size) {
    if (tracking) { allocations++; requested += count * size; }
    return __real_calloc(count, size);
}
void *__wrap_realloc(void *ptr, size_t bytes) {
    if (tracking) { allocations++; requested += bytes; }
    return __real_realloc(ptr, bytes);
}

static double monotonic_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

static int compare_time(const void *left, const void *right) {
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static int compare_warm_frames(Detect *reference, Detect *candidate, const unsigned char *rgb, int w, int h) {
    enum { samples = 40 };
    double times[2][samples];
    DetectFace faces[2][32];
    int counts[2];
    for (int i = -4; i < samples; i++) {
        for (int pass = 0; pass < 2; pass++) {
            int which = ((i + 4) % 2) ^ pass;
            double start = monotonic_ms();
            counts[which] = which ? detect_run_threshold(candidate, rgb, w, h, faces[1], 32, 0.5f)
                                  : reference_detect_run_threshold(reference, rgb, w, h, faces[0], 32, 0.5f);
            double elapsed = monotonic_ms() - start;
            if (i >= 0) times[which][i] = elapsed;
        }
        if (counts[0] < 0 || counts[0] != counts[1] ||
            memcmp(faces[0], faces[1], (size_t)counts[0] * sizeof(DetectFace))) return 1;
    }
    for (int k = 0; k < 2; k++) qsort(times[k], samples, sizeof(double), compare_time);
    printf("%dx%d warm detector ms over %d paired repeats: reference median %.3f p95 %.3f, candidate median %.3f p95 %.3f\n",
           w, h, samples, (times[0][19] + times[0][20]) / 2, times[0][37],
           (times[1][19] + times[1][20]) / 2, times[1][37]);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    unsigned char tile[160 * 160 * 3];
    FILE *file = fopen(argv[2], "rb");
    if (!file || fread(tile, 1, sizeof(tile), file) != sizeof(tile)) return 1;
    fclose(file);
    Detect *handle = detect_init(argv[1]);
    if (!handle) return 1;
    const int sizes[][2] = {{1, 1}, {160, 160}, {161, 159}, {320, 240}, {95, 127},
                            {640, 480}, {37, 311}, {480, 640}, {160, 160}};
    size_t peak = 0;
    int compared = 0;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); i++) {
        int w = sizes[i][0], h = sizes[i][1];
        unsigned char *rgb = malloc((size_t)w * h * 3);
        Detect *fresh = reference_detect_init(argv[1]);
        if (!rgb || !fresh) return 1;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                memcpy(rgb + ((size_t)y * w + x) * 3, tile + ((y % 160) * 160 + x % 160) * 3, 3);
            }
        }
        int padded_w = (w + 31) / 32 * 32, padded_h = (h + 31) / 32 * 32;
        size_t bytes = (size_t)8 * padded_w * padded_h * sizeof(float);
        const float thresholds[] = {0.0f, 0.5f, 1.0f};
        for (size_t t = 0; t < sizeof(thresholds) / sizeof(*thresholds); t++) {
            DetectFace expected[32], actual[32];
            allocations = 0;
            requested = 0;
            tracking = 1;
            int n = reference_detect_run_threshold(fresh, rgb, w, h, expected, 32, thresholds[t]);
            tracking = 0;
            size_t reference_bytes = requested;
            int reference_calls = allocations;
            allocations = 0;
            requested = 0;
            tracking = 1;
            int count = detect_run_threshold(handle, rgb, w, h, actual, 32, thresholds[t]);
            tracking = 0;
            if (allocations != (bytes > peak) || requested != (bytes > peak ? bytes : 0)) {
                fprintf(stderr, "%dx%d allocations %d bytes %zu previous peak %zu\n", w,h,allocations,requested,peak);
                return 1;
            }
            if (w == 640 && h == 480 && t < 2) {
                printf("%dx%d %s reference %zu bytes in %d calls, candidate %zu bytes in %d calls\n",
                       w, h, t == 0 ? "growth" : "warm", reference_bytes, reference_calls, requested, allocations);
            }
            if (bytes > peak) peak = bytes;
            if (n < 0 || n != count || memcmp(actual, expected, (size_t)n * sizeof(*expected))) {
                fprintf(stderr, "%dx%d threshold %g expected %d faces, received %d\n", w, h, thresholds[t], n, count);
                return 1;
            }
            if (w == 160 && h == 160 && t == 1 && count < 1) return 1;
            compared += count;
        }
        if ((i == 1 || w == 320 || (w == 640 && h == 480)) && compare_warm_frames(fresh, handle, rgb, w, h)) return 1;
        reference_detect_free(fresh);
        free(rgb);
    }
    detect_free(handle);
    printf("Verified 27 frame and threshold pairs, peak workspace %zu bytes, %d face records compared\n", peak, compared);
    return 0;
}
