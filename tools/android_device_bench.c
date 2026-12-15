#include "facex.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

enum { side = 160, capacity = 8, warmups = 5, max_samples = 1000 };
static uint8_t tile[side * side * 3], canvas[640 * 480 * 3];

static double milliseconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
        perror("clock_gettime");
        exit(1);
    }
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static int compare_samples(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int check_face(const FaceXResult *face) {
    if (!isfinite(face->x1) || !isfinite(face->y1) || !isfinite(face->x2) ||
        !isfinite(face->y2) || face->x2 <= face->x1 || face->y2 <= face->y1 ||
        !isfinite(face->score) || face->score < 0 || face->score > 1) return 0;
    for (int i = 0; i < 10; i++) if (!isfinite(face->kps[i])) return 0;
    double norm = 0;
    for (int i = 0; i < 512; i++) {
        double x = face->embedding[i];
        norm += x * x;
    }
    return isfinite(norm) && norm > 0;
}

static int run_scene(FaceX *engine, int faces, int samples, FILE *verification) {
    static const int positions[5][2] = {{40,50}, {245,50}, {455,50}, {120,270}, {380,270}};
    const uint8_t *rgb = faces == 1 ? tile : canvas;
    int width = faces == 1 ? side : 640, height = faces == 1 ? side : 480;
    if (faces == 5) {
        for (int i = 0; i < faces; i++)
            for (int y = 0; y < side; y++)
                memcpy(canvas + ((positions[i][1] + y) * width + positions[i][0]) * 3,
                       tile + y * side * 3, side * 3);
    }
    FaceXResult first[capacity] = {0}, results[capacity] = {0};
    double durations[max_samples];
    int runs = verification ? 2 : warmups + samples;
    for (int i = 0; i < runs; i++) {
        double start = milliseconds();
        int found = facex_detect(engine, rgb, width, height, results, capacity);
        double elapsed = milliseconds() - start;
        if (found != faces) {
            fprintf(stderr, "Expected %d faces on %dx%d but found %d\n", faces, width, height, found);
            return 1;
        }
        if (i == 0) {
            for (int j = 0; j < found; j++) if (!check_face(results + j)) {
                fputs("Invalid face output\n", stderr); return 1;
            }
            memcpy(first, results, faces * sizeof(*results));
        } else if (memcmp(first, results, faces * sizeof(*results))) {
            fputs("Repeated input produced different face records\n", stderr); return 1;
        }
        if (i >= warmups) durations[i - warmups] = elapsed;
    }
    if (verification) return fwrite(first, sizeof(*first), faces, verification) != (size_t)faces;
    qsort(durations, samples, sizeof(*durations), compare_samples);
    double median = (durations[(samples - 1) / 2] + durations[samples / 2]) * .5;
    printf("frame=%dx%d faces=%d warmup=%d samples=%d median_ms=%.3f p95_ms=%.3f\n",
           width, height, faces, warmups, samples, median, durations[(95 * samples + 99) / 100 - 1]);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 6 || (argc == 6 && strcmp(argv[4], "--verify"))) {
        fputs("Usage: facex-device-bench XS.bin YuNet.bin test_face_160.raw [samples | --verify records.bin]\n", stderr);
        return 2;
    }
    int samples = 48;
    if (argc == 5) {
        char *end;
        long n = strtol(argv[4], &end, 10);
        if (*end || n < 1 || n > max_samples) return 2;
        samples = (int)n;
    }
    FILE *file = fopen(argv[3], "rb");
    if (!file) { perror(argv[3]); return 1; }
    int valid_tile = fread(tile, 1, sizeof(tile), file) == sizeof(tile) &&
                     getc(file) == EOF && !ferror(file);
    fclose(file);
    if (!valid_tile) { fputs("Expected exactly 160 by 160 RGB pixels\n", stderr); return 1; }
    FaceX *engine = facex_init(argv[1], argv[2], NULL);
    if (!engine) { fputs("Failed to load the supplied model files\n", stderr); return 1; }
    FILE *verification = NULL;
    if (argc == 6 && !(verification = fopen(argv[5], "wb"))) {
        perror(argv[5]); facex_free(engine); return 1;
    }
#ifdef __ANDROID__
    if (!verification) {
        const char *keys[] = {"ro.product.model", "ro.soc.model", "ro.board.platform", "ro.build.version.sdk"};
        for (size_t i = 0; i < sizeof(keys) / sizeof(*keys); i++) {
            char value[PROP_VALUE_MAX] = {0};
            __system_property_get(keys[i], value);
            printf("%s=%s\n", keys[i], value[0] ? value : "unknown");
        }
    }
#endif
    int rc = run_scene(engine, 1, samples, verification) || run_scene(engine, 5, samples, verification);
    if (!verification && !rc) {
        struct rusage usage;
        if (getrusage(RUSAGE_SELF, &usage)) { perror("getrusage"); rc = 1; }
        else printf("process_peak_rss_kib=%ld\n", usage.ru_maxrss);
    }
    if (verification && fclose(verification)) rc = 1;
    facex_free(engine);
    return rc;
}
