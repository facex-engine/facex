#include <stdint.h>
#include <stdio.h>
#include "facex.h"

/* Write eight raw embeddings for comparison across the two FP32 builds. */
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    FaceX *engine = facex_init(argv[1], NULL, NULL);
    if (!engine) return 1;
    uint32_t state = 241;
    static float crop[112 * 112 * 3];
    float embedding[512];
    for (int trial = 0; trial < 8; ++trial) {
        for (size_t i = 0; i < sizeof(crop) / sizeof(crop[0]); ++i) {
            state = 1664525u * state + 1013904223u;
            crop[i] = (float)(state >> 24) / 128.0f - 1.0f;
        }
        if (facex_embed(engine, crop, embedding) ||
            fwrite(embedding, sizeof(float), 512, stdout) != 512) {
            facex_free(engine);
            return 1;
        }
    }
    facex_free(engine);
    return fflush(stdout) != 0;
}
