#include "facex.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(FaceXResult) == 527 * sizeof(float), "Unexpected result layout");
static uint8_t tile[160 * 160 * 3], canvas[640 * 480 * 3];

static void place(int width, int x, int y) {
    for (int row = 0; row < 160; ++row)
        memcpy(canvas + ((y + row) * width + x) * 3, tile + row * 480, 480);
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    FILE *image = fopen(argv[3], "rb");
    if (!image || fread(tile, 1, sizeof(tile), image) != sizeof(tile)) return 1;
    fclose(image);
    FaceX *engine = facex_init(argv[1], argv[2], NULL);
    if (!engine) return 1;
#ifdef FACEX_STATIC_BIONIC_PROBE
    static _Thread_local _Alignas(64) volatile uint32_t tls_guard;
    tls_guard = 1;
#endif
    int index;
    while ((index = getchar()) != EOF) {
        static const int widths[] = {160, 160, 640, 223};
        static const int heights[] = {160, 160, 480, 193};
        static const int positions[5][2] = {{40,50},{245,50},{455,50},{120,270},{380,270}};
        if (index >= 4) return 1;
        int width = widths[index], height = heights[index];
        memset(canvas, 0, (size_t)width * height * 3);
        if (index == 1) place(width, 0, 0);
        if (index == 2)
            for (int i = 0; i < 5; ++i) place(width, positions[i][0], positions[i][1]);
        if (index == 3) place(width, 31, 17);
        FaceXResult faces[12];
        int32_t count = facex_detect(engine, canvas, width, height, faces, 12);
        if (count < 0 || fwrite(&count, sizeof(count), 1, stdout) != 1 ||
            fwrite(faces, sizeof(FaceXResult), count, stdout) != (size_t)count || fflush(stdout)) return 1;
    }
    facex_free(engine);
    return 0;
}
