/* Exercise both outcomes of shrinking the XS weight buffer. */
#include <assert.h>
#include <stdlib.h>
#include <string.h>

static int fail_shrink;
static void* move_or_fail(void* old, size_t size) {
    if (fail_shrink) return NULL;
    void* moved = malloc(size);
    assert(moved);
    memcpy(moved, old, size);
    free(old);
    return moved;
}

#define FACEX_LIB
#define realloc move_or_fail
#include "../src/edgeface_engine.c"
#undef realloc

static void check_compaction(int fail) {
    const size_t count = sizeof(xs_floats) / sizeof(xs_floats[0]);
    Weights w = {0};
    w.n_tensors = (int)count + 1;
    w.tensors = calloc(count + 1, sizeof(*w.tensors));
    w.fp = calloc(count + 1, sizeof(*w.fp));
    assert(w.tensors && w.fp);
    size_t total = 8;
    for (size_t i = 0; i < count; i++) total += xs_floats[i] + 2;
    w.raw_size = total * sizeof(float);
    w.raw = malloc(w.raw_size);
    assert(w.raw);

    /* Leave gaps between tensors and a trailing extension slot. */
    float* cursor = (float*)w.raw + 7;
    float packed_marker = 0;
    size_t retained = 0;
    for (size_t i = 0; i < count; i++) {
        w.tensors[i] = cursor;
        for (size_t j = 0; j < xs_floats[i]; j++) cursor[j] = (float)(i + j);
        if (i % 3 == 1) w.fp[i].data = &packed_marker;
        else if (i % 3 == 2) w.fp[i].quant.packed = &packed_marker;
        else retained += xs_floats[i];
        cursor += xs_floats[i] + 2;
    }
    w.tensors[count] = cursor;
    fail_shrink = fail;
    compact_weights(&w);
    assert(w.raw_size == (fail ? total : retained) * sizeof(float));
    cursor = (float*)w.raw;
    for (size_t i = 0; i < count; i++) {
        if (i % 3) {
            assert(!w.tensors[i]);
            continue;
        }
        assert(w.tensors[i] == cursor);
        for (size_t j = 0; j < xs_floats[i]; j++) assert(cursor[j] == (float)(i + j));
        cursor += xs_floats[i];
    }
    assert(!w.tensors[count]);
    free(w.raw);
    free(w.fp);
    free(w.tensors);
}

static void check_crc(void) {
    static const uint8_t check[] = "123456789";
    assert(xs_crc32(check, 9) == 0xcbf43926u);
    uint8_t data[1024 + 15];
    uint32_t seed = 42;
    for (size_t i = 0; i < sizeof(data); i++) {
        seed = seed * 1664525u + 1013904223u;
        data[i] = (uint8_t)(seed >> 24);
    }
    /* Compare every alignment, lane boundary and tail with the bit recurrence. */
    for (size_t offset = 0; offset < 16; offset++) {
        uint32_t ref = UINT32_MAX;
        assert(xs_crc32(data + offset, 0) == 0);
        for (size_t i = 0; i < 1024; i++) {
            ref ^= data[offset + i];
            for (int b = 0; b < 8; b++)
                ref = (ref >> 1) ^ ((ref & 1) ? 0xedb88320u : 0);
            assert(xs_crc32(data + offset, i + 1) == ~ref);
        }
    }
}

int main(void) {
    check_crc();
    check_compaction(0);
    check_compaction(1);
    puts("Weight relocation and failed shrink passed");
    return 0;
}
