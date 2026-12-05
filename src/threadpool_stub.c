/* Serial implementation for builds without the native worker pool. */
#include "threadpool.h"

void tp_init(int n_threads) {
    (void)n_threads;
}

void tp_parallel_for(tp_task_fn fn, void* ctx, int total, int grain) {
    if (grain <= 0) grain = 1;
    for (int i = 0; i < total; i += grain) {
        int end = i + grain;
        if (end > total) end = total;
        fn(ctx, i, end);
    }
}

void tp_destroy(void) {}

int tp_num_threads(void) { return 1; }

void tp_shutdown(void) { tp_destroy(); }
