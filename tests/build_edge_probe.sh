#!/usr/bin/env bash
# Compile against the supplied source tree with the same portable FP32 settings.
set -euo pipefail
tree=${1:?}
output=${2:?}
march=${3:?}
units=(facex detect align transformer_ops threadpool_stub weight_crypto)
sources=()
for unit in "${units[@]}"; do sources+=("$tree/src/$unit.c"); done
gcc -O3 "-march=$march" -DFACEX_FP32_ONLY -I"$tree/include" tests/edge_pipeline_probe.c \
    "${sources[@]}" -lm -pthread -o "$output"
