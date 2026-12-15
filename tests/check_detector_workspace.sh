#!/usr/bin/env bash
# Run on Linux with a GNU-compatible linker. The reference may be another revision.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: bash tests/check_detector_workspace.sh weights.bin face.rgb [reference.c]" >&2
    exit 2
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
symbols=()
for name in init run run_threshold free version set_score_threshold set_nms_threshold set_min_box_side; do
    symbols+=("-Ddetect_$name=reference_detect_$name")
done
flags=(-O3 -Iinclude)
"${CC:-cc}" "${flags[@]}" "${symbols[@]}" -c "${3:-src/detect.c}" -o "$work/reference.o"
"${CC:-cc}" "${flags[@]}" tests/detect_workspace.c src/detect.c "$work/reference.o" \
    -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc -lm -o "$work/check"
"$work/check" "$1" "$2"
