#!/usr/bin/env bash
# Build the public C runtime for offline CPU inference on Android ARM64.
set -euo pipefail
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to an installed Android NDK}"
out=${1:?Pass the Android output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")/.."
case $(uname -s) in
  Linux) host=linux-x86_64 ;;
  Darwin) host=darwin-x86_64 ;;
  *) echo 'Use a Linux or macOS NDK host' >&2; exit 1 ;;
esac
bin="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$host/bin"
cc="$bin/aarch64-linux-android24-clang"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
objects=()
for unit in facex detect align transformer_ops threadpool_stub weight_crypto; do
  object="$tmp/$unit.o"
  "$cc" -std=gnu11 -O3 -fPIC -DFACEX_FP32_ONLY -Iinclude -c "src/$unit.c" -o "$object"
  objects+=("$object")
done
echo '{ global: facex_*; local: *; };' > "$tmp/export.map"
"$cc" -shared -Wl,-z,defs,-z,max-page-size=16384,-soname,libfacex.so \
  "-Wl,--version-script=$tmp/export.map" "${objects[@]}" -lm -o "$tmp/libfacex.so"
"$bin/llvm-strip" --strip-unneeded "$tmp/libfacex.so"
"$bin/llvm-ar" rcs "$tmp/libfacex.a" "${objects[@]}"
cp "$tmp/libfacex.so" "$tmp/libfacex.a" include/facex.h "$out/"
