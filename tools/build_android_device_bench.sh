#!/usr/bin/env bash
set -euo pipefail
out=${1:?Pass the directory containing the Android libfacex.so and facex.h}
out=$(cd "$out" && pwd)
cd "$(dirname "$0")/.."
case $(uname -s) in
  Linux) host=linux-x86_64 ;;
  Darwin) host=darwin-x86_64 ;;
  *) echo "Use a Linux or macOS NDK host" >&2; exit 1 ;;
esac
bin="${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/$host/bin"
"$bin/aarch64-linux-android24-clang" -std=gnu11 -Wall -Wextra -Werror -O2 \
  -I"$out" tools/android_device_bench.c -L"$out" -lfacex -lm \
  -Wl,-z,max-page-size=16384 -o "$out/facex-device-bench"
"$bin/llvm-strip" --strip-unneeded "$out/facex-device-bench"
