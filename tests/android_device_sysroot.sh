#!/usr/bin/env bash
# Keep the SDK image on the CI runner. The kit contains only the FaceX files.
set -euo pipefail
image=${1:?Pass the Android system image}
root=${2:?Pass the destination sysroot}
mkdir -p "$root/system/bin"
if [[ "$(od -An -N4 -tx1 "$image" | tr -d ' ')" == 3aff26ed ]]; then
    simg2img "$image" "$root/system.raw"
    image="$root/system.raw"
fi
prefix=""
if ! debugfs -R 'stat /bin/linker64' "$image" 2>/dev/null | grep 'Inode:' >/dev/null; then
    prefix=/system
fi
debugfs -R "dump $prefix/bin/linker64 $root/system/bin/linker64" "$image"
debugfs -R "rdump $prefix/lib64 $root/system" "$image"
chmod +x "$root/system/bin/linker64"
test -f "$root/system/lib64/libc.so"
