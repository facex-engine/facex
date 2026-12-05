"""Exercise the native XS exporter and both loader modes with released weights."""
import argparse
from array import array
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import zlib


def run(*args, data=b"", reject=False):
    result = subprocess.run(args, input=data, capture_output=True, timeout=60)
    if result.returncode != int(reject):
        raise RuntimeError(f"{args} exited {result.returncode}: {result.stderr!r}")
    return result.stdout


def checksum(payload):
    return payload + struct.pack("<I", zlib.crc32(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "fp32", "weights"):
        parser.add_argument(name, type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    cli, fp32, weights = args.cli, args.fp32, args.weights
    rng = random.Random(654)
    frames = array("f", [0]) * (112 * 112 * 3)
    frames.extend(rng.uniform(-1, 1) for _ in range(15 * 112 * 112 * 3))
    inputs = frames.tobytes()
    with tempfile.TemporaryDirectory() as tmp:
        model, other = Path(tmp, "xs.efq"), Path(tmp, "other")
        run(cli, weights, "--export-compact", model)
        blob = model.read_bytes()
        if len(blob) != 2870924 or blob[:4] != b"EFQ1" or checksum(blob[:-4]) != blob:
            raise AssertionError("Unexpected compact layout")
        run(cli, weights, "--export-compact", other)
        if other.read_bytes() != blob:
            raise AssertionError("Repeated exports differ")
        other.write_bytes(b"keep")
        run(cli, weights, "--export-compact", other, reject=True)
        if other.read_bytes() != b"keep":
            raise AssertionError("Existing output was overwritten")
        other.unlink()
        run(cli, model, "--export-compact", other, reject=True)
        run(fp32, weights, "--export-compact", other, reject=True)
        run(fp32, model, "--batch", reject=True)
        expected = run(cli, weights, "--batch", data=inputs)
        actual = run(cli, model, "--batch", data=inputs)
        if len(expected) != 16 * 512 * 4 or actual != expected:
            raise AssertionError("Compact embeddings differ from the original")

        payload = bytearray(blob[:-4])
        # Tensor 49 is the first quantized projection. Its scales precede its rows.
        pos = 8
        for _ in range(49):
            pos += 4 + struct.unpack_from("<I", payload, pos)[0]
        for invalid in (b"", blob[:8], blob[:-1], blob[:-1] + bytes([blob[-1] ^ 1]),
                        checksum(payload[:-4]), checksum(payload + bytes(4))):
            other.write_bytes(invalid)
            run(cli, other, "--batch", reject=True)
        for offset, value in ((4, 0), (8, 4), (pos, 0xffffffff),
                              (pos + 4, 0), (pos + 4, 0x7fc00000), (pos + 4, 0xbf800000)):
            damaged = payload.copy()
            struct.pack_into("<I", damaged, offset, value)
            other.write_bytes(checksum(damaged))
            run(cli, other, "--batch", reject=True)
    print("Compact XS export, embedding parity and invalid inputs passed")


if __name__ == "__main__":
    main()
