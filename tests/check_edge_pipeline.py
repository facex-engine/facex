"""Replay the public camera pipeline against a second persistent C runtime."""
import argparse
from contextlib import ExitStack
from itertools import permutations
import math
import statistics
import struct
import subprocess
import time

COUNTS = (0, 1, 5, 1)
RECORD = struct.Struct("<527f")


def frame(proc, scene):
    proc.stdin.write(bytes([scene]))
    proc.stdin.flush()
    count, = struct.unpack("<i", proc.stdout.read(4))
    if count != COUNTS[scene]:
        raise ValueError(f"Scene {scene} expected {COUNTS[scene]} faces, got {count}")
    return [RECORD.unpack(proc.stdout.read(RECORD.size)) for _ in range(count)]


def compare(left, right):
    # Sort by position when confidence order changes for repeated fixture faces.
    aligned = min(permutations(right), key=lambda rows: sum(
        abs(a[i] - b[i]) for a, b in zip(left, rows) for i in range(4)))
    for a, b in zip(left, aligned):
        if not all(map(math.isfinite, (*a, *b))):
            raise ValueError("Nonfinite face output")
        geometry = max(abs(a[i] - b[i]) for i in (*range(4), *range(5, 15)))
        score = abs(a[4] - b[4])
        u, v = a[15:], b[15:]
        cosine = sum(x * y for x, y in zip(u, v)) / (math.hypot(*u) * math.hypot(*v))
        drift = max(abs(x - y) for x, y in zip(u, v))
        yield geometry, score, cosine, drift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("weights")
    parser.add_argument("detector")
    parser.add_argument("fixture")
    parser.add_argument("--qemu")
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--reference-name", default="main")
    parser.add_argument("--exact", action="store_true",
                        help="Require identical ordered face records on matching CPU builds")
    args = parser.parse_args()
    files = [args.weights, args.detector, args.fixture]
    commands = [[args.reference], ([args.qemu] if args.qemu else []) + [args.candidate]]
    with ExitStack() as stack:
        engines = [stack.enter_context(subprocess.Popen(cmd + files, stdin=subprocess.PIPE,
                                                       stdout=subprocess.PIPE)) for cmd in commands]
        try:
            records = []
            for index in (1, 2, 3, 0, 2, 1):
                before, after = (frame(p, index) for p in engines)
                if args.exact and any(RECORD.pack(*a) != RECORD.pack(*b)
                                      for a, b in zip(before, after, strict=True)):
                    raise ValueError(f"Scene {index} produced different ordered face records")
                records.extend(compare(before, after))
            geo, score, cosines, drifts = zip(*records)
            print(f"6 frames, {len(records)} matched faces, {len(records)*512} embedding components, "
                  f"max_geometry_px={max(geo):.8g} max_score_delta={max(score):.8g} "
                  f"min_cosine={min(cosines):.10f} max_abs_embedding={max(drifts):.8g}", flush=True)
            if max(geo) > 0.05 or max(score) > 0.001 or min(cosines) < 0.99999 or max(drifts) > 0.002:
                raise ValueError("End to end output outside FP32 tolerances")
            for index in (1, 2) if args.samples else ():
                for _ in range(4):
                    for p in engines:
                        frame(p, index)
                samples = [[], []]
                for i in range(args.samples):
                    for rev in (i % 2, 1 - i % 2):
                        start = time.perf_counter_ns()
                        frame(engines[rev], index)
                        samples[rev].append((time.perf_counter_ns() - start) / 1e6)
                for name, times in zip((args.reference_name, "combined"), samples):
                    print(f"{name} faces={COUNTS[index]} samples={len(times)} "
                          f"median_ms={statistics.median(times):.3f} "
                          f"p95_ms={sorted(times)[math.ceil(.95*len(times))-1]:.3f}", flush=True)
        finally:
            for p in engines:
                p.stdin.close()
            for p in engines:
                if p.wait(timeout=30):
                    raise RuntimeError(f"Probe failed {p.args[0]}")

if __name__ == "__main__":
    main()
