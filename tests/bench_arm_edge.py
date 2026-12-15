"""Replay aligned RGB crops through persistent FaceX servers on a single Linux CPU."""
import argparse
from array import array
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import statistics
import subprocess
import time

DIM = 512


def crops(fixture):
    raw = fixture.read_bytes()
    if len(raw) != 160 * 160 * 3:
        raise ValueError("Expected a 160 by 160 RGB fixture")
    rng = random.Random(482103)
    result = []
    # Different translations, exposures and horizontal orientations of one fixture.
    for i in range(16):
        values = array("f")
        for y in range(112):
            sy = 10 + (i % 4) * 3 + y
            for x in range(112):
                sx = 12 + ((i // 4) % 2) * 7 + (111 - x if i >= 8 else x)
                offset = (sy * 160 + sx) * 3
                for channel in raw[offset:offset + 3]:
                    pixel = min(255, max(0, channel + (i % 3 - 1) * 10))
                    values.append(pixel / 127.5 - 1)
        result.append(values.tobytes())
    # Unlabelled noise inputs exercise a wider range of cosine scores.
    for _ in range(8):
        result.append(array("f", (rng.uniform(-1, 1) for _ in range(112 * 112 * 3))).tobytes())
    return result


def request(proc, crop):
    proc.stdin.write(crop)
    proc.stdin.flush()
    reply = proc.stdout.read(DIM * 4)
    if len(reply) != DIM * 4:
        raise RuntimeError(f"Incomplete inference response from {proc.args[0]} (exit {proc.poll()})")
    return reply


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def cutoff(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def verify(label, reference, candidate):
    left = [array("f", x) for x in reference]
    right = [array("f", x) for x in candidate]
    if not all(math.isfinite(x) for row in left + right for x in row):
        raise RuntimeError("Nonfinite embedding")
    if len(set(reference)) != len(reference) or len(set(candidate)) != len(candidate):
        raise RuntimeError("Duplicate fixture embeddings")
    same_input = [cosine(x, y) for x, y in zip(left, right)]
    pairs = [(i, j) for i in range(len(left)) for j in range(i)]
    scores = [(cosine(left[i], left[j]), cosine(right[i], right[j])) for i, j in pairs]
    changed = sum((x > .3) != (y > .3) for x, y in scores)
    print(json.dumps(dict(comparison=label, inputs=len(left), component_count=len(left) * DIM,
        bit_differences=sum(x != y for a, b in zip(reference, candidate)
                            for x, y in zip(array("I", a), array("I", b))),
        min_same_input_cosine=min(same_input), max_component_delta=max(abs(x - y)
        for a, b in zip(left, right) for x, y in zip(a, b)), score_pairs=len(scores),
        max_pair_score_delta=max(abs(x - y) for x, y in scores),
        baseline_accepts=sum(x > .3 for x, _ in scores), baseline_rejects=sum(x <= .3 for x, _ in scores),
        decisions_changed=changed)), flush=True)
    if min(same_input) < .99999 or changed:
        raise RuntimeError("Embedding agreement check failed")


def process_stats(pid):
    stats = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"VmHWM", "VmPeak", "VmRSS", "Threads"}:
            stats[key] = int(value.split()[0])
    return stats


def run(args):
    inputs = crops(args.fixture)
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    print(json.dumps(dict(cpu_affinity=[cpu], address_space_cap_mib=args.limit_mib,
                          samples_per_mode=args.rounds, weight_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest())), flush=True)

    def limit():
        budget = args.limit_mib * 1024 ** 2
        resource.setrlimit(resource.RLIMIT_AS, (budget, budget))

    with ExitStack() as stack:
        procs = []
        for binary in args.binaries:
            proc = subprocess.Popen([str(binary.resolve()), str(args.weights.resolve()), "--server"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=limit)
            stack.callback(proc.wait, 10)
            stack.callback(proc.stdout.close)
            stack.callback(proc.stdin.close)
            first = request(proc, inputs[0])
            if not first:
                raise RuntimeError("No initialization reply")
            procs.append(proc)
        expected = [[request(proc, x) for x in inputs] for proc in procs]
        for i, outputs in enumerate(expected):
            verify(args.binaries[i].name, expected[0], outputs)
        by_name = {binary.name: rows for binary, rows in zip(args.binaries, expected)}
        for pair in args.require_identical:
            before, after = pair.split(",")
            if by_name[before] != by_name[after]:
                raise RuntimeError(f"Bitwise mismatch between {before} and {after}")
            print(json.dumps(dict(bitwise_identical=[before, after], components=len(inputs) * DIM)), flush=True)
        rng = random.Random(8123)
        for faces in (1, 5):
            samples = [[] for _ in procs]
            for step in range(args.rounds):
                indices = [(step * 5 + k) % len(inputs) for k in range(faces)]
                order = list(range(len(procs)))
                rng.shuffle(order)
                for idx in order:
                    start = time.perf_counter_ns()
                    replies = [request(procs[idx], inputs[j]) for j in indices]
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    if any(output != expected[idx][j] for output, j in zip(replies, indices)):
                        raise RuntimeError("Timed replay changed embedding")
                    samples[idx].append(elapsed)
            for binary, latencies, proc in zip(args.binaries, samples, procs):
                print(json.dumps(dict(engine=binary.name, binary_bytes=binary.stat().st_size,
                    faces_per_request_group=faces, samples=len(latencies), p50_ms=statistics.median(latencies),
                    p95_ms=cutoff(latencies, .95), faces_per_second=faces * 1000 / statistics.mean(latencies),
                    **process_stats(proc.pid))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("binaries", nargs="+", type=Path)
    parser.add_argument("--require-identical", action="append", default=[], metavar="BEFORE,AFTER",
                        help="Require every output byte to agree for this pair of executable names")
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--limit-mib", type=int, default=64)
    args = parser.parse_args()
    if args.rounds <= 0 or args.limit_mib <= 0:
        parser.error("Rounds and memory budget must be positive")
    run(args)
