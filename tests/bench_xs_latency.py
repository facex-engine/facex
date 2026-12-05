"""Alternate native XS builds, time individual warm calls and compare every output."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np


class Engine:
    def __init__(self, library, weights):
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.lib.facex_init.argtypes = [ct.c_char_p] * 3
        self.lib.facex_init.restype = ct.c_void_p
        self.lib.facex_free.argtypes = [ct.c_void_p]
        self.lib.facex_free.restype = None
        self.embed = self.lib.facex_embed
        self.embed.argtypes = [ct.c_void_p] * 3
        self.handle = self.lib.facex_init(bytes(Path(weights)), None, None)
        if not self.handle:
            raise RuntimeError(f"Cannot load {library} with {weights}")

    def measure(self, inputs):
        output = np.empty((len(inputs), 512), dtype=np.float32)
        times = []
        for image, vector in zip(inputs, output):
            source, target = image.ctypes.data, vector.ctypes.data
            start = time.perf_counter_ns()
            status = self.embed(self.handle, source, target)
            elapsed = time.perf_counter_ns() - start
            if status:
                raise RuntimeError("Embedding failed")
            times.append(elapsed / 1e6)
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite embedding")
        return output.tobytes(), times

    def close(self):
        self.lib.facex_free(self.handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", nargs=3, metavar=("NAME", "LIB", "WEIGHTS"),
                        action="append", required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--samples", type=int, default=500)
    args = parser.parse_args()
    if min(args.rounds, args.samples) <= 0:
        parser.error("Use positive sample and round counts")
    rng = np.random.default_rng(20261205)
    engines = {}
    timings = {}
    try:
        for name, lib, weights in args.engine:
            if name in engines:
                parser.error("Engine names must be unique")
            engines[name] = Engine(lib, weights)
            timings[name] = []
        order = list(engines)
        for i in range(args.rounds):
            inputs = rng.random((args.samples + 20, 112, 112, 3), dtype=np.float32)
            inputs *= 2
            inputs -= 1
            reference = None
            for name in order:
                engines[name].measure(inputs[:20])
                output, times = engines[name].measure(inputs[20:])
                if reference is not None and reference != output:
                    raise ValueError(f"Embedding mismatch in round {i + 1} for {name}")
                reference = output
                timings[name].append(times)
            order = order[1:] + order[:1]
    finally:
        for engine in engines.values():
            engine.close()
    result = {}
    for name, runs in timings.items():
        times = np.asarray(runs)
        result[name] = dict(calls=times.size, under_one_ms=int((times < 1).sum()),
                            p50_ms=float(np.percentile(times, 50)),
                            p95_ms=float(np.percentile(times, 95)),
                            p99_ms=float(np.percentile(times, 99)),
                            round_medians_ms=np.median(times, axis=1).tolist())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
