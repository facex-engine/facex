"""Compare existing detector settings on the scale fixture and procedural controls."""
from collections import Counter
import ctypes as c
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from edge_detector_scale import HEIGHT, WIDTH, Runtime, Scene, assign, fixture


def controls():
    rng = np.random.default_rng(24567)
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.int32)
    images = {
        'gray': np.full((HEIGHT, WIDTH), 127, dtype=np.uint8),
        'checker': (((x // 12 + y // 12) % 2) * 255).astype(np.uint8),
        'diagonal': (((x + 2 * y) // 11 % 3) * 95).astype(np.uint8),
        'gradient': ((x * 255) // WIDTH).astype(np.uint8),
        'noise': rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8),
        'smooth-noise': rng.integers(0, 256, (60, 80, 3), dtype=np.uint8),
    }
    result = []
    for name, array in images.items():
        image = Image.fromarray(array).convert('RGB').resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        result.append(Scene(name, image, image.tobytes(), []))
    return result


def compare(runtime, scenes, negatives):
    lib = runtime.lib
    lib.facex_set_score_threshold.argtypes = [c.c_void_p, c.c_float]
    lib.facex_set_min_box_side.argtypes = [c.c_void_p, c.c_int]
    for width in (640, 480, 320):
        default_hits = None
        for threshold, min_side in ((.5, 16), (.3, 16), (.5, 12), (.3, 12)):
            lib.facex_set_score_threshold(runtime.handle, threshold)
            lib.facex_set_min_box_side(runtime.handle, min_side)
            hits, by_size, unmatched, duplicates = set(), Counter(), 0, 0
            for scene in scenes:
                count, _ = runtime.run(scene, width)
                assigned, dup, other = assign(scene.labels, runtime.rows[:count])
                for index in assigned:
                    hits.add((scene.name, index))
                    by_size[scene.labels[index][0]] += 1
                duplicates += dup
                unmatched += other
            neg = {s.name: runtime.run(s, width)[0] for s in negatives}
            if default_hits is None:
                default_hits = hits
            print(json.dumps(dict(width=width, score=threshold, min_side=min_side, matched=len(hits),
                                  size_hits=by_size, gained=len(hits - default_hits),
                                  lost=len(default_hits - hits), duplicates=duplicates, unmatched=unmatched,
                                  negative_outputs=neg)), flush=True)


if __name__ == '__main__':
    library, weights, detector, tile = map(Path, sys.argv[1:])
    runtime = Runtime(library, weights, detector)
    try:
        compare(runtime, fixture(Image.frombytes('RGB', (160,160), tile.read_bytes())), controls())
    finally:
        runtime.lib.facex_free(runtime.handle)
