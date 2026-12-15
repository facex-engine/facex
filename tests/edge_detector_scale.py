"""Measure the prepared-frame scale tradeoff using the public FaceX C API."""
import argparse
from collections import Counter, defaultdict
import ctypes as c
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import statistics
import time

from PIL import Image

WIDTH, HEIGHT = 640, 480
MODES = (640, 480, 320, 160)
SIZES = (24, 32, 40, 48, 64, 96, 128, 160)
# Hand-marked visible face on the original 160-pixel tile (hair excluded).
FACE_BOX = (20, 50, 130, 160)
NOSE = (83, 104)


class Result(c.Structure):
    _fields_ = [('box', c.c_float * 4), ('score', c.c_float),
                ('landmarks', c.c_float * 10), ('embedding', c.c_float * 512)]


@dataclass
class Scene:
    name: str
    image: Image.Image
    raw: bytes
    labels: list


class Runtime:
    def __init__(self, path, weights, detector):
        self.lib = c.CDLL(str(path.resolve()))
        self.lib.facex_init.argtypes = [c.c_char_p] * 3
        self.lib.facex_init.restype = c.c_void_p
        self.lib.facex_free.argtypes = [c.c_void_p]
        self.lib.facex_free.restype = None
        prefix = [c.c_void_p, c.c_char_p, c.c_int, c.c_int]
        suffix = [c.POINTER(Result), c.c_int]
        self.lib.facex_detect.argtypes = prefix + suffix
        self.lib.facex_detect_prepared.argtypes = prefix + [c.c_char_p] + [c.c_int] * 4 + suffix
        self.handle = self.lib.facex_init(os.fsencode(weights), os.fsencode(detector), None)
        if not self.handle:
            raise RuntimeError('Could not open the release models')
        self.rows = (Result * 32)()

    def run(self, scene, width, prepared_full=False):
        start = time.perf_counter_ns()
        if width == WIDTH and not prepared_full:
            count = self.lib.facex_detect(self.handle, scene.raw, WIDTH, HEIGHT, self.rows, 32)
        else:
            height = width * HEIGHT // WIDTH
            small = scene.raw if width == WIDTH else scene.image.resize(
                (width, height), Image.Resampling.BILINEAR).tobytes()
            count = self.lib.facex_detect_prepared(self.handle, scene.raw, WIDTH, HEIGHT, small,
                                                   width, height, width, height, self.rows, 32)
        ms = (time.perf_counter_ns() - start) / 1e6
        if not 0 <= count <= 32:
            raise RuntimeError(f'Invalid detector result {count}')
        return count, ms


def make_scene(tile, name, copies):
    image = Image.new('RGB', (WIDTH, HEIGHT))
    labels = []
    for size, x, y in copies:
        image.paste(tile.resize((size, size), Image.Resampling.BILINEAR), (x, y))
        scale = size / 160
        box = tuple((x if i % 2 == 0 else y) + edge * scale for i, edge in enumerate(FACE_BOX))
        nose = (x + NOSE[0] * scale, y + NOSE[1] * scale)
        labels.append((size, box, nose))
    return Scene(name, image, image.tobytes(), labels)


def fixture(tile):
    scenes = [make_scene(tile, 'blank', [])]
    for size in SIZES:
        for pose, (x, y) in enumerate(((0, 0), ((WIDTH - size) // 2 + 3, (HEIGHT - size) // 2 + 1),
                                         (WIDTH - size, HEIGHT - size))):
            scenes.append(make_scene(tile, f'single-{size}-{pose}', [(size, x, y)]))
    positions = [(1, 3), (221, 5), (476, 7), (91, 281), (390, 285)]
    for j in range(8):
        copies = [(SIZES[(j + i) % len(SIZES)], x + j % 3, y + j % 5)
                  for i, (x, y) in enumerate(positions)]
        scenes.append(make_scene(tile, f'mixed-{j}', copies))
    scenes.append(make_scene(tile, 'large-five', [(160, x, y) for x, y in positions]))
    return scenes


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    areas = [(r[2]-r[0])*(r[3]-r[1]) for r in (a, b)]
    return overlap / (sum(areas) - overlap) if overlap else 0.0


def assign(labels, rows):
    candidates = []
    for i, (_, box, (nx, ny)) in enumerate(labels):
        for j, row in enumerate(rows):
            b = row.box
            if b[0] <= nx <= b[2] and b[1] <= ny <= b[3] and iou(box, b) >= .35:
                candidates.append((iou(box, b), i, j))
    assigned, used = {}, set()
    for _, i, j in sorted(candidates, reverse=True):
        if i not in assigned and j not in used:
            assigned[i] = rows[j]
            used.add(j)
    duplicates = len({j for _, _, j in candidates} - used)
    return assigned, duplicates, len(rows) - len(used) - duplicates


def cosine(a, b):
    return sum(x*y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


def quality(runtime, scenes):
    reference = {}
    for width in MODES:
        expected, hits = Counter(), Counter()
        duplicates = extras = blank_outputs = lost = gained = 0
        drift, cosines = [], []
        for scene in scenes:
            count, _ = runtime.run(scene, width)
            rows = [Result.from_buffer_copy(runtime.rows[i]) for i in range(count)]
            if width == WIDTH:
                other, _ = runtime.run(scene, width, prepared_full=True)
                if count != other or any(bytes(row) != bytes(runtime.rows[i]) for i, row in enumerate(rows)):
                    raise AssertionError('Full-size prepared and default paths differ')
            if any(not all(math.isfinite(v) for v in (*r.box, *r.landmarks, r.score, *r.embedding))
                   or math.hypot(*r.embedding) < 1e-6 for r in rows):
                raise AssertionError('Invalid detector record')
            matched, dup, extra = assign(scene.labels, rows)
            duplicates += dup
            extras += extra
            if not scene.labels:
                blank_outputs += count
            for index, (size, _, _) in enumerate(scene.labels):
                expected[size] += 1
                key = scene.name, index
                if index in matched:
                    row = matched[index]
                    hits[size] += 1
                    if width == WIDTH:
                        reference[key] = row
                    if key in reference:
                        base = reference[key]
                        drift.append(max(abs(x-y) for x, y in zip(row.box, base.box)))
                        cosines.append(cosine(row.embedding, base.embedding))
                    else:
                        gained += 1
                elif key in reference:
                    lost += 1
        if width == WIDTH and (not hits[160] or blank_outputs):
            raise AssertionError('Invalid baseline fixture')
        print(json.dumps(dict(width=width, scenes=len(scenes), labels=sum(expected.values()),
                              matched=sum(hits.values()), duplicates=duplicates, other_unmatched_outputs=extras,
                              blank_outputs=blank_outputs, gained_vs_full=gained, lost_vs_full=lost,
                              size_hits={s: [hits[s], expected[s]] for s in SIZES},
                              shared_faces=len(drift), max_box_edge_delta_px=max(drift, default=None),
                              min_same_placement_cosine=min(cosines, default=None),
                              median_same_placement_cosine=statistics.median(cosines) if cosines else None)),
              flush=True)


def performance(runtime, scenes, samples):
    selected = ('single-160-1', 'large-five', 'mixed-0')
    for name in selected:
        scene = next(s for s in scenes if s.name == name)
        series, counts = defaultdict(list), {}
        for i in range(samples + 4):
            order = MODES[i % 4:] + MODES[:i % 4]
            for width in order:
                count, ms = runtime.run(scene, width)
                if width in counts and counts[width] != count:
                    raise AssertionError('Detection count changed on static input')
                counts[width] = count
                if i >= 4:
                    series[width].append(ms)
        for width in MODES:
            values = sorted(series[width])
            print(json.dumps(dict(scene=name, width=width, face_outputs=counts[width], samples=len(values),
                                  p50_ms=round(statistics.median(values), 3),
                                  p95_ms=round(values[math.ceil(.95 * len(values))-1], 3))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('library', 'weights', 'detector', 'tile'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--samples', type=int, default=32)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('samples must be positive')
    runtime = Runtime(args.library, args.weights, args.detector)
    try:
        scenes = fixture(Image.frombytes('RGB', (160, 160), args.tile.read_bytes()))
        quality(runtime, scenes)
        performance(runtime, scenes, args.samples)
    finally:
        runtime.lib.facex_free(runtime.handle)
