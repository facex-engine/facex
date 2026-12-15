"""Evaluate face boxes on a deterministic, upright Open Images validation sample."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import time

from PIL import Image


DATASET = "https://storage.googleapis.com/openimages"
BOX_URL = DATASET + "/v5/validation-annotations-bbox.csv"
CLASS_URL = DATASET + "/v5/class-descriptions-boxable.csv"
META_URL = DATASET + "/2018_04/validation/validation-images-with-rotation.csv"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"
SIZES = (640, 480, 320, 160)
FACE = "/m/0dzct"
CAPACITY = 1024


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, file):
    temporary = file.with_suffix(".part")
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                    "--retry", "3", "--retry-all-errors", "--max-time", "90",
                    url, "-o", str(temporary)], check=True)
    temporary.replace(file)


def prepare(root, count):
    root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for url, name in ((CLASS_URL, "classes.csv"), (META_URL, "metadata.csv"), (BOX_URL, "boxes.csv")):
        path = root / name
        download(url, path)
        hashes[name] = digest(path)
    with (root / "classes.csv").open(newline="") as stream:
        assert dict(csv.reader(stream))[FACE].lower() == "human face"
    with (root / "metadata.csv").open(newline="") as stream:
        upright = {r["ImageID"] for r in csv.DictReader(stream)
                   if r["Rotation"] in ("0", "0.0") and
                   r["License"].rstrip("/").replace("http:", "https:") ==
                   "https://creativecommons.org/licenses/by/2.0"}
    boxes = defaultdict(list)
    excluded = set()
    with (root / "boxes.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["ImageID"]
            if row["LabelName"] != FACE or key not in upright:
                continue
            if any(row[f] != "0" for f in ("IsGroupOf", "IsInside", "IsDepiction")):
                excluded.add(key)
            elif float(row["Confidence"]) == 1:
                boxes[key].append([float(row[k]) for k in ("XMin", "YMin", "XMax", "YMax")])
    eligible = set(boxes) - excluded
    ids = sorted(eligible, key=lambda key: hashlib.sha256(("facex:openimages:1:" + key).encode()).digest())[:count]
    if len(ids) != count:
        raise RuntimeError(f"Only {len(ids)} eligible photos")
    def fetch(key):
        path = root / (key + ".jpg")
        download(IMAGE_URL.format(key), path)
        with Image.open(path) as image:
            image.verify()
        return dict(id=key, sha256=digest(path), boxes=boxes[key])
    with ThreadPoolExecutor(max_workers=8) as executor:
        photos = list(executor.map(fetch, ids))
    manifest = dict(source=BOX_URL, metadata=META_URL, jpeg=IMAGE_URL,
                    selection="sha256(facex:openimages:1:<image ID>) ascending",
                    metadata_sha256=hashes, eligible=len(eligible), photos=photos)
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n")
    if count == 200 and digest(path) != "b2d7390a5822aada89d7c589b68c923b5c9e7900c6b31c24aca4ef8e138df4b5":
        raise ValueError("Validation sample or its source metadata changed")
    print("Corpus", json.dumps(dict(metadata_sha256=hashes, eligible=len(eligible), selected=len(ids),
                                    manifest_sha256=digest(path))), flush=True)


class Face(C.Structure):
    _fields_ = [("values", C.c_float * 15)]


class Detector:
    def __init__(self, library, weights, threshold):
        self.lib = C.CDLL(str(library.resolve()))
        self.lib.detect_init.argtypes = [C.c_char_p]
        self.lib.detect_init.restype = C.c_void_p
        self.lib.detect_run.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_int, C.POINTER(Face), C.c_int]
        self.lib.detect_free.argtypes = [C.c_void_p]
        self.lib.detect_set_score_threshold.argtypes = [C.c_void_p, C.c_float]
        self.lib.detect_set_score_threshold.restype = None
        self.handle = self.lib.detect_init(bytes(weights))
        if not self.handle:
            raise ValueError("Detector initialization failed")
        if threshold is not None:
            self.lib.detect_set_score_threshold(self.handle, threshold)
        self.output = (Face * CAPACITY)()

    def run(self, data, width, height):
        start = time.perf_counter_ns()
        count = self.lib.detect_run(self.handle, data, width, height, self.output, CAPACITY)
        latency = (time.perf_counter_ns() - start) / 1e6
        if not 0 <= count < CAPACITY:
            raise ValueError(f"Invalid or truncated detection count {count}")
        return [tuple(self.output[i].values) for i in range(count)], latency

    def close(self):
        self.lib.detect_free(self.handle)


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = x * y
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0


def match(detections, boxes):
    used = set()
    for det in sorted(detections, key=lambda d: -d[4]):
        candidates = [(iou(det, box), i) for i, box in enumerate(boxes) if i not in used]
        overlap, index = max(candidates, default=(0, -1))
        if overlap >= .5:
            used.add(index)
    return used


def bin_at_640(box, w, h):
    size = min((box[2]-box[0])*w, (box[3]-box[1])*h) * 640 / max(w, h)
    return "under32" if size < 32 else "32to63" if size < 64 else "64plus"


def evaluate(root, weights, library, reference_library, threshold, sizes=SIZES):
    manifest = json.loads((root / "manifest.json").read_text())
    detector = Detector(library, weights, threshold)
    reference = Detector(reference_library, weights, threshold) if reference_library else None
    results = defaultdict(Counter)
    times = defaultdict(list)
    candidate_times = defaultdict(list)
    records = 0
    different = Counter()
    changed_counts = Counter()
    first = {}
    try:
        for order, photo in enumerate(manifest["photos"]):
            path = root / (photo["id"] + ".jpg")
            assert digest(path) == photo["sha256"]
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            bins = [bin_at_640(box, *rgb.size) for box in photo["boxes"]]
            hits = {}
            for edge in sizes[order % len(sizes):] + sizes[:order % len(sizes)]:
                w, h = [max(1, round(v * edge / max(rgb.size))) for v in rgb.size]
                raw = rgb.resize((w, h), Image.Resampling.BILINEAR).tobytes()
                if reference and order == 0:
                    for _ in range(4):
                        detector.run(raw, w, h)
                        reference.run(raw, w, h)
                if reference and order % 2:
                    other, candidate_ms = reference.run(raw, w, h)
                dets, latency = detector.run(raw, w, h)
                if reference:
                    if order % 2 == 0:
                        other, candidate_ms = reference.run(raw, w, h)
                    candidate_times[edge].append(candidate_ms)
                    baseline = C.string_at(detector.output, len(dets) * C.sizeof(Face))
                    candidate = C.string_at(reference.output, len(other) * C.sizeof(Face))
                    if baseline != candidate:
                        different[edge] += 1
                        changed_counts[edge] += len(dets) != len(other)
                        first.setdefault(edge, photo["id"])
                records += len(dets)
                times[edge].append(latency)
                boxes = [[x1*w, y1*h, x2*w, y2*h] for x1,y1,x2,y2 in photo["boxes"]]
                matched = match(dets, boxes)
                hits[edge] = matched
                counts = results[edge]
                counts["annotations"] += len(boxes)
                counts["matched"] += len(matched)
                counts["unmatched_predictions"] += len(dets) - len(matched)
                for i, label in enumerate(bins):
                    counts[label + "_all"] += 1
                    counts[label + "_matched"] += i in matched
            for edge, matched in hits.items():
                results[edge]["lost_vs_640"] += len(hits[640] - matched)
                results[edge]["gained_vs_640"] += len(matched - hits[640])
    finally:
        detector.close()
        if reference:
            reference.close()
    for edge in sizes:
        samples = times[edge]
        result = dict(results[edge], edge=edge, threshold=threshold if threshold is not None else "default",
                      images=len(samples), median_ms=round(median(samples),3),
                      p95_ms=round(sorted(samples)[math.ceil(.95*len(samples))-1],3))
        print("FaceBoxResult", json.dumps(result, sort_keys=True), flush=True)
        if reference:
            after = candidate_times[edge]
            ratios = [b / a for a, b in zip(samples, after)]
            pair = dict(edge=edge, photos=len(samples), baseline_median_ms=round(median(samples),3),
                        candidate_median_ms=round(median(after),3),
                        baseline_p95_ms=round(sorted(samples)[math.ceil(.95*len(samples))-1],3),
                        candidate_p95_ms=round(sorted(after)[math.ceil(.95*len(after))-1],3),
                        median_paired_ratio=round(median(ratios),5), candidate_faster=sum(x<1 for x in ratios),
                        different_frames=different[edge])
            print("PairedPhotoTimings", json.dumps(pair, sort_keys=True), flush=True)
    if reference:
        print("ReferenceComparison", json.dumps(dict(baseline_records=records,
              different_frames_by_edge=different, changed_counts_by_edge=changed_counts,
              first_difference=first), sort_keys=True), flush=True)
        if different:
            raise ValueError("One or more returned detection records differed")


def main():
    command = argparse.ArgumentParser(description=__doc__)
    modes = command.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("corpus", type=Path)
    prep.add_argument("--count", type=int, default=200)
    ev = modes.add_parser("evaluate")
    ev.add_argument("corpus", type=Path)
    ev.add_argument("weights", type=Path)
    ev.add_argument("library", type=Path)
    ev.add_argument("--reference-library", type=Path)
    ev.add_argument("--threshold", type=float)
    ev.add_argument("--sizes", type=int, nargs="+", default=SIZES, choices=SIZES)
    args = command.parse_args()
    if args.mode == "prepare":
        prepare(args.corpus, args.count)
    else:
        if args.threshold is not None and not 0 <= args.threshold <= 1:
            command.error("Threshold must be between zero and one")
        if 640 not in args.sizes or len(set(args.sizes)) != len(args.sizes):
            command.error("Choose distinct sizes including the 640 pixel anchor")
        evaluate(args.corpus, args.weights, args.library, args.reference_library, args.threshold, tuple(args.sizes))


if __name__ == "__main__":
    main()
