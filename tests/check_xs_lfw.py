"""Compare two native builds on all ten LFW folds without extracting the archive."""
import argparse
import ctypes as ct
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

ARCHIVE_SHA256 = "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0"
PAIRS = Path(__file__).resolve().parents[1] / "lfw_pairs.txt"


def pairs():
    def name(person, index):
        return f"lfw/{person}/{person}_{int(index):04d}.jpg"

    header, *lines = PAIRS.read_text().splitlines()
    if header.split() != ["10", "300"] or len(lines) != 6000:
        raise ValueError("Expected the ten standard LFW folds")
    for line in lines:
        fields = line.split()
        if len(fields) == 3:
            person, i, j = fields
            yield name(person, i), name(person, j), True
        else:
            a, i, b, j = fields
            yield name(a, i), name(b, j), False


class Engine:
    def __init__(self, library, weights, detector):
        self.lib = ct.CDLL(str(library.resolve()))
        self.lib.facex_init.argtypes = [ct.c_char_p] * 3
        self.lib.facex_init.restype = ct.c_void_p
        self.lib.facex_free.argtypes = [ct.c_void_p]
        self.lib.facex_free.restype = None
        self.lib.facex_detect.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int
        ]
        self.handle = self.lib.facex_init(bytes(weights), bytes(detector), None)
        if not self.handle:
            raise RuntimeError(f"Cannot load {library} with {weights}")

    def close(self):
        self.lib.facex_free(self.handle)

    def detect(self, image):
        results = np.zeros((32, 15 + 512), dtype=np.float32)
        n = self.lib.facex_detect(self.handle, image.ctypes.data, 256, 256, results.ctypes.data, 32)
        if not 0 <= n <= 32 or not np.isfinite(results[:n]).all():
            raise RuntimeError("Invalid detector output")
        return results[:n]


def select(faces):
    if not len(faces):
        return None
    # Prefer a large central face without consulting the pair label.
    x1, y1, x2, y2 = faces[:, :4].T
    distance = ((x1 + x2) / 2 - 128)**2 + ((y1 + y2) / 2 - 128)**2
    index = np.argmax((x2 - x1) * (y2 - y1) - 2 * distance)
    v = faces[index, 15:].astype(np.float64)
    norm = np.linalg.norm(v)
    return v / norm if norm else None


def evaluate(records, vectors):
    # Missing detections always reject the pair and stay in the denominator.
    scores = np.array([
        np.dot(vectors[a], vectors[b]) if vectors[a] is not None and vectors[b] is not None
        else -np.inf for a, b, _ in records
    ])
    labels = np.array([same for _, _, same in records])
    grid = np.linspace(-1, 1, 801)
    predictions = np.empty(len(scores), dtype=bool)
    folds = []
    for fold in range(10):
        test = np.arange(len(scores)) // 600 == fold
        good = (scores[~test, None] > grid) == labels[~test, None]
        threshold = grid[good.sum(axis=0).argmax()]
        predictions[test] = scores[test] > threshold
        folds.append(float(np.mean(predictions[test] == labels[test])))
    return dict(pairs=len(scores), missing_pairs=int((~np.isfinite(scores)).sum()),
                false_accepts=int((predictions & ~labels).sum()),
                false_rejects=int((~predictions & labels).sum()),
                accuracy=float(np.mean(predictions == labels)), folds=folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "detector", "reference_lib", "reference_weights", "new_lib", "new_weights"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    with args.archive.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the original LFW archive")
    records = list(pairs())
    needed = {path for a, b, _ in records for path in (a, b)}
    engines = []
    vectors = [{}, {}]
    changed = detections = 0
    try:
        for lib, weights in [(args.reference_lib, args.reference_weights), (args.new_lib, args.new_weights)]:
            engines.append(Engine(lib, weights, args.detector))
        with tarfile.open(args.archive, "r|gz") as archive:
            for member in archive:
                if member.name not in needed or not member.isfile():
                    continue
                needed.remove(member.name)
                with Image.open(io.BytesIO(archive.extractfile(member).read())) as image:
                    frame = np.zeros((256, 256, 3), dtype=np.uint8)
                    frame[3:253, 3:253] = np.asarray(image.convert("RGB"))
                results = [engine.detect(frame) for engine in engines]
                changed += results[0].tobytes() != results[1].tobytes()
                detections += len(results[0])
                for mapping, faces in zip(vectors, results):
                    mapping[member.name] = select(faces)
                if len(vectors[0]) % 1000 == 0:
                    print(f"Compared {len(vectors[0])} images", flush=True)
    finally:
        for engine in engines:
            engine.close()
    if needed:
        raise ValueError(f"Missing {len(needed)} images")
    print(json.dumps(dict(images=len(vectors[0]), reference_detections=detections,
                          changed_images=changed, reference=evaluate(records, vectors[0]),
                          candidate=evaluate(records, vectors[1])), indent=2))
    if changed:
        raise SystemExit("Native results differ")


if __name__ == "__main__":
    main()
