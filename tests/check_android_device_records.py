"""Compare records written by the Android loader and a native FP32 reference."""
import math
from pathlib import Path
import struct
import sys

record = struct.Struct("<527f")

def read(name):
    data = Path(name).read_bytes()
    if len(data) != 6 * record.size:
        raise ValueError("Expected six complete face records")
    rows = list(record.iter_unpack(data))
    # Repeated fixture faces can change confidence order between architectures.
    return rows[:1] + sorted(rows[1:], key=lambda row: row[0])

reference, actual = map(read, sys.argv[1:])
geometry, confidence, embedding = 0.0, 0.0, 0.0
for a, b in zip(reference, actual):
    if not all(map(math.isfinite, (*a, *b))):
        raise ValueError("Nonfinite record")
    geometry = max(geometry, *(abs(a[i] - b[i]) for i in (*range(4), *range(5, 15))))
    confidence = max(confidence, abs(a[4] - b[4]))
    embedding = max(embedding, *(abs(x - y) for x, y in zip(a[15:], b[15:])))
if geometry > .05 or confidence > .001 or embedding > .002:
    raise ValueError(f"Output drift {geometry=} {confidence=} {embedding=}")
print(f"6 records, 3072 components, {geometry=:.8g} {confidence=:.8g} {embedding=:.8g}")
