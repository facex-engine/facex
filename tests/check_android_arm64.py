"""Check Android ELF packaging and compare deterministic offline recognition outputs."""
import math
from pathlib import Path
import re
import struct
import subprocess
import sys


def read_elf(tool, *args):
    return subprocess.check_output([tool, *args], text=True)


def check_elf(tool, path, header):
    if not re.search(r'Machine:\s+AArch64', read_elf(tool, '-hW', path)):
        raise ValueError('Expected an AArch64 ELF')
    dynamic = read_elf(tool, '-dW', path)
    dependencies = sorted(re.findall(r'\(NEEDED\).*?\[(.+?)\]', dynamic))
    if set(dependencies) - {'libc.so', 'libm.so', 'libdl.so'} or 'libc.so' not in dependencies:
        raise ValueError(f'Unexpected Android dependencies {dependencies}')
    program_headers = read_elf(tool, '-lW', path)
    alignment = [int(line.split()[-1], 16) for line in program_headers.splitlines()
                 if line.strip().startswith('LOAD ')]
    if not alignment or min(alignment) < 16384:
        raise ValueError(f'Incompatible load alignment {alignment}')
    symbols = read_elf(tool, '--dyn-syms', '-W', path)
    exported = set(re.findall(r'\bGLOBAL\s+DEFAULT\s+\d+\s+(facex_\w+)\s*$', symbols, re.M))
    declared = set(re.findall(r'\b(facex_\w+)\s*\(', re.sub(r'/\*.*?\*/', '', Path(header).read_text(), flags=re.S)))
    if not exported or exported != declared:
        raise ValueError(f'Missing or unexpected symbols {declared ^ exported}')
    print(f'Android ELF bytes={Path(path).stat().st_size} exports={len(exported)} '
          f'load_alignments={alignment} needed={dependencies}')


def compare(reference, candidate):
    vectors = []
    for file in (reference, candidate):
        raw = Path(file).read_bytes()
        if len(raw) != 8 * 512 * 4:
            raise ValueError(f'Unexpected embedding bytes in {file}: {len(raw)}')
        rows = list(struct.iter_unpack('<512f', raw))
        if len(set(rows)) != len(rows) or not all(math.isfinite(x) for row in rows for x in row):
            raise ValueError('Found duplicate or nonfinite embeddings')
        vectors.append(rows)
    abs_error = max(abs(x - y) for a, b in zip(*vectors) for x, y in zip(a, b))
    cosines = [sum(x*y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))
               for a, b in zip(*vectors)]
    print(f'8 crops, 4096 components, max_abs_error={abs_error:.9g} min_cosine={min(cosines):.10f}')
    if abs_error > 0.002 or min(cosines) < 0.99999:
        raise ValueError('Android embeddings exceed FP32 tolerances')


if __name__ == '__main__':
    check_elf(*sys.argv[1:4])
    compare(*sys.argv[4:6])
