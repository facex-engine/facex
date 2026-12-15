"""Build a research artifact with specialized EdgeFace projection loops."""

import argparse
import hashlib
from pathlib import Path

# Shapes observed at function 31 during a complete XS inference.
SHAPES = [
    (784, 32, 19), (784, 19, 128), (784, 128, 19), (784, 19, 32),
    (196, 64, 38), (196, 38, 256), (196, 256, 38), (196, 38, 64), (196, 38, 192),
    (49, 100, 60), (49, 60, 400), (49, 400, 60), (49, 60, 100), (49, 60, 300),
    (9, 192, 115), (9, 115, 768), (9, 768, 115), (9, 115, 192), (9, 115, 576),
]
BASELINE_SHA = "710a230c96a2b9fbe357a66b505046e513f5dab502fa5dbac5a821876f52b4bc"
IMPORTED_FUNCTIONS = 12
KERNEL = 31 - IMPORTED_FUNCTIONS


def leb(value, signed=False):
    result = bytearray()
    while value >= (64 if signed else 128):
        result.append(128 | (value & 127))
        value >>= 7
    result.append(value)
    return result


def read_uint(data, offset):
    value = 0
    shift = 0
    while True:
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
        shift += 7


def sized(data):
    return leb(len(data)) + data


# These builders keep byte immediates and memory alignment explicit. All
# arithmetic for one dot product stays in original K order, with separately
# rounded SIMD multiplication and addition.
def get(index):
    return b"\x20" + leb(index)


def put(index):
    return b"\x21" + leb(index)


def tee(index):
    return b"\x22" + leb(index)


def constant(value):
    return b"\x41" + leb(value, signed=True)


def simd(opcode):
    return b"\xfd" + leb(opcode)


def memory(opcode, offset):
    return simd(opcode) + leb(2) + leb(offset)


ADD = b"\x6a"
END = b"\x0b"
LOOP = b"\x03\x40"
IF = b"\x04\x40"
REPEAT_IF_LESS = b"\x49\x0d\x00"
ZERO = simd(12) + bytes(16)
PRODUCT_THEN_SUM = simd(230) + simd(228)

# Parameters 0..5 are A, packed B, C, M, K and N.
A_ROWS, C_ROWS, B_PANEL, C_PANEL, A_VALUE, B_VALUE, A_END = range(6, 13)
FIRST_SUM, SCALE, B_LOW, B_HIGH = 13, 21, 22, 23


def advance(local, count):
    return get(local) + constant(count) + ADD + put(local)


def panel(inner, stride, columns):
    code = bytearray()
    halves = (columns + 3) // 4
    for index in range(FIRST_SUM, FIRST_SUM + 8):
        code += ZERO + put(index)
    code += get(A_ROWS) + put(A_VALUE) + get(B_PANEL) + put(B_VALUE)
    code += get(A_ROWS) + constant(inner * 4) + ADD + put(A_END)
    code += LOOP
    for half in range(halves):
        code += get(B_VALUE) + memory(0, half * 16) + put(B_LOW + half)
    for row in range(4):
        code += get(A_VALUE) + memory(9, row * inner * 4) + put(SCALE)
        for half in range(halves):
            acc = FIRST_SUM + row * 2 + half
            code += get(acc) + get(SCALE) + get(B_LOW + half) + PRODUCT_THEN_SUM + put(acc)
    code += advance(B_VALUE, 32)
    code += get(A_VALUE) + constant(4) + ADD + tee(A_VALUE) + get(A_END) + REPEAT_IF_LESS + END

    for row in range(4):
        for half in range(halves):
            lanes = min(4, columns - half * 4)
            offset = (row * stride + half * 4) * 4
            pair = get(C_PANEL) + get(FIRST_SUM + row * 2 + half)
            if lanes == 4:
                code += pair + memory(11, offset)
            else:
                for lane in range(lanes):
                    code += pair + memory(90, offset + lane * 4) + bytes([lane])
    return code


def specialized(rows, inner, columns):
    # Seven pointer locals and eleven SIMD locals for four independent rows.
    code = bytearray([2, 7, 0x7f, 11, 0x7b])
    code += get(0) + put(A_ROWS) + get(2) + put(C_ROWS) + LOOP
    if rows % 4:
        # The last tile overlaps an earlier tile by up to three rows. The
        # inputs are immutable, so these rows receive the same bits again.
        last_a = get(0) + constant((rows - 4) * inner * 4) + ADD
        last_c = get(2) + constant((rows - 4) * columns * 4) + ADD
        code += get(A_ROWS) + last_a + b"\x4b" + IF
        code += last_a + put(A_ROWS) + last_c + put(C_ROWS) + END
    code += get(1) + put(B_PANEL) + get(C_ROWS) + put(C_PANEL) + LOOP
    code += panel(inner, columns, 8) + advance(B_PANEL, inner * 32)
    code += get(C_PANEL) + constant(32) + ADD + tee(C_PANEL)
    code += get(C_ROWS) + constant((columns // 8) * 32) + ADD + REPEAT_IF_LESS + END
    if columns % 8:
        code += panel(inner, columns, columns % 8)
    code += advance(C_ROWS, 16 * columns)
    code += get(A_ROWS) + constant(16 * inner) + ADD + tee(A_ROWS)
    code += get(0) + constant(rows * inner * 4) + ADD + REPEAT_IF_LESS + END + END
    return code


def build(baseline):
    if hashlib.sha256(baseline).hexdigest() != BASELINE_SHA:
        raise ValueError("Unrecognized baseline WASM")
    sections = {}
    offset = 8
    while offset < len(baseline):
        tag = baseline[offset]
        length, start = read_uint(baseline, offset + 1)
        offset = start + length
        sections[tag] = baseline[start:offset]

    count, offset = read_uint(sections[3], 0)
    types = bytearray(sections[3][offset:])
    # All type indices fit into a single byte in this exact module.
    assert len(types) == count
    code = sections[10]
    entries, offset = read_uint(code, 0)
    bodies = []
    for _ in range(entries):
        length, start = read_uint(code, offset)
        offset = start + length
        bodies.append(code[start:offset])

    fallback = len(bodies) + IMPORTED_FUNCTIONS
    bodies.append(bodies[KERNEL])
    args = b"".join(get(i) for i in range(6))
    wrapper = bytearray([0])
    for rows, inner, columns in SHAPES:
        target = len(bodies) + IMPORTED_FUNCTIONS
        wrapper += get(4) + constant(inner) + b"\x46"
        wrapper += get(5) + constant(columns) + b"\x46\x71"
        wrapper += get(3) + constant(rows) + b"\x46\x71"
        wrapper += IF + args + b"\x10" + leb(target) + b"\x0f" + END
        bodies.append(specialized(rows, inner, columns))
    bodies[KERNEL] = wrapper + args + b"\x10" + leb(fallback) + END
    types.extend([types[KERNEL]] * (1 + len(SHAPES)))
    sections[3] = leb(len(types)) + types
    sections[10] = leb(len(bodies)) + b"".join(sized(body) for body in bodies)
    return baseline[:8] + b"".join(bytes([tag]) + sized(data) for tag, data in sections.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.baseline.resolve() == args.output.resolve():
        parser.error("Specify a separate output file")
    args.output.write_bytes(build(args.baseline.read_bytes()))
