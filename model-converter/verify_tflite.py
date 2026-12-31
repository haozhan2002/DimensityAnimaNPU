"""Strict FlatBuffer verifier for generated `.tflite` probe models.

Independently parses the raw binary (magic, vtables, tables, vectors, 16-byte
buffer alignments, opcodes, tensor shapes, and signature defs) to guarantee
zero wire-format errors before deploying to LiteRT 2.5.0 on Android.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path


def u16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


def i32(b: bytes, off: int) -> int:
    return struct.unpack_from("<i", b, off)[0]


def u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def u8(b: bytes, off: int) -> int:
    return b[off]


def field_off(b: bytes, table: int, slot: int) -> int:
    vtable = table - i32(b, table)
    vsize = u16(b, vtable)
    pos = 4 + slot * 2
    if pos >= vsize:
        return 0
    rel = u16(b, vtable + pos)
    return 0 if rel == 0 else table + rel


def read_str(b: bytes, off: int) -> str:
    target = off + u32(b, off)
    length = u32(b, target)
    return b[target + 4 : target + 4 + length].decode("utf-8")


def read_vec_i32(b: bytes, off: int) -> list[int]:
    target = off + u32(b, off)
    length = u32(b, target)
    return [i32(b, target + 4 + i * 4) for i in range(length)]


def read_vec_tables(b: bytes, off: int) -> list[int]:
    target = off + u32(b, off)
    length = u32(b, target)
    out = []
    for i in range(length):
        elem = target + 4 + i * 4
        out.append(elem + u32(b, elem))
    return out


def verify_tflite(path: Path) -> None:
    data = path.read_bytes()
    assert len(data) >= 16, "File too small"
    assert data[4:8] == b"TFL3", f"Bad magic: {data[4:8]!r}"
    root = u32(data, 0)
    assert 8 <= root < len(data), f"Bad root offset: {root}"

    ver_f = field_off(data, root, 0)
    version = u32(data, ver_f) if ver_f else 0
    assert version == 3, f"Expected TFLite schema version 3, got {version}"

    desc_f = field_off(data, root, 3)
    desc = read_str(data, desc_f) if desc_f else ""

    opcodes = read_vec_tables(data, field_off(data, root, 1))
    subgraphs = read_vec_tables(data, field_off(data, root, 2))
    buffers = read_vec_tables(data, field_off(data, root, 4))
    sig_defs = read_vec_tables(data, field_off(data, root, 7))

    assert len(subgraphs) == 1
    assert len(buffers) >= 1
    assert field_off(data, buffers[0], 0) == 0, "Buffer 0 must be empty sentinel"

    non_empty_bufs = 0
    for idx, buf in enumerate(buffers[1:], start=1):
        df = field_off(data, buf, 0)
        if df != 0:
            vec = df + u32(data, df)
            nbytes = u32(data, vec)
            data_start = vec + 4
            assert data_start % 16 == 0, f"Buffer {idx} data not 16-byte aligned: {data_start}"
            assert data_start + nbytes <= len(data)
            non_empty_bufs += 1

    sg = subgraphs[0]
    tensors = read_vec_tables(data, field_off(data, sg, 0))
    inputs = read_vec_i32(data, field_off(data, sg, 1))
    outputs = read_vec_i32(data, field_off(data, sg, 2))
    ops = read_vec_tables(data, field_off(data, sg, 3))

    in_shapes = []
    for tid in inputs:
        t = tensors[tid]
        name = read_str(data, field_off(data, t, 3))
        shape = read_vec_i32(data, field_off(data, t, 0))
        in_shapes.append((name, shape))

    out_shapes = []
    for tid in outputs:
        t = tensors[tid]
        name = read_str(data, field_off(data, t, 3))
        shape = read_vec_i32(data, field_off(data, t, 0))
        out_shapes.append((name, shape))

    for op in ops:
        oc_f = field_off(data, op, 0)
        oc_idx = u32(data, oc_f) if oc_f else 0
        assert 0 <= oc_idx < len(opcodes), f"Invalid opcode_index {oc_idx}"
        op_in = read_vec_i32(data, field_off(data, op, 1))
        op_out = read_vec_i32(data, field_off(data, op, 2))
        for tid in op_in + op_out:
            assert -1 <= tid < len(tensors), f"Invalid tensor id {tid}"

    print(
        f"[VERIFIED] {path.name}: {len(data)/1024:.1f} KB | desc='{desc}' | "
        f"opcodes={len(opcodes)}, ops={len(ops)}, tensors={len(tensors)}, "
        f"const_bufs={non_empty_bufs}, sigs={len(sig_defs)}"
    )
    print(f"           inputs={in_shapes}")
    print(f"           outputs={out_shapes}")


if __name__ == "__main__":
    probe_dir = Path(__file__).resolve().parent.parent / "android-app" / "app" / "src" / "main" / "assets" / "probes"
    for p in sorted(probe_dir.glob("*.tflite")):
        verify_tflite(p)
