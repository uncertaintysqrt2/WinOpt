"""Read GGUF files: header metadata and the tensor table.

Only the start of the file is read (metadata + tensor list); weights are never
loaded. Tensor byte sizes come from the tensor data offsets, so the sizes are
exact even for quantization types this file does not know about.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List

# GGUF metadata value types (from the GGUF spec used by llama.cpp)
_SCALARS = {
    0: ("<B", 1),   # uint8
    1: ("<b", 1),   # int8
    2: ("<H", 2),   # uint16
    3: ("<h", 2),   # int16
    4: ("<I", 4),   # uint32
    5: ("<i", 4),   # int32
    6: ("<f", 4),   # float32
    7: ("<?", 1),   # bool
    10: ("<Q", 8),  # uint64
    11: ("<q", 8),  # int64
    12: ("<d", 8),  # float64
}
_STRING = 8
_ARRAY = 9

# Long arrays (token lists, merges) are not kept, only their length.
MAX_ARRAY_KEEP = 4096

# ggml tensor type ids -> names (ggml.h). Unknown ids are shown as TYPE_<n>.
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
    35: "TQ2_0", 39: "MXFP4",
}

# general.file_type (llama_ftype in llama.h) -> label
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0",
    38: "MXFP4_MOE",
}


@dataclass
class TensorInfo:
    name: str
    shape: List[int]
    type_id: int
    offset: int
    nbytes: int = 0

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.type_id, f"TYPE_{self.type_id}")

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass
class GGUFFile:
    path: Path
    version: int
    metadata: Dict[str, Any]
    tensors: List[TensorInfo] = field(default_factory=list)
    data_offset: int = 0
    file_size: int = 0

    def get(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)

    @property
    def arch(self) -> str:
        return str(self.metadata.get("general.architecture", "llama"))

    def arch_key(self, key: str, default: Any = None) -> Any:
        """Read '<architecture>.<key>' (e.g. qwen3moe.block_count)."""
        return self.metadata.get(f"{self.arch}.{key}", default)


class _Reader:
    def __init__(self, f: BinaryIO):
        self.f = f

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("unexpected end of file while reading GGUF header")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 50_000_000:
            raise ValueError("corrupt GGUF string length")
        return self.read(n).decode("utf-8", errors="replace")

    def skip_string(self) -> None:
        n = self.u64()
        self.f.seek(n, 1)

    def value(self, vtype: int) -> Any:
        if vtype in _SCALARS:
            fmt, size = _SCALARS[vtype]
            return struct.unpack(fmt, self.read(size))[0]
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            etype = self.u32()
            count = self.u64()
            if count <= MAX_ARRAY_KEEP:
                return [self.value(etype) for _ in range(count)]
            # Too long to keep: skip it but remember the length.
            if etype in _SCALARS:
                self.f.seek(_SCALARS[etype][1] * count, 1)
            elif etype == _STRING:
                for _ in range(count):
                    self.skip_string()
            else:
                for _ in range(count):
                    self.value(etype)
            return ArrayLen(count)
        raise ValueError(f"unknown GGUF value type {vtype}")


class ArrayLen(int):
    """Stands in for a long array that was skipped; behaves like its length."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<array len={int(self)}>"


def read_gguf(path: str | Path) -> GGUFFile:
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as raw:
        f = _Reader(raw)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = f.u32()
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        n_tensors = f.u64()
        n_kv = f.u64()
        if n_tensors > 2_000_000 or n_kv > 2_000_000:
            raise ValueError(f"{path} has an implausible GGUF header (tensors={n_tensors}, keys={n_kv})")
        meta: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = f.string()
            vtype = f.u32()
            meta[key] = f.value(vtype)
        tensors: List[TensorInfo] = []
        for _ in range(n_tensors):
            name = f.string()
            n_dims = f.u32()
            shape = [f.u64() for _ in range(n_dims)]
            ttype = f.u32()
            off = f.u64()
            tensors.append(TensorInfo(name, shape, ttype, off))
        pos = raw.tell()
    align = int(meta.get("general.alignment", 32) or 32)
    data_offset = (pos + align - 1) // align * align
    # Exact sizes from the gaps between offsets.
    order = sorted(range(len(tensors)), key=lambda i: tensors[i].offset)
    data_len = size - data_offset
    for j, i in enumerate(order):
        end = tensors[order[j + 1]].offset if j + 1 < len(order) else data_len
        tensors[i].nbytes = max(0, end - tensors[i].offset)
    return GGUFFile(path, version, meta, tensors, data_offset, size)



def read_gguf_all_parts(path: str | Path):
    """Read a GGUF, including later parts of a split file if they exist.

    Offsets and tensor sizes stay per-part (already computed by read_gguf).
    file_size is the sum of every part that was found.
    """
    from .config import split_parts
    path = Path(path)
    parts = split_parts(path)
    first = parts[0]
    g = read_gguf(first)
    if len(parts) == 1:
        return g, parts
    for extra in parts[1:]:
        try:
            g2 = read_gguf(extra)
        except (OSError, ValueError):
            continue
        g.tensors.extend(g2.tensors)
    g.file_size = sum(p.stat().st_size for p in parts if p.is_file())
    g.path = first
    return g, parts


def write_gguf(path: str | Path, metadata: Dict[str, Any], tensors: List[tuple]) -> None:
    """Write a GGUF header for tests.

    tensors: list of (name, shape, type_id, nbytes). No weight data is written:
    the offsets leave room for it, and a tiny end-marker tensor is added so
    every real tensor's size is still exact. This lets tests describe 20 GB
    models in a file of a few kilobytes.
    """
    tensors = list(tensors) + [("_end_marker", [1], 0, 32)]
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def v(val: Any) -> bytes:
        if isinstance(val, bool):
            return struct.pack("<I", 7) + struct.pack("<?", val)
        if isinstance(val, int):
            return struct.pack("<I", 4) + struct.pack("<I", val)
        if isinstance(val, float):
            return struct.pack("<I", 6) + struct.pack("<f", val)
        if isinstance(val, str):
            return struct.pack("<I", 8) + s(val)
        if isinstance(val, list):
            if val and isinstance(val[0], str):
                body = b"".join(s(x) for x in val)
                return struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(val)) + body
            body = b"".join(struct.pack("<i", x) for x in val)
            return struct.pack("<I", 9) + struct.pack("<I", 5) + struct.pack("<Q", len(val)) + body
        raise TypeError(type(val))

    out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(metadata)))
    for k, val in metadata.items():
        out += s(k) + v(val)
    off = 0
    offsets = []
    for name, shape, ttype, nbytes in tensors:
        out += s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        out += struct.pack("<I", ttype) + struct.pack("<Q", off)
        offsets.append(off)
        off += (nbytes + 31) // 32 * 32
    pad = (-len(out)) % 32
    out += b"\0" * pad
    out += b"\0" * 32  # data of the end marker only
    Path(path).write_bytes(bytes(out))
