"""Minimal safetensors reader/writer.

The format is: 8-byte little-endian header length, a JSON header mapping each
tensor name to {dtype, shape, data_offsets}, then the raw tensor bytes. Reading
only the header gives us every tensor's byte range without touching the
weights, which is what makes per-layer loading possible.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

_NP = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U8": np.uint8, "BOOL": np.bool_,
}
_ST = {np.dtype(v): k for k, v in _NP.items() if k != "BF16"}
_READ_CHUNK = 1 << 30  # macOS refuses single reads >= 2 GiB


@dataclass(frozen=True)
class TensorRef:
    name: str
    path: str
    dtype: str
    shape: tuple
    offset: int  # absolute byte offset in the file
    nbytes: int

    @property
    def np_dtype(self):
        return np.dtype(_NP[self.dtype])

    @property
    def row_bytes(self):
        return self.nbytes // self.shape[0] if self.shape and self.shape[0] else self.nbytes


def read_header(path):
    """Return ({name: TensorRef}, metadata) reading only the header."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    meta = hdr.pop("__metadata__", None) or {}
    base = 8 + n
    refs = {}
    for name, v in hdr.items():
        a, b = v["data_offsets"]
        refs[name] = TensorRef(name, str(path), v["dtype"], tuple(v["shape"]), base + a, b - a)
    return refs, meta


def read_raw(ref, rows=None, nocache=False):
    """Read a tensor (or a contiguous slice of its rows) in its stored dtype.

    `nocache=True` sets F_NOCACHE so the read bypasses the OS page cache —
    otherwise a "swapped out" layer is still sitting in RAM as file cache and
    the benchmark flatters itself.
    """
    shape, offset, nbytes = ref.shape, ref.offset, ref.nbytes
    if rows is not None:
        a, b, _ = rows.indices(shape[0])
        offset += a * ref.row_bytes
        nbytes = (b - a) * ref.row_bytes
        shape = (b - a,) + shape[1:]
    out = np.empty(shape, dtype=ref.np_dtype)
    mv = memoryview(out).cast("B") if nbytes else None
    with open(ref.path, "rb", buffering=0) as f:
        if nocache and fcntl is not None and hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        f.seek(offset)
        pos = 0
        while pos < nbytes:
            got = f.readinto(mv[pos:pos + _READ_CHUNK])
            if not got:
                raise IOError(f"short read on {ref.name} in {ref.path}")
            pos += got
    return out


def gather_rows(ref, ids):
    """Read only the given rows via mmap (used for the embedding table)."""
    mm = np.memmap(ref.path, dtype=ref.np_dtype, mode="r", offset=ref.offset, shape=ref.shape)
    out = np.asarray(mm[np.asarray(ids)])
    del mm
    return out


def to_float(arr, st_dtype, out_dtype):
    """Stored array -> float array. BF16 is stored as raw uint16."""
    if st_dtype == "BF16":
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(out_dtype, copy=False)


def write_safetensors(path, tensors, metadata=None):
    """Write a safetensors file.

    `tensors` is a dict name -> ndarray, or a list of
    (name, dtype_str, shape, producer) where producer() returns the ndarray —
    the list form streams, so only one tensor is in memory at a time.
    """
    if isinstance(tensors, dict):
        specs = [(k, _ST[v.dtype], v.shape, (lambda v=v: v)) for k, v in tensors.items()]
    else:
        specs = list(tensors)
    hdr, off = {}, 0
    for name, dt, shape, _ in specs:
        n = int(np.prod(shape, dtype=np.int64)) * np.dtype(_NP[dt]).itemsize
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    if metadata:
        hdr["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    blob = json.dumps(hdr, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for name, dt, shape, fn in specs:
            arr = np.ascontiguousarray(fn())
            if arr.dtype != np.dtype(_NP[dt]) or tuple(arr.shape) != tuple(shape):
                raise ValueError(f"{name}: producer returned {arr.dtype}{arr.shape}, expected {dt}{tuple(shape)}")
            f.write(memoryview(arr).cast("B"))
