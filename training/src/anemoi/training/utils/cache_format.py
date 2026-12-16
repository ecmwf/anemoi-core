# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""File format and file layout of the records in the dataset cache.

The dataset cache and the cache server both use this module. It imports only numpy and numcodecs.
Thus, the server process starts quickly.
"""

import hashlib
import io
import json
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numcodecs import Blosc

# Records are read and written inside dataloader workers. lz4 decodes ~2x and encodes ~3-8x faster
# than zstd there, for a similar compression ratio.
_BLOSC = Blosc(cname="lz4", clevel=5, shuffle=Blosc.BITSHUFFLE)

# An array is compressed in frames of this size. In a forked dataloader worker, numcodecs uses one
# blosc thread for each call, but it releases the GIL. Thus, threads that compress or decompress
# different frames run in parallel.
_FRAME_BYTES = 4 * 2**20

# Number of threads in each process that compress and decompress the frames of a record.
_THREADS = 4
_pool: ThreadPoolExecutor | None = None


def _forget_pool() -> None:
    # the threads of the parent process are not in the fork
    global _pool
    _pool = None


os.register_at_fork(after_in_child=_forget_pool)


def _map(func: Callable, *iterables: Iterable) -> list:
    """Return ``list(map(func, *iterables))``, with the calls in parallel if there are threads."""
    global _pool
    if _THREADS == 1:
        return list(map(func, *iterables))
    if _pool is None:
        _pool = ThreadPoolExecutor(_THREADS, thread_name_prefix="cache-blosc")
    return list(_pool.map(func, *iterables))


FULL_GRID = "all"


def entries_path(cache_path: Path, dataset_id: str) -> Path:
    """Return the directory of the records of one dataset."""
    return Path(cache_path) / hashlib.sha256(dataset_id.encode()).hexdigest()[:20] / "entries"


def record_path(entries: Path, sequence: int, position: int, grid_id: str = FULL_GRID) -> Path:
    """Return the file of one record."""
    return Path(entries) / grid_id / str(sequence) / f"{position}.npy.blosc"


# The first bytes of a record that holds several named arrays. A record of one array starts with
# the .npy magic string (0x93 "NUMPY"), so the two kinds of records do not have the same start.
_FIELDS_MAGIC = b"\x93FIELDS\x01"


def _encode_array(value: np.ndarray) -> bytes:
    """Return the bytes of one array.

    The bytes are an uncompressed .npy header, the number of elements in each
    frame (uint64), the number of frames (uint32), the size of each compressed frame (uint64), and
    the compressed frames.
    """
    value = np.ascontiguousarray(value)
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, np.lib.format.header_data_from_array_1_0(value))
    flat = value.reshape(-1)
    frame_items = max(1, _FRAME_BYTES // max(1, value.itemsize))
    frames = _map(_BLOSC.encode, [flat[start : start + frame_items] for start in range(0, flat.size, frame_items)])
    sizes = np.array([len(frame) for frame in frames], dtype="<u8")
    return b"".join(
        [
            header.getvalue(),
            frame_items.to_bytes(8, "little"),
            len(frames).to_bytes(4, "little"),
            sizes.tobytes(),
            *frames,
        ],
    )


def _decode_array(view: memoryview) -> np.ndarray:
    """Decode the output of _encode_array."""
    # a version 1.0 .npy header: 6-byte magic string, 2-byte version, 2-byte header length
    header_end = 10 + int.from_bytes(view[8:10], "little")
    source = io.BytesIO(view[:header_end])
    np.lib.format.read_magic(source)
    shape, _, dtype = np.lib.format.read_array_header_1_0(source)  # _encode_array writes C order
    value = np.empty(shape, dtype=dtype)
    flat = value.reshape(-1)
    frame_items = int.from_bytes(view[header_end : header_end + 8], "little")
    count = int.from_bytes(view[header_end + 8 : header_end + 12], "little")
    sizes_end = header_end + 12 + 8 * count
    sizes = np.frombuffer(view[header_end + 12 : sizes_end], dtype="<u8")
    offsets = [sizes_end, *(sizes_end + np.cumsum(sizes, dtype=np.int64)).tolist()]

    def decode_frame(index: int) -> None:
        frame = view[offsets[index] : offsets[index + 1]]
        _BLOSC.decode(frame, out=flat[index * frame_items : (index + 1) * frame_items])

    _map(decode_frame, range(count))
    return value


def encode(value: np.ndarray | dict[str, np.ndarray]) -> bytes:
    """Return the bytes of a record: one array, or a dict of named arrays.

    Each array of a dict is compressed by itself. Thus, the values of one field are next to each
    other, and arrays of different dtypes (for example data and coordinates) compress well.
    """
    if not isinstance(value, dict):
        return _encode_array(value)
    payloads = [_encode_array(array) for array in value.values()]
    header = json.dumps({"names": list(value), "sizes": [len(payload) for payload in payloads]}).encode()
    return b"".join([_FIELDS_MAGIC, len(header).to_bytes(4, "little"), header, *payloads])


def decode(data: bytes | memoryview) -> np.ndarray | dict[str, np.ndarray]:
    """Decode the output of encode."""
    view = memoryview(data)
    if view[: len(_FIELDS_MAGIC)] != _FIELDS_MAGIC:
        return _decode_array(view)
    start = len(_FIELDS_MAGIC) + 4
    header_end = start + int.from_bytes(view[start - 4 : start], "little")
    header = json.loads(bytes(view[start:header_end]))
    fields, offset = {}, header_end
    for name, size in zip(header["names"], header["sizes"], strict=True):
        fields[name] = _decode_array(view[offset : offset + size])
        offset += size
    return fields


def read_payload(path: Path) -> bytes | None:
    """Return the compressed bytes of a record, or None if the record is not in the cache."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
