"""Canonical, model-independent 3D query assets for SelfBench.

The production pipeline deliberately keeps this module dependency-free.  It writes
the tiny subset of NumPy's NPZ/NPY format that SelfBench needs (one int64 vector),
so manifest and validation work do not require importing a GPU model environment.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import struct
import zipfile
from pathlib import Path
from typing import Any, Iterable

from selfbench.io import write_json


SCHEMA_VERSION = "selfbench-query-v1"
INDEX_MEMBER = "indices.npy"


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _npy_int64(indices: list[int]) -> bytes:
    header = repr({"descr": "<i8", "fortran_order": False, "shape": (len(indices),)})
    prefix_size = 10
    padding = (16 - ((prefix_size + len(header) + 1) % 16)) % 16
    header_bytes = (header + (" " * padding) + "\n").encode("latin1")
    return (
        b"\x93NUMPY"
        + bytes((1, 0))
        + struct.pack("<H", len(header_bytes))
        + header_bytes
        + b"".join(struct.pack("<q", value) for value in indices)
    )


def write_index_npz(path: Path, indices: Iterable[int]) -> None:
    values = [int(value) for value in indices]
    if any(value < 0 for value in values):
        raise ValueError("point indices must be non-negative")
    if len(values) != len(set(values)):
        raise ValueError("point indices must be unique")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(INDEX_MEMBER, _npy_int64(values))


def read_index_npz(path: Path) -> list[int]:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            names = archive.namelist()
            if names != [INDEX_MEMBER]:
                raise ValueError(f"expected only {INDEX_MEMBER}, found {names}")
            payload = archive.read(INDEX_MEMBER)
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        raise ValueError(f"invalid point-index NPZ: {path}") from exc
    handle = io.BytesIO(payload)
    if handle.read(6) != b"\x93NUMPY" or handle.read(2) != bytes((1, 0)):
        raise ValueError(f"{path}: indices must use NPY v1.0")
    header_size_bytes = handle.read(2)
    if len(header_size_bytes) != 2:
        raise ValueError(f"{path}: truncated NPY header")
    header_size = struct.unpack("<H", header_size_bytes)[0]
    try:
        header = ast.literal_eval(handle.read(header_size).decode("latin1").strip())
    except (SyntaxError, ValueError, UnicodeError) as exc:
        raise ValueError(f"{path}: invalid NPY header") from exc
    if header.get("descr") != "<i8" or header.get("fortran_order") is not False:
        raise ValueError(f"{path}: indices must be little-endian int64 C-order")
    shape = header.get("shape")
    if not isinstance(shape, tuple) or len(shape) != 1 or not isinstance(shape[0], int):
        raise ValueError(f"{path}: indices must be a one-dimensional array")
    raw = handle.read()
    expected = shape[0] * 8
    if len(raw) != expected:
        raise ValueError(f"{path}: expected {expected} data bytes, found {len(raw)}")
    return [item[0] for item in struct.iter_unpack("<q", raw)]


def validate_index_npz(path: Path, point_count: int | None = None) -> list[int]:
    indices = read_index_npz(path)
    if not indices:
        raise ValueError(f"{path}: point query must not be empty")
    if any(value < 0 for value in indices):
        raise ValueError(f"{path}: point indices must be non-negative")
    if len(indices) != len(set(indices)):
        raise ValueError(f"{path}: point indices must be unique")
    if point_count is not None and any(value >= point_count for value in indices):
        raise ValueError(f"{path}: point index is outside map point count {point_count}")
    return indices


def _vector(value: Any, field: str, *, non_zero: bool = True) -> list[float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{field} must contain three numbers")
    result = [float(item) for item in value]
    if non_zero and sum(item * item for item in result) <= 1e-12:
        raise ValueError(f"{field} must be non-zero")
    return result


def validate_query_record(record: dict[str, Any], base_dir: Path) -> None:
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"query schema_version must be {SCHEMA_VERSION}")
    map_path = Path(str(record.get("map_path", "")))
    if not map_path.is_absolute():
        map_path = (base_dir / map_path).resolve()
    if not map_path.is_file():
        raise ValueError(f"query map does not exist: {map_path}")
    if record.get("map_digest") != file_sha256(map_path):
        raise ValueError("query map_digest does not match map_path")
    if not str(record.get("point_order_id", "")).strip():
        raise ValueError("query point_order_id is required")
    if not str(record.get("coordinate_frame", "")).strip():
        raise ValueError("query coordinate_frame is required")
    point_count = record.get("point_count")
    if isinstance(point_count, bool) or not isinstance(point_count, int) or point_count < 1:
        raise ValueError("query point_count must be a positive integer")
    queries = record.get("queries")
    if not isinstance(queries, dict) or not queries:
        raise ValueError("query roles are required")
    for role, item in queries.items():
        if not isinstance(role, str) or not role.strip() or not isinstance(item, dict):
            raise ValueError("query roles must map non-empty names to objects")
        index_path = item.get("point_index_path")
        coordinate = item.get("coordinate")
        if not index_path and coordinate is None:
            raise ValueError(f"query role {role} needs point_index_path or coordinate")
        if index_path:
            candidate = Path(str(index_path))
            if not candidate.is_absolute():
                candidate = (base_dir / candidate).resolve()
            validate_index_npz(candidate, point_count)
        if coordinate is not None:
            _vector(coordinate, f"queries.{role}.coordinate", non_zero=False)
        if role == "O":
            _vector(item.get("forward_vector"), "queries.O.forward_vector")
            _vector(item.get("up_vector"), "queries.O.up_vector")


def write_query_record(path: Path, record: dict[str, Any]) -> None:
    validate_query_record(record, path.parent)
    write_json(path, record)


def read_query_record(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: query root must be an object")
    validate_query_record(value, path.parent)
    return value
