"""Small dependency-free PLY inspection and color rewriting helpers."""

from __future__ import annotations

import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_SCALAR_TYPES = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}


@dataclass(frozen=True)
class PlyHeader:
    raw: bytes
    format: str
    point_count: int
    properties: tuple[tuple[str, str], ...]


def _read_header(handle: Any, path: Path, max_header_bytes: int) -> PlyHeader:
    raw_lines: list[bytes] = []
    lines: list[str] = []
    consumed = 0
    while consumed < max_header_bytes:
        raw = handle.readline()
        if not raw:
            break
        consumed += len(raw)
        raw_lines.append(raw)
        try:
            line = raw.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: non-ASCII data before end_header") from exc
        lines.append(line)
        if line == "end_header":
            break
    if not lines or lines[0] != "ply" or lines[-1] != "end_header":
        raise ValueError(f"{path}: invalid or truncated PLY header")
    format_rows = [line for line in lines if line.startswith("format ")]
    vertex_rows = [line for line in lines if line.startswith("element vertex ")]
    if len(format_rows) != 1 or len(vertex_rows) != 1:
        raise ValueError(f"{path}: PLY requires one format and one vertex element")
    try:
        point_count = int(vertex_rows[0].split()[2])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"{path}: invalid vertex count") from exc
    if point_count < 1:
        raise ValueError(f"{path}: PLY contains no vertices")

    properties: list[tuple[str, str]] = []
    in_vertices = False
    for line in lines:
        if line.startswith("element "):
            in_vertices = line.startswith("element vertex ")
            continue
        if in_vertices and line.startswith("property "):
            parts = line.split()
            if len(parts) != 3 or parts[1] == "list":
                raise ValueError(f"{path}: vertex list properties are unsupported")
            if parts[1] not in _SCALAR_TYPES:
                raise ValueError(f"{path}: unsupported PLY scalar type {parts[1]}")
            properties.append((parts[1], parts[2]))
    return PlyHeader(
        raw=b"".join(raw_lines),
        format=format_rows[0].split()[1],
        point_count=point_count,
        properties=tuple(properties),
    )


def inspect_ply(path: Path, max_header_bytes: int = 1024 * 1024) -> dict[str, Any]:
    with path.open("rb") as handle:
        header = _read_header(handle, path, max_header_bytes)
    return {
        "path": str(path.resolve()),
        "format": header.format,
        "point_count": header.point_count,
        "properties": [f"{kind} {name}" for kind, name in header.properties],
        "header_bytes": len(header.raw),
        "file_bytes": path.stat().st_size,
    }


def rewrite_vertex_colors(
    source: Path,
    destination: Path,
    colors_by_index: dict[int, tuple[int, int, int]],
) -> dict[str, Any]:
    """Copy a PLY while replacing RGB for selected vertex indices.

    Vertex order, all non-RGB properties, the header, and any trailing elements are
    preserved byte-for-byte. The current production path supports ASCII and binary
    little/big-endian PLY files with scalar vertex properties.
    """

    if source.resolve() == destination.resolve():
        raise ValueError("derived colored PLY must not overwrite its source")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_handle = tempfile.NamedTemporaryFile(
        mode="w+b", dir=destination.parent, prefix=f".{destination.name}.", delete=False
    )
    tmp = Path(tmp_handle.name)
    try:
        with source.open("rb") as src, tmp_handle as dst:
            header = _read_header(src, source, 1024 * 1024)
            names = [name for _, name in header.properties]
            missing = {"red", "green", "blue"}.difference(names)
            if missing:
                raise ValueError(f"{source}: PLY lacks RGB properties: {sorted(missing)}")
            invalid = [index for index in colors_by_index if index < 0 or index >= header.point_count]
            if invalid:
                raise ValueError(f"{source}: color index outside point count: {invalid[0]}")
            for color in colors_by_index.values():
                if len(color) != 3 or any(value < 0 or value > 255 for value in color):
                    raise ValueError(f"invalid RGB color {color}")

            dst.write(header.raw)
            rgb_positions = tuple(names.index(name) for name in ("red", "green", "blue"))
            if header.format == "ascii":
                for index in range(header.point_count):
                    raw = src.readline()
                    if not raw:
                        raise ValueError(f"{source}: truncated ASCII vertex data")
                    if index in colors_by_index:
                        values = raw.decode("ascii").split()
                        if len(values) != len(header.properties):
                            raise ValueError(f"{source}: malformed ASCII vertex {index}")
                        for position, value in zip(rgb_positions, colors_by_index[index]):
                            values[position] = str(value)
                        raw = (" ".join(values) + "\n").encode("ascii")
                    dst.write(raw)
            elif header.format in {"binary_little_endian", "binary_big_endian"}:
                endian = "<" if header.format == "binary_little_endian" else ">"
                row_struct = struct.Struct(endian + "".join(_SCALAR_TYPES[kind][0] for kind, _ in header.properties))
                for index in range(header.point_count):
                    raw = src.read(row_struct.size)
                    if len(raw) != row_struct.size:
                        raise ValueError(f"{source}: truncated binary vertex data")
                    if index in colors_by_index:
                        values = list(row_struct.unpack(raw))
                        for position, value in zip(rgb_positions, colors_by_index[index]):
                            values[position] = value
                        raw = row_struct.pack(*values)
                    dst.write(raw)
            else:
                raise ValueError(f"{source}: unsupported PLY format {header.format}")
            while chunk := src.read(1024 * 1024):
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        tmp.replace(destination)
    finally:
        if tmp.exists():
            tmp.unlink()
    return inspect_ply(destination)
