"""Model-input converters derived from the canonical SelfBench 3D query."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from selfbench.io import read_jsonl, slug, write_json, write_jsonl
from selfbench.ply import inspect_ply, rewrite_vertex_colors
from selfbench.query_contract import file_sha256, read_index_npz, read_query_record


CONVERTER_SCHEMA = "selfbench-colored-pointcloud-v1"
ROLE_COLORS: dict[str, tuple[int, int, int]] = {
    "A": (255, 64, 64),
    "B": (64, 128, 255),
    "C": (64, 220, 120),
    "D": (255, 196, 64),
    "E": (192, 96, 255),
    "O": (255, 255, 255),
}


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _fallback_color(role: str) -> tuple[int, int, int]:
    digest = file_sha256_bytes(role.encode("utf-8"))
    raw = bytes.fromhex(digest)
    return tuple(64 + value % 192 for value in raw[:3])  # type: ignore[return-value]


def file_sha256_bytes(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def convert_query_to_colored_ply(query_path: Path, output_dir: Path) -> dict[str, Any]:
    query_path = query_path.resolve()
    query = read_query_record(query_path)
    source_map = _resolve(query_path.parent, str(query["map_path"]))
    source_info = inspect_ply(source_map)
    if source_info["point_count"] != query["point_count"]:
        raise ValueError("query point_count does not match PLY vertex count")

    membership: dict[int, list[str]] = {}
    role_rows: dict[str, dict[str, Any]] = {}
    for role in sorted(query["queries"]):
        item = query["queries"][role]
        index_value = item.get("point_index_path")
        indices: list[int] = []
        if index_value:
            index_path = _resolve(query_path.parent, str(index_value))
            indices = read_index_npz(index_path)
            for index in indices:
                membership.setdefault(index, []).append(role)
        color = ROLE_COLORS.get(role, _fallback_color(role))
        role_rows[role] = {
            "color_rgb": list(color),
            "entity_id": item.get("entity_id"),
            "observer_id": item.get("observer_id"),
            "point_count": len(indices),
            "coordinate": item.get("coordinate"),
            "forward_vector": item.get("forward_vector"),
            "up_vector": item.get("up_vector"),
        }

    # Alphabetically later roles have deterministic priority at overlap points.
    colors_by_index = {
        index: ROLE_COLORS.get(roles[-1], _fallback_color(roles[-1]))
        for index, roles in membership.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    colored_path = output_dir / "scene.colored.ply"
    output_info = rewrite_vertex_colors(source_map, colored_path, colors_by_index)
    overlaps = {str(index): roles for index, roles in membership.items() if len(roles) > 1}
    manifest = {
        "schema_version": CONVERTER_SCHEMA,
        "converter": {
            "name": "special-color-pointcloud",
            "version": 1,
            "overlap_policy": "alphabetically-later-role-wins",
        },
        "qa_id": query.get("qa_id"),
        "scene_id": query.get("scene_id"),
        "question": query.get("question"),
        "options": query.get("options"),
        "coordinate_frame": query["coordinate_frame"],
        "point_order_id": query["point_order_id"],
        "point_count": query["point_count"],
        "source": {
            "query_path": str(query_path),
            "query_digest": file_sha256(query_path),
            "map_path": str(source_map),
            "map_digest": query["map_digest"],
            "map_format": source_info["format"],
        },
        "model_input": {
            "colored_map_path": str(colored_path.resolve()),
            "colored_map_digest": file_sha256(colored_path),
            "format": output_info["format"],
        },
        "roles": role_rows,
        "colored_point_count": len(colors_by_index),
        "overlap_point_count": len(overlaps),
        "overlap_examples": dict(list(overlaps.items())[:20]),
    }
    write_json(output_dir / "conversion.json", manifest)
    return manifest


def convert_questions(
    questions_path: Path,
    output_root: Path,
    *,
    limit: int | None = None,
    qa_ids: set[str] | None = None,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    rows = read_jsonl(questions_path)
    if qa_ids:
        rows = [row for row in rows if row.get("qa_id") in qa_ids]
        missing = qa_ids.difference(str(row.get("qa_id")) for row in rows)
        if missing:
            raise ValueError(f"unknown qa_id(s): {sorted(missing)}")
    if limit is not None:
        rows = rows[:limit]
    output_root.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows:
        qa_id = str(row["qa_id"])
        query_path = _resolve(questions_path.parent, str(row["pointcloud_input"]["query_path"]))
        result = convert_query_to_colored_ply(query_path, output_root / slug(qa_id))
        result["question_type_id"] = row.get("question_type_id")
        result["question_type"] = row.get("question_type")
        result["subbench"] = row.get("subbench")
        results.append(result)
    write_jsonl(output_root / "index.jsonl", results)
    summary = {
        "schema_version": CONVERTER_SCHEMA,
        "questions_path": str(questions_path.resolve()),
        "converted_count": len(results),
        "scene_count": len({row["scene_id"] for row in results}),
        "by_subbench": dict(
            sorted(Counter(str(row.get("subbench") or "unknown") for row in results).items())
        ),
        "by_question_type_id": dict(
            sorted(Counter(str(row.get("question_type_id") or "unknown") for row in results).items())
        ),
        "output_root": str(output_root.resolve()),
    }
    write_json(output_root / "summary.json", summary)
    return summary
