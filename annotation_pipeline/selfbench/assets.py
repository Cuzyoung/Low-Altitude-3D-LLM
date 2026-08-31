"""Import the frozen 1.5K initial asset into a pipeline scene manifest."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from selfbench.io import read_jsonl, write_json, write_jsonl
from selfbench.models import QUESTION_TYPE_IDS


def _validate_asset_row(row: dict[str, Any]) -> None:
    scene_id = str(row.get("selfbench_scene_id", "")).strip()
    if not scene_id:
        raise ValueError("initial asset row is missing selfbench_scene_id")
    media = list(row.get("source_media_paths") or [])
    if not media:
        raise ValueError(f"{scene_id}: source_media_paths is empty")
    assignments = list(row.get("question_assignments") or [])
    if len(assignments) != 2:
        raise ValueError(f"{scene_id}: expected exactly two question assignments")
    slots = {int(item.get("question_slot", 0)) for item in assignments}
    if slots != {1, 2}:
        raise ValueError(f"{scene_id}: question slots must be 1 and 2")
    for assignment in assignments:
        type_id = str(assignment.get("question_type_id", ""))
        if type_id not in QUESTION_TYPE_IDS:
            raise ValueError(f"{scene_id}: unknown question type id {type_id}")
        if assignment.get("question_type") != QUESTION_TYPE_IDS[type_id]:
            raise ValueError(f"{scene_id}: question type id/name mismatch for {type_id}")
    if len({item["question_type_id"] for item in assignments}) != 2:
        raise ValueError(f"{scene_id}: assigned question types must be distinct")


def _manifest_row(row: dict[str, Any]) -> dict[str, Any]:
    _validate_asset_row(row)
    media = [str(Path(item).resolve()) for item in row["source_media_paths"]]
    media_type = str(row.get("source_media_type", "image_set"))
    value: dict[str, Any] = {
        "scene_id": row["selfbench_scene_id"],
        "environment_id": row.get("source_media_group_id") or row["selfbench_scene_id"],
        "source": row["dataset"],
        "metadata": {
            "initial_asset_version": "selfbench-initial-v1",
            "dataset": row["dataset"],
            "source_media_type": media_type,
            "source_media_ids": list(row.get("source_media_ids") or []),
            "source_media_group_id": row.get("source_media_group_id"),
            "source_annotation": row.get("source_annotation"),
            "source_question_id": row.get("source_question_id"),
            "pointcloud_path": str(Path(row["pointcloud_path"]).resolve()),
            "pointcloud_scene_id": row.get("pointcloud_scene_id"),
            "pointcloud_annotation": row.get("pointcloud_annotation"),
            "question_type_ids": list(row["question_type_ids"]),
            "question_assignments": list(row["question_assignments"]),
        },
    }
    if media_type == "video":
        if len(media) != 1:
            raise ValueError(f"{row['selfbench_scene_id']}: video scene must have one file")
        value["video"] = media[0]
        frame_indices = row.get("video_frame_indices")
        if frame_indices:
            value["video_frame_indices"] = [int(item) for item in frame_indices]
    else:
        value["images"] = media
    return value


def _select_balanced_slice(rows: list[dict[str, Any]], scene_count: int, seed: int) -> list[dict[str, Any]]:
    if scene_count >= len(rows):
        return list(rows)
    datasets = sorted({str(row["dataset"]) for row in rows})
    base, remainder = divmod(scene_count, len(datasets))
    quotas = {name: base + (index < remainder) for index, name in enumerate(datasets)}
    by_dataset = {name: [row for row in rows if row["dataset"] == name] for name in datasets}
    rng = random.Random(seed)
    for candidates in by_dataset.values():
        rng.shuffle(candidates)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    covered: set[str] = set()
    while len(selected) < scene_count:
        candidates = [
            row
            for dataset, values in by_dataset.items()
            if sum(item["dataset"] == dataset for item in selected) < quotas[dataset]
            for row in values
            if row["selfbench_scene_id"] not in selected_ids
        ]
        if not candidates:
            raise ValueError("cannot satisfy balanced dataset slice quotas")
        candidates.sort(
            key=lambda row: (
                -len(set(row["question_type_ids"]) - covered),
                sum(item["dataset"] == row["dataset"] for item in selected),
                row["selection_rank_within_dataset"],
                row["selfbench_scene_id"],
            )
        )
        chosen = candidates[0]
        selected.append(chosen)
        selected_ids.add(chosen["selfbench_scene_id"])
        covered.update(chosen["question_type_ids"])
    missing = sorted(set(QUESTION_TYPE_IDS) - covered)
    if missing:
        raise ValueError(
            f"balanced {scene_count}-scene slice does not cover question types: {missing}"
        )
    return sorted(selected, key=lambda row: row["selfbench_scene_id"])


def import_initial_assets(
    source: Path,
    output: Path,
    *,
    scene_count: int | None = None,
    seed: int = 20260831,
) -> dict[str, Any]:
    rows = read_jsonl(source)
    for row in rows:
        _validate_asset_row(row)
    selected = _select_balanced_slice(rows, scene_count, seed) if scene_count else rows
    manifest = [_manifest_row(row) for row in selected]
    write_jsonl(output, manifest)
    report = {
        "source": str(source.resolve()),
        "manifest": str(output.resolve()),
        "scene_count": len(manifest),
        "assignment_count": sum(
            len(row["metadata"]["question_assignments"]) for row in manifest
        ),
        "by_dataset": dict(sorted(Counter(row["source"] for row in manifest).items())),
        "by_question_type_id": dict(sorted(Counter(
            type_id
            for row in manifest
            for type_id in row["metadata"]["question_type_ids"]
        ).items())),
    }
    write_json(output.with_suffix(".report.json"), report)
    return report
