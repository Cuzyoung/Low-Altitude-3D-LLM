"""Import the frozen 1.5K initial asset into a pipeline scene manifest."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from selfbench.io import read_jsonl, write_json, write_jsonl
from selfbench.models import QUESTION_TYPE_IDS


def balanced_type_targets(scene_count: int, seed: int) -> dict[str, int]:
    """Build the minimum-variance feasible target for two slots per scene."""

    total = scene_count * 2
    major_base, major_remainder = divmod(total, 3)
    rng = random.Random(seed ^ 0xB41A6CE)
    major_order = list(range(3))
    rng.shuffle(major_order)
    major_targets = {major: major_base for major in major_order}
    for major in major_order[:major_remainder]:
        major_targets[major] += 1

    targets: dict[str, int] = {}
    for major in range(3):
        type_ids = sorted(
            type_id for type_id in QUESTION_TYPE_IDS if type_id.startswith(f"{major}_")
        )
        base, remainder = divmod(major_targets[major], len(type_ids))
        offset = rng.randrange(len(type_ids))
        extras = {type_ids[(offset + index) % len(type_ids)] for index in range(remainder)}
        targets.update({type_id: base + int(type_id in extras) for type_id in type_ids})
    if sum(targets.values()) != total:
        raise AssertionError("balanced type target construction failed")
    return dict(sorted(targets.items()))


def _type_counts(rows: list[dict[str, Any]]) -> Counter[str]:
    return Counter(type_id for row in rows for type_id in row["question_type_ids"])


def _target_error(counts: Counter[str], targets: dict[str, int]) -> int:
    return sum((counts[type_id] - target) ** 2 for type_id, target in targets.items())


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
            "assignment_balance_contract": "minimum-variance-v1",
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
    tie_break: dict[str, float] = {}
    for candidates in by_dataset.values():
        rng.shuffle(candidates)
        tie_break.update({row["selfbench_scene_id"]: rng.random() for row in candidates})
    targets = balanced_type_targets(scene_count, seed)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    counts: Counter[str] = Counter()
    for dataset in datasets:
        candidates = list(by_dataset[dataset])
        for _ in range(quotas[dataset]):
            if not candidates:
                raise ValueError("cannot satisfy balanced dataset slice quotas")

            def score(row: dict[str, Any]) -> tuple[int, int, float, str]:
                updated = counts.copy()
                updated.update(row["question_type_ids"])
                overshoot = sum(
                    max(0, updated[type_id] - target)
                    for type_id, target in targets.items()
                )
                return (
                    _target_error(updated, targets),
                    overshoot,
                    tie_break[row["selfbench_scene_id"]],
                    row["selfbench_scene_id"],
                )

            chosen = min(candidates, key=score)
            candidates.remove(chosen)
            selected.append(chosen)
            selected_ids.add(chosen["selfbench_scene_id"])
            counts.update(chosen["question_type_ids"])

    for _ in range(100):
        current_error = _target_error(counts, targets)
        if current_error == 0:
            break
        best: tuple[int, dict[str, Any], dict[str, Any], Counter[str]] | None = None
        for dataset in datasets:
            chosen_rows = [row for row in selected if row["dataset"] == dataset]
            unused_rows = [
                row for row in by_dataset[dataset]
                if row["selfbench_scene_id"] not in selected_ids
            ]
            for outgoing in chosen_rows:
                without = counts.copy()
                without.subtract(outgoing["question_type_ids"])
                for incoming in unused_rows:
                    updated = without.copy()
                    updated.update(incoming["question_type_ids"])
                    error = _target_error(updated, targets)
                    if error >= current_error:
                        continue
                    candidate = (error, outgoing, incoming, updated)
                    if best is None or (
                        error,
                        tie_break[incoming["selfbench_scene_id"]],
                        incoming["selfbench_scene_id"],
                    ) < (
                        best[0],
                        tie_break[best[2]["selfbench_scene_id"]],
                        best[2]["selfbench_scene_id"],
                    ):
                        best = candidate
        if best is None:
            break
        _, outgoing, incoming, counts = best
        selected.remove(outgoing)
        selected.append(incoming)
        selected_ids.remove(outgoing["selfbench_scene_id"])
        selected_ids.add(incoming["selfbench_scene_id"])

    if counts != Counter(targets):
        raise ValueError(
            f"cannot construct an exact minimum-variance {scene_count}-scene slice; "
            f"target={targets}, found={dict(sorted(counts.items()))}"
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
    type_counts = _type_counts(selected)
    type_targets = balanced_type_targets(len(selected), seed)
    if type_counts != Counter(type_targets):
        raise ValueError(
            f"selected assets violate minimum-variance minor-type targets: "
            f"target={type_targets}, found={dict(sorted(type_counts.items()))}"
        )
    values = list(type_counts.values())
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    write_jsonl(output, manifest)
    report = {
        "source": str(source.resolve()),
        "manifest": str(output.resolve()),
        "scene_count": len(manifest),
        "assignment_count": sum(
            len(row["metadata"]["question_assignments"]) for row in manifest
        ),
        "by_dataset": dict(sorted(Counter(row["source"] for row in manifest).items())),
        "target_by_question_type_id": type_targets,
        "by_question_type_id": dict(sorted(type_counts.items())),
        "minor_type_min": min(values),
        "minor_type_max": max(values),
        "minor_type_population_variance": variance,
        "minor_type_balance": "exact" if min(values) == max(values) else "minimum_variance",
    }
    write_json(output.with_suffix(".report.json"), report)
    return report
