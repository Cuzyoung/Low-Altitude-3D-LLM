"""Select deterministic reserve scenes while preserving the original assignment ledger."""

from __future__ import annotations

import copy
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from selfbench.io import read_json, read_jsonl, write_json, write_jsonl


def _plan(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(item) for item in (row.get("metadata") or {}).get("question_assignments") or []]


def _fulfilled_assignment_ids(run_root: Path) -> set[str]:
    fulfilled: set[str] = set()
    for final_dir in sorted((run_root / "scenes").glob("*/final")):
        question_path = final_dir / "questions.jsonl"
        if not question_path.is_file():
            continue
        eligible_types = {
            str(row.get("question_type_id", ""))
            for row in read_jsonl(question_path)
            if row.get("question_type_id")
        }
        if len(eligible_types) < 2:
            continue
        scene_path = final_dir.parent / "00_ingest" / "scene.json"
        if not scene_path.is_file():
            raise ValueError(f"{final_dir.parent.name}: final scene has no ingest record")
        for item in _plan(read_json(scene_path)):
            fulfilled.add(str(item["assignment_id"]))
    return fulfilled


def build_refill_manifest(
    target_manifest: Path,
    reserve_manifest: Path,
    run_root: Path,
    output: Path,
    *,
    seed: int = 20260831,
) -> dict[str, Any]:
    """Assign missing original two-slot plans to unattempted same-dataset reserves."""
    targets = read_jsonl(target_manifest)
    reserves = read_jsonl(reserve_manifest)
    target_scene_ids = {str(row["scene_id"]) for row in targets}
    if len(target_scene_ids) != len(targets):
        raise ValueError("target manifest has duplicate scene IDs")
    fulfilled = _fulfilled_assignment_ids(run_root)
    missing: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    all_target_assignment_ids: set[str] = set()
    for row in targets:
        plan = _plan(row)
        if len(plan) != 2:
            raise ValueError(f"{row['scene_id']}: target plan must contain two assignments")
        assignment_ids = {str(item["assignment_id"]) for item in plan}
        all_target_assignment_ids.update(assignment_ids)
        present = assignment_ids & fulfilled
        if present and present != assignment_ids:
            raise ValueError(f"{row['scene_id']}: assignment pair is only partially fulfilled")
        if not present:
            missing.append((row, plan))

    attempted_scene_ids = {
        path.parent.name for path in (run_root / "scenes").glob("*/state.json")
    }
    eligible_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in reserves:
        scene_id = str(row["scene_id"])
        if scene_id in attempted_scene_ids or scene_id in target_scene_ids:
            continue
        eligible_by_dataset[str(row["source"])].append(row)
    rng = random.Random(seed)
    for rows in eligible_by_dataset.values():
        rows.sort(key=lambda item: str(item["scene_id"]))
        rng.shuffle(rows)

    selected = []
    selected_by_dataset: Counter[str] = Counter()
    for original, plan in sorted(missing, key=lambda item: str(item[0]["scene_id"])):
        dataset = str(original["source"])
        candidates = eligible_by_dataset[dataset]
        if not candidates:
            raise ValueError(f"no unused reserve scene remains for dataset {dataset}")
        reserve = copy.deepcopy(candidates.pop())
        metadata = dict(reserve.get("metadata") or {})
        metadata["reserve_original_question_assignments"] = list(
            metadata.get("question_assignments") or []
        )
        metadata["question_assignments"] = copy.deepcopy(plan)
        metadata["question_type_ids"] = [str(item["question_type_id"]) for item in plan]
        metadata["replacement_for_scene_id"] = str(original["scene_id"])
        metadata["replacement_policy"] = "same-dataset-preserve-original-assignment-pair-v1"
        reserve["metadata"] = metadata
        selected.append(reserve)
        selected_by_dataset[dataset] += 1

    write_jsonl(output, selected)
    report = {
        "target_manifest": str(target_manifest.resolve()),
        "reserve_manifest": str(reserve_manifest.resolve()),
        "run_root": str(run_root.resolve()),
        "output_manifest": str(output.resolve()),
        "target_scene_count": len(targets),
        "target_assignment_count": len(all_target_assignment_ids),
        "fulfilled_assignment_count": len(all_target_assignment_ids & fulfilled),
        "missing_assignment_count": len(missing) * 2,
        "replacement_scene_count": len(selected),
        "by_dataset": dict(sorted(selected_by_dataset.items())),
        "replacement_scene_ids": [str(row["scene_id"]) for row in selected],
    }
    write_json(output.with_suffix(".report.json"), report)
    return report
