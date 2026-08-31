"""Resumable scene runner and run-level aggregation."""

from __future__ import annotations

import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from selfbench.assignment import select_assigned_questions
from selfbench.config import load_config
from selfbench.io import config_digest, read_json, read_jsonl, write_json, write_jsonl
from selfbench.models import STAGES, SceneRecord, StageContext
from selfbench.stages import export, facts, fusion, ingest, qa, reconstruct, summarize, validate, visual


RUNNERS = {
    "ingest": ingest.run,
    "visual": visual.run,
    "reconstruct": reconstruct.run,
    "fusion": fusion.run,
    "summarize": summarize.run,
    "facts": facts.run,
    "qa": qa.run,
    "validate": validate.run,
    "export": export.run,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_manifest(path: Path) -> list[SceneRecord]:
    scenes = [SceneRecord.from_dict(row) for row in read_jsonl(path)]
    ids = [scene.scene_id for scene in scenes]
    if len(ids) != len(set(ids)):
        raise ValueError("Manifest scene_id values must be unique")
    return scenes


def _stage_slice(from_stage: str | None, to_stage: str | None) -> tuple[str, ...]:
    start = STAGES.index(from_stage) if from_stage else 0
    end = STAGES.index(to_stage) + 1 if to_stage else len(STAGES)
    if start >= end:
        raise ValueError("--from-stage must not come after --to-stage")
    return STAGES[start:end]


def run_scene(
    scene: SceneRecord,
    run_root: Path,
    config: dict,
    resume: bool,
    stages: Iterable[str],
) -> dict:
    ctx = StageContext(scene=scene, run_root=run_root, config=config)
    ctx.scene_root.mkdir(parents=True, exist_ok=True)
    state_path = ctx.scene_root / "state.json"
    digest = config_digest(config)
    if state_path.exists():
        state = read_json(state_path)
    else:
        state = {}
    if state.get("config_digest") != digest:
        state = {
            "scene_id": scene.scene_id,
            "config_digest": digest,
            "created_at": _now(),
            "stages": {},
        }
    for stage in stages:
        previous = state["stages"].get(stage, {})
        if resume and previous.get("status") == "completed":
            continue
        state["stages"][stage] = {"status": "running", "started_at": _now()}
        write_json(state_path, state)
        try:
            RUNNERS[stage](ctx)
        except Exception as exc:
            state["stages"][stage] = {
                "status": "failed",
                "finished_at": _now(),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            write_json(state_path, state)
            raise
        state["stages"][stage] = {"status": "completed", "finished_at": _now()}
        write_json(state_path, state)
    return state


def _assignment_plans_from_final_scenes(run_root: Path) -> dict[str, list[dict]]:
    plans: dict[str, list[dict]] = {}
    for final_dir in sorted((run_root / "scenes").glob("*/final")):
        question_path = final_dir / "questions.jsonl"
        if not question_path.exists():
            continue
        scene_path = final_dir.parent / "00_ingest" / "scene.json"
        if not scene_path.is_file():
            raise ValueError(f"{final_dir.parent.name}: final output has no ingest scene record")
        scene = read_json(scene_path)
        plan = list((scene.get("metadata") or {}).get("question_assignments") or [])
        if plan:
            plans[str(scene["scene_id"])] = [dict(item) for item in plan]
    return plans


def _cumulative_run_progress(run_root: Path) -> dict:
    """Summarize every scene state retained across resumed/batched invocations."""
    attempted = 0
    completed = 0
    running_or_incomplete = 0
    failures: dict[str, str] = {}
    rejections = []
    for state_path in sorted((run_root / "scenes").glob("*/state.json")):
        attempted += 1
        state = read_json(state_path)
        scene_id = str(state.get("scene_id") or state_path.parent.name)
        stages = dict(state.get("stages") or {})
        failed = next(
            (
                (stage, dict(stages[stage]))
                for stage in STAGES
                if dict(stages.get(stage) or {}).get("status") == "failed"
            ),
            None,
        )
        if failed:
            stage, detail = failed
            error = str(detail.get("error") or "unknown stage failure")
            failures[scene_id] = error
            rejections.append({
                "scene_id": scene_id,
                "failed_stage": stage,
                "error": error,
                "finished_at": detail.get("finished_at"),
            })
        elif all(dict(stages.get(stage) or {}).get("status") == "completed" for stage in STAGES):
            completed += 1
        else:
            running_or_incomplete += 1
    return {
        "attempted_scene_count": attempted,
        "completed_scene_count": completed,
        "rejected_scene_count": len(failures),
        "incomplete_scene_count": running_or_incomplete,
        "failures": failures,
        "rejections": rejections,
    }


def _attach_run_progress(summary: dict, run_root: Path, invocation_scene_count: int) -> dict:
    progress = _cumulative_run_progress(run_root)
    summary["invocation_scene_count"] = invocation_scene_count
    summary["processed_scenes"] = progress["attempted_scene_count"]
    summary["attempted_scene_count"] = progress["attempted_scene_count"]
    summary["completed_scene_count"] = progress["completed_scene_count"]
    summary["rejected_scene_count"] = progress["rejected_scene_count"]
    summary["incomplete_scene_count"] = progress["incomplete_scene_count"]
    summary["failures"] = progress["failures"]
    write_jsonl(run_root / "dataset" / "rejections.jsonl", progress["rejections"])
    return summary


def aggregate_run(run_root: Path) -> dict:
    questions = []
    answers = []
    audits = []
    for final_dir in sorted((run_root / "scenes").glob("*/final")):
        question_path = final_dir / "questions.jsonl"
        if not question_path.exists():
            continue
        questions.extend(read_jsonl(question_path))
        answers.extend(read_jsonl(final_dir / "answers.jsonl"))
        audits.extend(read_jsonl(final_dir / "audit.jsonl"))
    assignment_plans = _assignment_plans_from_final_scenes(run_root)
    questions, answers, audits, assignment_report = select_assigned_questions(
        questions, answers, audits, assignment_plans
    )
    dataset_dir = run_root / "dataset"
    write_jsonl(dataset_dir / "questions.jsonl", questions)
    write_jsonl(dataset_dir / "answers.jsonl", answers)
    write_jsonl(dataset_dir / "audit.jsonl", audits)
    by_subbench: dict[str, list[dict]] = defaultdict(list)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in questions:
        by_subbench[row["subbench"]].append(row)
        by_type[row["question_type"]].append(row)
    for name, rows in by_subbench.items():
        write_jsonl(dataset_dir / "by_subbench" / f"{name}.jsonl", rows)
    for name, rows in by_type.items():
        write_jsonl(dataset_dir / "by_type" / f"{name}.jsonl", rows)
    summary = {
        "scene_count": len({row["scene_id"] for row in questions}),
        "question_count": len(questions),
        "answer_count": len(answers),
        "by_subbench": dict(Counter(row["subbench"] for row in questions)),
        "by_type": dict(Counter(row["question_type"] for row in questions)),
        "by_split": dict(Counter(row.get("split", "unassigned") for row in questions)),
        "assignment": assignment_report,
    }
    write_json(dataset_dir / "summary.json", summary)
    return summary


def _completion_gate(run_root: Path, target_manifest: Path, summary: dict) -> dict:
    target_rows = read_jsonl(target_manifest)
    target_assignments = [
        dict(item)
        for row in target_rows
        for item in (row.get("metadata") or {}).get("question_assignments") or []
    ]
    target_ids = [str(item["assignment_id"]) for item in target_assignments]
    if len(target_ids) != len(set(target_ids)):
        raise ValueError("target manifest contains duplicate assignment IDs")
    questions = read_jsonl(run_root / "dataset" / "questions.jsonl")
    answers = read_jsonl(run_root / "dataset" / "answers.jsonl")
    audits = read_jsonl(run_root / "dataset" / "audit.jsonl")
    selected_ids = [str(row.get("assignment_id", "")) for row in questions]
    question_ids = {str(row["qa_id"]) for row in questions}
    answer_ids = {str(row["qa_id"]) for row in answers}
    audit_ids = {str(row["qa_id"]) for row in audits}
    target_types = Counter(str(item["question_type_id"]) for item in target_assignments)
    selected_types = Counter(str(row["question_type_id"]) for row in questions)
    checks = {
        "target_scene_count": summary.get("scene_count") == len(target_rows),
        "target_question_count": len(questions) == len(target_assignments),
        "target_answer_count": len(answers) == len(target_assignments),
        "target_audit_count": len(audits) == len(target_assignments),
        "qa_id_sets_equal": question_ids == answer_ids == audit_ids,
        "assignment_ids_exact": Counter(selected_ids) == Counter(target_ids),
        "question_type_quotas_exact": selected_types == target_types,
    }
    completion = {
        "ok": all(checks.values()),
        "target_manifest": str(target_manifest.resolve()),
        "target_scene_count": len(target_rows),
        "target_assignment_count": len(target_assignments),
        "checks": checks,
        "target_by_question_type_id": dict(sorted(target_types.items())),
        "selected_by_question_type_id": dict(sorted(selected_types.items())),
    }
    write_json(run_root / "dataset" / "completion.json", completion)
    return completion


def rebuild_run_summary(run_root: Path, target_manifest: Path | None = None) -> dict:
    """Re-export a run and recover cumulative progress from all retained states."""
    summary = aggregate_run(run_root)
    _attach_run_progress(summary, run_root, 0)
    if target_manifest:
        completion = _completion_gate(run_root, target_manifest, summary)
        summary["completion"] = completion
        summary["status"] = (
            "completed_with_rejections"
            if completion["ok"] and summary["failures"]
            else ("completed" if completion["ok"] else "failed")
        )
    else:
        summary["status"] = "failed" if summary["failures"] else "completed"
    write_json(run_root / "run_summary.json", summary)
    return summary


def process_manifest(
    manifest: Path,
    run_root: Path,
    config_path: Path | None,
    workers: int,
    resume: bool = True,
) -> dict:
    """Process scenes without requiring an interim global assignment solution.

    Production shards are intentionally smaller than the frozen 1,500-scene
    ledger. Exact 15-by-200 assignment is therefore meaningful only at the final
    completion gate, not after each shard. This entry point persists every scene
    result and reports stage failures while deferring global max-flow selection.
    """

    config = load_config(config_path)
    scenes = load_manifest(manifest)
    failures: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(run_scene, scene, run_root, config, resume, STAGES): scene.scene_id
            for scene in scenes
        }
        for future in as_completed(future_map):
            scene_id = future_map[future]
            try:
                future.result()
            except Exception as exc:
                failures[scene_id] = f"{type(exc).__name__}: {exc}"
    progress = _cumulative_run_progress(run_root)
    report = {
        "status": "completed_with_rejections" if failures else "completed",
        "invocation_scene_count": len(scenes),
        "invocation_failure_count": len(failures),
        "invocation_failures": failures,
        **progress,
    }
    write_json(run_root / "processing_summary.json", report)
    return report


def run_manifest(
    manifest: Path,
    run_root: Path,
    config_path: Path | None,
    workers: int,
    resume: bool,
    scene_ids: set[str] | None = None,
    from_stage: str | None = None,
    to_stage: str | None = None,
) -> dict:
    config = load_config(config_path)
    scenes = load_manifest(manifest)
    if scene_ids:
        scenes = [scene for scene in scenes if scene.scene_id in scene_ids]
        missing = scene_ids - {scene.scene_id for scene in scenes}
        if missing:
            raise ValueError(f"Unknown scene ids: {sorted(missing)}")
    stages = _stage_slice(from_stage, to_stage)
    failures = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(run_scene, scene, run_root, config, resume, stages): scene.scene_id
            for scene in scenes
        }
        for future in as_completed(future_map):
            scene_id = future_map[future]
            try:
                future.result()
            except Exception as exc:
                failures[scene_id] = f"{type(exc).__name__}: {exc}"
    try:
        summary = aggregate_run(run_root)
    except Exception as exc:
        summary = {
            "status": "failed",
            "scene_count": 0,
            "question_count": 0,
            "answer_count": 0,
            "aggregation_error": f"{type(exc).__name__}: {exc}",
        }
        _attach_run_progress(summary, run_root, len(scenes))
        write_json(run_root / "run_summary.json", summary)
        raise RuntimeError(
            f"run aggregation failed: {type(exc).__name__}: {exc}"
        ) from exc
    _attach_run_progress(summary, run_root, len(scenes))
    summary["status"] = "failed" if summary["failures"] else "completed"
    write_json(run_root / "run_summary.json", summary)
    if failures:
        raise RuntimeError(f"{len(failures)} scene(s) failed; inspect run_summary.json")
    return summary


def status(run_root: Path) -> dict:
    counts = Counter()
    failures = {}
    for state_path in sorted((run_root / "scenes").glob("*/state.json")):
        state = read_json(state_path)
        scene_status = "pending"
        for stage in STAGES:
            item = state.get("stages", {}).get(stage)
            if not item:
                break
            scene_status = item["status"]
            if scene_status == "failed":
                failures[state["scene_id"]] = item.get("error")
                break
        if all(state.get("stages", {}).get(stage, {}).get("status") == "completed" for stage in STAGES):
            scene_status = "completed"
        counts[scene_status] += 1
    return {"scene_status": dict(counts), "failures": failures}
