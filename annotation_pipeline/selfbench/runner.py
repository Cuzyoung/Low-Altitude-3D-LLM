"""Resumable scene runner and run-level aggregation."""

from __future__ import annotations

import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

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
    }
    write_json(dataset_dir / "summary.json", summary)
    return summary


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
    summary = aggregate_run(run_root)
    summary["processed_scenes"] = len(scenes)
    summary["failures"] = failures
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
