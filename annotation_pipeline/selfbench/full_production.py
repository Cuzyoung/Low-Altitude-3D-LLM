"""Bounded, resumable orchestration for the frozen 1.5K production ledger."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from selfbench.doctor import inspect
from selfbench.fetch import fetch_manifest_assets
from selfbench.io import read_json, read_jsonl, write_json
from selfbench.models import QUESTION_TYPE_IDS
from selfbench.refill import build_refill_manifest
from selfbench.runner import rebuild_run_summary


ROOT = Path(__file__).parents[1].resolve()


def validate_production_plan(
    batch_index_path: Path,
    target_manifest: Path,
    reserve_manifest: Path,
) -> dict[str, Any]:
    """Validate the external handoff without reading any extraction annotations."""

    batches = read_jsonl(batch_index_path)
    targets = read_jsonl(target_manifest)
    reserves = read_jsonl(reserve_manifest)
    errors: list[str] = []
    target_ids = [str(row.get("scene_id", "")) for row in targets]
    reserve_ids = [str(row.get("scene_id", "")) for row in reserves]
    assignments = [
        dict(item)
        for row in targets
        for item in (row.get("metadata") or {}).get("question_assignments") or []
    ]
    type_counts = Counter(str(item.get("question_type_id", "")) for item in assignments)
    if len(targets) != 1500:
        errors.append(f"target manifest must contain 1500 scenes, found {len(targets)}")
    if len(target_ids) != len(set(target_ids)) or not all(target_ids):
        errors.append("target scene IDs are empty or duplicated")
    if len(assignments) != 3000:
        errors.append(f"target manifest must contain 3000 assignments, found {len(assignments)}")
    if set(type_counts) != set(QUESTION_TYPE_IDS) or set(type_counts.values()) != {200}:
        errors.append(f"target question quotas are not exact 15x200: {dict(sorted(type_counts.items()))}")
    if len(reserve_ids) != len(set(reserve_ids)) or not all(reserve_ids):
        errors.append("reserve scene IDs are empty or duplicated")
    if set(target_ids) & set(reserve_ids):
        errors.append("target and reserve scene IDs overlap")
    if len(batches) != 150:
        errors.append(f"batch index must contain 150 batches, found {len(batches)}")

    indexed_scene_ids: list[str] = []
    ledger_digests: set[str] = set()
    batch_ids: list[str] = []
    for entry in batches:
        batch_id = str(entry.get("batch_id", ""))
        batch_ids.append(batch_id)
        manifest = Path(str(entry.get("manifest", ""))).expanduser()
        if not manifest.is_file():
            errors.append(f"{batch_id}: manifest does not exist: {manifest}")
            continue
        rows = read_jsonl(manifest)
        scene_ids = [str(row.get("scene_id", "")) for row in rows]
        if len(rows) != 10:
            errors.append(f"{batch_id}: expected 10 scenes, found {len(rows)}")
        if scene_ids != [str(value) for value in entry.get("scene_ids") or []]:
            errors.append(f"{batch_id}: batch index scene IDs disagree with its manifest")
        dataset_counts = Counter(str(row.get("source", "")) for row in rows)
        if len(dataset_counts) != 5 or set(dataset_counts.values()) != {2}:
            errors.append(f"{batch_id}: expected five datasets with two scenes each")
        for row in rows:
            metadata = row.get("metadata") or {}
            if metadata.get("production_shard_contract") != "parent-ledger-v1":
                errors.append(f"{batch_id}: scene lacks parent-ledger-v1 contract")
            if metadata.get("production_shard_id") != batch_id:
                errors.append(f"{batch_id}: scene has a mismatched shard ID")
            ledger_digests.add(str(metadata.get("production_ledger_sha256", "")))
        indexed_scene_ids.extend(scene_ids)
    if len(batch_ids) != len(set(batch_ids)) or not all(batch_ids):
        errors.append("batch IDs are empty or duplicated")
    if Counter(indexed_scene_ids) != Counter(target_ids):
        errors.append("batch manifests do not cover the target ledger exactly once")
    if len(ledger_digests) != 1 or len(next(iter(ledger_digests), "")) != 64:
        errors.append("batch manifests do not share one valid parent ledger digest")

    return {
        "ok": not errors,
        "errors": errors,
        "target_scene_count": len(targets),
        "target_assignment_count": len(assignments),
        "target_by_question_type_id": dict(sorted(type_counts.items())),
        "batch_count": len(batches),
        "reserve_scene_count": len(reserves),
        "reserve_by_dataset": dict(sorted(Counter(row.get("source") for row in reserves).items())),
        "production_ledger_sha256": next(iter(ledger_digests), None),
    }


def _safe_release(path: Path, staging_root: Path) -> None:
    resolved = path.resolve()
    root = staging_root.resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError(f"refusing to release path outside staging root: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _run_gpu_window(
    manifest: Path,
    run_root: Path,
    window_dir: Path,
    config: Path,
    workers: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "gpu_inference_window.py"),
        "--run-dir", str(window_dir),
        "--gpus", "0,1,2,3,4,5,6,7",
        "--model-revision", "selfbench-prod-bundle-20260831",
        "--timeout-seconds", str(timeout_seconds),
        "--",
        sys.executable,
        str(ROOT / "scripts" / "run_production_window.py"),
        "--manifest", str(manifest),
        "--output", str(run_root),
        "--config", str(config),
        "--workers", str(workers),
    ]
    completed = subprocess.run(command, cwd=ROOT, check=False)
    gpu_report = read_json(window_dir / "gpu-window.json")
    service_report = read_json(run_root / "services" / "services.json")
    cleanup_ok = bool(
        gpu_report.get("keepalive_restored")
        and not gpu_report.get("gpu_pids_after_workload")
        and service_report.get("all_services_stopped")
    )
    if not cleanup_ok:
        raise RuntimeError("GPU window did not prove service cleanup and keepalive restoration")
    if service_report.get("status") not in {"completed", "pipeline_failed"}:
        raise RuntimeError(f"model service failure: {service_report.get('status')}")
    if completed.returncode not in {0, 1}:
        raise RuntimeError(f"GPU window failed operationally with exit {completed.returncode}")
    return {
        "exit_code": completed.returncode,
        "gpu_status": gpu_report.get("status"),
        "pipeline_status": service_report.get("status"),
        "keepalive_restored": gpu_report.get("keepalive_restored"),
        "all_services_stopped": service_report.get("all_services_stopped"),
    }


def run_full_production(
    batch_index_path: Path,
    target_manifest: Path,
    reserve_manifest: Path,
    staging_root: Path,
    run_root: Path,
    config: Path,
    blob_manager: Path,
    *,
    selected_batch_ids: set[str] | None = None,
    workers: int = 1,
    timeout_seconds: int = 3300,
    max_refill_rounds: int = 10,
    keep_staging: bool = False,
) -> dict[str, Any]:
    plan = validate_production_plan(batch_index_path, target_manifest, reserve_manifest)
    if not plan["ok"]:
        raise ValueError("invalid production plan: " + "; ".join(plan["errors"][:10]))
    batches = read_jsonl(batch_index_path)
    if selected_batch_ids:
        known = {str(row["batch_id"]) for row in batches}
        missing = selected_batch_ids - known
        if missing:
            raise ValueError(f"unknown batch IDs: {sorted(missing)}")
        batches = [row for row in batches if str(row["batch_id"]) in selected_batch_ids]

    run_root.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)
    controller_path = run_root / "production_controller.json"
    controller = {
        "schema_version": "selfbench-full-production-controller-v1",
        "plan": plan,
        "selected_batch_count": len(batches),
        "batches": {},
        "status": "running",
    }
    write_json(controller_path, controller)

    for entry in batches:
        batch_id = str(entry["batch_id"])
        batch_root = staging_root / batch_id
        target_remote = Path(str(entry["manifest"]))
        target_local = batch_root / "target.local.jsonl"
        target_assets = batch_root / "target-assets"
        fetch_report = fetch_manifest_assets(
            target_remote, target_assets, target_local, blob_manager
        )
        doctor = inspect(config, target_local)
        if not doctor["ok"]:
            raise RuntimeError(f"{batch_id}: target doctor failed: {doctor['errors']}")
        batch_report: dict[str, Any] = {
            "target_fetch": fetch_report,
            "target_doctor_ok": True,
            "attempts": [],
        }
        controller["batches"][batch_id] = batch_report
        write_json(controller_path, controller)

        target_scene_ids = set(str(value) for value in entry["scene_ids"])
        previously_attempted = any(
            path.parent.name in target_scene_ids
            for path in (run_root / "scenes").glob("*/state.json")
        )
        manifest = target_local
        attempt_offset = 0
        if previously_attempted:
            resume_refill = batch_root / "resume-refill.remote.jsonl"
            resume_report = build_refill_manifest(
                target_local,
                reserve_manifest,
                run_root,
                resume_refill,
                seed=20260831,
            )
            batch_report["resume_refill_report"] = resume_report
            if resume_report["replacement_scene_count"] == 0:
                batch_report["status"] = "completed"
                if not keep_staging:
                    _safe_release(batch_root, staging_root)
                write_json(controller_path, controller)
                continue
            resume_local = batch_root / "resume-refill.local.jsonl"
            resume_assets = batch_root / "resume-refill-assets"
            fetch_manifest_assets(
                resume_refill, resume_assets, resume_local, blob_manager
            )
            resume_doctor = inspect(config, resume_local)
            if not resume_doctor["ok"]:
                raise RuntimeError(f"{batch_id}: resume refill doctor failed: {resume_doctor['errors']}")
            manifest = resume_local
            attempt_offset = 1

        for round_index in range(attempt_offset, max_refill_rounds + 1):
            attempt_id = "target" if round_index == 0 else f"refill-{round_index:02d}"
            window = run_root / "gpu-windows" / batch_id / attempt_id
            batch_report["attempts"].append(
                _run_gpu_window(
                    manifest, run_root, window, config, workers, timeout_seconds
                )
            )
            refill_remote = batch_root / f"refill-{round_index + 1:02d}.remote.jsonl"
            refill_report = build_refill_manifest(
                target_local,
                reserve_manifest,
                run_root,
                refill_remote,
                seed=20260831 + round_index,
            )
            batch_report["attempts"][-1]["refill_report"] = refill_report
            write_json(controller_path, controller)
            if refill_report["replacement_scene_count"] == 0:
                batch_report["status"] = "completed"
                break
            if round_index >= max_refill_rounds:
                raise RuntimeError(f"{batch_id}: exceeded {max_refill_rounds} refill rounds")
            refill_local = batch_root / f"refill-{round_index + 1:02d}.local.jsonl"
            refill_assets = batch_root / f"refill-{round_index + 1:02d}-assets"
            fetch_manifest_assets(
                refill_remote, refill_assets, refill_local, blob_manager
            )
            refill_doctor = inspect(config, refill_local)
            if not refill_doctor["ok"]:
                raise RuntimeError(f"{batch_id}: refill doctor failed: {refill_doctor['errors']}")
            manifest = refill_local
        if not keep_staging:
            _safe_release(batch_root, staging_root)
        write_json(controller_path, controller)

    all_batches = len(batches) == plan["batch_count"] and not selected_batch_ids
    if all_batches:
        summary = rebuild_run_summary(run_root, target_manifest)
        controller["completion"] = summary.get("completion")
        controller["status"] = "completed" if summary.get("completion", {}).get("ok") else "failed"
    else:
        controller["status"] = "partial_complete"
    write_json(controller_path, controller)
    return controller
