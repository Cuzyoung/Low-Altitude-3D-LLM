"""Bounded, resumable orchestration for the frozen 1.5K production ledger."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from selfbench.doctor import inspect
from selfbench.bulk_cache import mirror_dataset_roots
from selfbench.fetch import fetch_manifest_assets
from selfbench.io import read_json, read_jsonl, write_json, write_jsonl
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


def _run_gpu_epoch(
    epoch_spec: Path,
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
        "--epoch-spec", str(epoch_spec),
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
    result = {
        "exit_code": completed.returncode,
        "gpu_status": gpu_report.get("status"),
        "pipeline_status": service_report.get("status"),
        "keepalive_restored": gpu_report.get("keepalive_restored"),
        "all_services_stopped": service_report.get("all_services_stopped"),
    }
    if completed.returncode or service_report.get("status") != "completed":
        raise RuntimeError(f"persistent production epoch failed: {result}")
    return result


def _prepare_epoch(
    entries: list[dict[str, Any]],
    epoch_index: int,
    staging_root: Path,
    config: Path,
    blob_manager: Path,
    reserve_manifest: Path,
    max_refill_rounds: int,
    source_cache_root: Path | None,
) -> dict[str, Any]:
    first = str(entries[0]["batch_id"])
    last = str(entries[-1]["batch_id"])
    epoch_id = f"epoch-{epoch_index:04d}-{first}-{last}"
    epoch_root = staging_root / "epochs" / epoch_id
    remote_manifest = epoch_root / "target.remote.jsonl"
    rows = [
        row
        for entry in entries
        for row in read_jsonl(Path(str(entry["manifest"])).resolve())
    ]
    write_jsonl(remote_manifest, rows)
    local_manifest = epoch_root / "target.local.jsonl"
    fetch = fetch_manifest_assets(
        remote_manifest,
        epoch_root / "target-assets",
        local_manifest,
        blob_manager,
        source_cache_root=source_cache_root,
    )
    doctor = inspect(config, local_manifest)
    if not doctor["ok"]:
        raise RuntimeError(f"{epoch_id}: target doctor failed: {doctor['errors']}")
    spec_path = epoch_root / "epoch-spec.json"
    write_json(spec_path, {
        "schema_version": "selfbench-production-epoch-v1",
        "epoch_id": epoch_id,
        "target_manifest": str(local_manifest),
        "reserve_manifest": str(reserve_manifest),
        "staging_root": str(epoch_root / "dynamic"),
        "blob_manager": str(blob_manager),
        "max_refill_rounds": max_refill_rounds,
        "seed": 20260831 + epoch_index * 100,
        "source_cache_root": str(source_cache_root) if source_cache_root else None,
    })
    return {
        "epoch_id": epoch_id,
        "epoch_root": epoch_root,
        "spec_path": spec_path,
        "batch_ids": [str(entry["batch_id"]) for entry in entries],
        "scene_count": len(rows),
        "fetch": fetch,
        "doctor_warnings": doctor["warnings"],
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
    batches_per_window: int = 20,
    source_cache_root: Path | None = None,
    bulk_download_workers: int = 2,
) -> dict[str, Any]:
    plan = validate_production_plan(batch_index_path, target_manifest, reserve_manifest)
    if not plan["ok"]:
        raise ValueError("invalid production plan: " + "; ".join(plan["errors"][:10]))
    if batches_per_window < 1:
        raise ValueError("batches_per_window must be positive")
    batches = read_jsonl(batch_index_path)
    if selected_batch_ids:
        known = {str(row["batch_id"]) for row in batches}
        missing = selected_batch_ids - known
        if missing:
            raise ValueError(f"unknown batch IDs: {sorted(missing)}")
        batches = [row for row in batches if str(row["batch_id"]) in selected_batch_ids]

    run_root.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)
    bulk_cache_report = None
    if source_cache_root is not None:
        bulk_cache_report = mirror_dataset_roots(
            source_cache_root, blob_manager, workers=bulk_download_workers
        )
    controller_path = run_root / "production_controller.json"
    previous_controller = (
        read_json(controller_path) if controller_path.is_file() else None
    )
    controller = {
        "schema_version": "selfbench-full-production-controller-v2",
        "plan": plan,
        "selected_batch_count": len(batches),
        "batches_per_window": batches_per_window,
        "workers": workers,
        "source_cache_root": str(source_cache_root) if source_cache_root else None,
        "bulk_cache": bulk_cache_report,
        "batches": {},
        "epochs": {},
        "status": "running",
    }
    if previous_controller:
        controller["previous_controller"] = previous_controller
    write_json(controller_path, controller)

    groups = [
        batches[index:index + batches_per_window]
        for index in range(0, len(batches), batches_per_window)
    ]
    with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        future: Future[dict[str, Any]] | None = None
        if groups:
            future = prefetch_pool.submit(
                _prepare_epoch, groups[0], 1, staging_root, config, blob_manager,
                reserve_manifest, max_refill_rounds, source_cache_root,
            )
        for index, entries in enumerate(groups, start=1):
            assert future is not None
            prepared = future.result()
            if index < len(groups):
                future = prefetch_pool.submit(
                    _prepare_epoch, groups[index], index + 1, staging_root, config,
                    blob_manager, reserve_manifest, max_refill_rounds, source_cache_root,
                )
            epoch_id = str(prepared["epoch_id"])
            epoch_report = {
                "status": "running",
                "batch_ids": prepared["batch_ids"],
                "scene_count": prepared["scene_count"],
                "fetch": prepared["fetch"],
                "doctor_warnings": prepared["doctor_warnings"],
            }
            controller["epochs"][epoch_id] = epoch_report
            write_json(controller_path, controller)
            window = run_root / "gpu-windows" / "production-epochs" / epoch_id
            epoch_report["window"] = _run_gpu_epoch(
                Path(prepared["spec_path"]), run_root, window, config,
                workers, timeout_seconds,
            )
            epoch_output = read_json(
                run_root / "production-epochs" / epoch_id / "epoch.json"
            )
            epoch_report["production"] = epoch_output
            epoch_report["status"] = "completed"
            for batch_id in prepared["batch_ids"]:
                controller["batches"][batch_id] = {
                    "status": "completed",
                    "epoch_id": epoch_id,
                }
            if not keep_staging:
                _safe_release(Path(prepared["epoch_root"]), staging_root)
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
