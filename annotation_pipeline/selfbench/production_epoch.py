"""Persistent-service execution for one bounded full-production epoch."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from selfbench.doctor import inspect
from selfbench.fetch import fetch_manifest_assets
from selfbench.io import read_json, write_json
from selfbench.refill import build_refill_manifest
from selfbench.runner import process_manifest


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_production_epoch(
    spec_path: Path,
    run_root: Path,
    config: Path,
    workers: int,
) -> dict[str, Any]:
    """Process target scenes and all evidence refills with models kept resident."""

    spec = read_json(spec_path)
    if spec.get("schema_version") != "selfbench-production-epoch-v1":
        raise ValueError("unsupported production epoch specification")
    target_manifest = Path(str(spec["target_manifest"])).resolve()
    reserve_manifest = Path(str(spec["reserve_manifest"])).resolve()
    staging_root = Path(str(spec["staging_root"])).resolve()
    blob_manager = Path(str(spec["blob_manager"])).resolve()
    max_refill_rounds = int(spec.get("max_refill_rounds", 10))
    seed = int(spec.get("seed", 20260831))
    source_cache_root = (
        Path(str(spec["source_cache_root"])).resolve()
        if spec.get("source_cache_root") else None
    )
    epoch_id = str(spec["epoch_id"])
    report_path = run_root / "production-epochs" / epoch_id / "epoch.json"
    report: dict[str, Any] = {
        "schema_version": "selfbench-production-epoch-report-v1",
        "epoch_id": epoch_id,
        "started_at": _now(),
        "status": "running",
        "target_manifest": str(target_manifest),
        "workers": workers,
        "passes": [],
    }
    write_json(report_path, report)

    try:
        target_result = process_manifest(target_manifest, run_root, config, workers)
        report["passes"].append({
            "pass_id": "target",
            "manifest": str(target_manifest),
            "processing": target_result,
        })
        write_json(report_path, report)

        for round_index in range(1, max_refill_rounds + 1):
            round_root = staging_root / f"refill-{round_index:02d}"
            remote_manifest = round_root / "refill.remote.jsonl"
            refill = build_refill_manifest(
                target_manifest,
                reserve_manifest,
                run_root,
                remote_manifest,
                seed=seed + round_index - 1,
            )
            if refill["replacement_scene_count"] == 0:
                report["status"] = "completed"
                report["refill_round_count"] = round_index - 1
                report["final_refill_report"] = refill
                break
            local_manifest = round_root / "refill.local.jsonl"
            fetch = fetch_manifest_assets(
                remote_manifest,
                round_root / "assets",
                local_manifest,
                blob_manager,
                source_cache_root=source_cache_root,
            )
            doctor = inspect(config, local_manifest)
            if not doctor["ok"]:
                raise RuntimeError(
                    f"{epoch_id} refill-{round_index:02d} doctor failed: {doctor['errors']}"
                )
            processing = process_manifest(local_manifest, run_root, config, workers)
            report["passes"].append({
                "pass_id": f"refill-{round_index:02d}",
                "manifest": str(local_manifest),
                "refill": refill,
                "fetch": fetch,
                "processing": processing,
            })
            write_json(report_path, report)
        else:
            raise RuntimeError(
                f"{epoch_id} exceeded {max_refill_rounds} persistent refill rounds"
            )
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["finished_at"] = _now()
        write_json(report_path, report)
        raise

    report["finished_at"] = _now()
    write_json(report_path, report)
    return report
