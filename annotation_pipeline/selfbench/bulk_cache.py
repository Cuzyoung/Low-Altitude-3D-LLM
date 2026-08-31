"""Bulk mirror the five benchmark datasets before manifest indexing."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from selfbench.io import read_json, write_json


DATASET_ROOTS = (
    "sftdata/VQA/AirCopBench/images",
    "sftdata/VQA/AVI-math/images-215K",
    "sftdata/VQA/Floodnet/train",
    "sftdata/VQA/LADI/images",
    "sftdata/urbanvideobench/videos",
    "Pointcloud-VQA/AirCopBench",
    "Pointcloud-VQA/AVImath/Pointcloud_215K",
    "Pointcloud-VQA/Floodnet/train",
    "Pointcloud-VQA/LADI/train",
    "Pointcloud-VQA/UrbanVideoBench/train_64",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _marker(cache_root: Path, remote_root: str) -> Path:
    digest = hashlib.sha256(remote_root.encode("utf-8")).hexdigest()[:16]
    return cache_root / ".selfbench-bulk" / f"{digest}.json"


def _download_root(
    cache_root: Path,
    blob_manager: Path,
    remote_root: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    destination = cache_root / remote_root
    marker = _marker(cache_root, remote_root)
    if marker.is_file():
        previous = read_json(marker)
        if previous.get("status") == "completed" and destination.is_dir():
            return {**previous, "reused": True}
    destination.mkdir(parents=True, exist_ok=True)
    log_path = marker.with_suffix(".log")
    environment = os.environ.copy()
    bundled_azcopy = blob_manager.parent.parent / "azcopy"
    if bundled_azcopy.is_file():
        environment["PATH"] = (
            str(bundled_azcopy.parent) + os.pathsep + environment.get("PATH", "")
        )
    started_at = _now()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            [sys.executable, str(blob_manager), "download", remote_root, str(destination)],
            input="y\n",
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_seconds,
            check=False,
            env=environment,
        )
    report = {
        "remote_root": remote_root,
        "destination": str(destination.resolve()),
        "started_at": started_at,
        "finished_at": _now(),
        "status": "completed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "log_path": str(log_path.resolve()),
        "reused": False,
    }
    if completed.returncode:
        raise RuntimeError(f"bulk Blob download failed for {remote_root}")
    write_json(marker, report)
    return report


def mirror_dataset_roots(
    cache_root: Path,
    blob_manager: Path,
    *,
    roots: tuple[str, ...] = DATASET_ROOTS,
    workers: int = 2,
    timeout_seconds: int = 86400,
) -> dict[str, Any]:
    """Download each dataset directory once; AzCopy handles files in bulk."""

    if workers < 1:
        raise ValueError("bulk download workers must be positive")
    cache_root.mkdir(parents=True, exist_ok=True)
    report_path = cache_root / ".selfbench-bulk" / "report.json"
    report: dict[str, Any] = {
        "schema_version": "selfbench-bulk-source-cache-v1",
        "started_at": _now(),
        "cache_root": str(cache_root.resolve()),
        "workers": workers,
        "roots": {},
        "status": "running",
    }
    write_json(report_path, report)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _download_root, cache_root, blob_manager, remote_root, timeout_seconds
            ): remote_root
            for remote_root in roots
        }
        for future in as_completed(futures):
            remote_root = futures[future]
            try:
                report["roots"][remote_root] = future.result()
            except Exception as exc:
                report["roots"][remote_root] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                report["status"] = "failed"
            write_json(report_path, report)
    if report["status"] != "failed":
        report["status"] = "completed"
    report["finished_at"] = _now()
    write_json(report_path, report)
    if report["status"] != "completed":
        failed = [key for key, value in report["roots"].items() if value["status"] == "failed"]
        raise RuntimeError(f"bulk source cache failed for {failed}")
    return report
