"""Download only assets referenced by a SelfBench manifest."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from selfbench.io import read_jsonl, write_json, write_jsonl


ALLOWED_REMOTE_ROOTS = ("/sftdata/", "/Pointcloud-VQA/")


@dataclass(frozen=True)
class DownloadItem:
    remote: str
    local: Path


def _local_path(remote: str, output_root: Path) -> Path:
    normalized = "/" + remote.strip("/")
    if not normalized.startswith(ALLOWED_REMOTE_ROOTS):
        raise ValueError(f"remote asset is outside allowed roots: {remote}")
    return output_root / normalized.lstrip("/")


def build_download_plan(manifest: Path, output_root: Path) -> list[DownloadItem]:
    items: dict[str, DownloadItem] = {}
    for row in read_jsonl(manifest):
        media = list(row.get("images") or [])
        if row.get("video"):
            media.append(row["video"])
        pointcloud = (row.get("metadata") or {}).get("pointcloud_path")
        if not pointcloud:
            raise ValueError(f"{row.get('scene_id')}: manifest has no pointcloud_path")
        for remote in media + [pointcloud]:
            normalized = "/" + str(remote).strip("/")
            items.setdefault(
                normalized,
                DownloadItem(normalized.lstrip("/"), _local_path(normalized, output_root)),
            )
    return [items[key] for key in sorted(items)]


def _promote_nested_download(path: Path) -> None:
    """Normalize blob_manager's occasional file.ext/file.ext layout."""
    nested = path / path.name
    if not path.is_dir() or not nested.is_file():
        return
    temporary = path.parent / f".{path.name}.promoting"
    nested.replace(temporary)
    path.rmdir()
    temporary.replace(path)


def _rewrite_manifest(manifest: Path, output_manifest: Path, output_root: Path) -> None:
    rows = read_jsonl(manifest)
    for row in rows:
        if row.get("images"):
            row["images"] = [
                str(_local_path(path, output_root).resolve()) for path in row["images"]
            ]
        if row.get("video"):
            row["video"] = str(_local_path(row["video"], output_root).resolve())
        metadata = dict(row.get("metadata") or {})
        metadata["pointcloud_path"] = str(
            _local_path(metadata["pointcloud_path"], output_root).resolve()
        )
        row["metadata"] = metadata
    write_jsonl(output_manifest, rows)


def fetch_manifest_assets(
    manifest: Path,
    output_root: Path,
    output_manifest: Path,
    blob_manager: Path,
    *,
    timeout_seconds: int = 7200,
    source_cache_root: Path | None = None,
) -> dict[str, Any]:
    asset_root = source_cache_root.resolve() if source_cache_root else output_root
    plan = build_download_plan(manifest, asset_root)
    downloaded = []
    reused = []
    failures = []
    environment = os.environ.copy()
    bundled_azcopy = blob_manager.parent.parent / "azcopy"
    if bundled_azcopy.is_file():
        environment["PATH"] = str(bundled_azcopy.parent) + os.pathsep + environment.get("PATH", "")
    for item in plan:
        _promote_nested_download(item.local)
        if item.local.is_file() and item.local.stat().st_size > 0:
            reused.append(str(item.local))
            continue
        if source_cache_root is not None:
            failures.append({
                "remote": item.remote,
                "local": str(item.local),
                "returncode": None,
                "stderr": "asset is missing from the completed bulk source cache",
            })
            continue
        item.local.parent.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            [
                sys.executable, str(blob_manager), "download", item.remote,
                str(item.local.parent),
            ],
            capture_output=True,
            text=True,
            input="y\n",
            timeout=timeout_seconds,
            check=False,
            env=environment,
        )
        _promote_nested_download(item.local)
        if completed.returncode or not item.local.is_file() or item.local.stat().st_size == 0:
            failures.append({
                "remote": item.remote,
                "local": str(item.local),
                "returncode": completed.returncode,
                "stdout": completed.stdout[-2000:],
                "stderr": completed.stderr[-2000:],
            })
        else:
            downloaded.append(str(item.local))
    if not failures:
        _rewrite_manifest(manifest, output_manifest, asset_root)
    report = {
        "source_manifest": str(manifest.resolve()),
        "output_manifest": str(output_manifest.resolve()),
        "output_root": str(output_root.resolve()),
        "asset_count": len(plan),
        "downloaded_count": len(downloaded),
        "reused_count": len(reused),
        "failures": failures,
        "source_cache_root": str(asset_root) if source_cache_root else None,
        "mode": "bulk-cache-index" if source_cache_root else "exact-download",
    }
    write_json(output_manifest.with_suffix(".fetch-report.json"), report)
    if failures:
        raise RuntimeError(f"failed to download {len(failures)} pilot asset(s)")
    return report
