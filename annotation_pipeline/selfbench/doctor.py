"""Read-only preflight checks for manifests and external provider commands."""

from __future__ import annotations

import shlex
import shutil
import string
from collections import Counter
from pathlib import Path
from typing import Any

from selfbench.assets import balanced_type_targets
from selfbench.config import load_config
from selfbench.models import QUESTION_TYPE_IDS
from selfbench.ply import inspect_ply
from selfbench.runner import load_manifest


def _command_parts(value: str | list[Any]) -> list[str]:
    return shlex.split(value) if isinstance(value, str) else [str(item) for item in value]


def inspect(config_path: Path | None, manifest_path: Path | None = None) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    provider_report: dict[str, Any] = {}
    try:
        config = load_config(config_path)
    except Exception as exc:
        return {
            "ok": False,
            "errors": [f"config: {type(exc).__name__}: {exc}"],
            "warnings": [],
            "providers": {},
            "manifest": None,
        }

    for name, provider in config["providers"].items():
        backend = provider.get("backend", "demo")
        item: dict[str, Any] = {"backend": backend, "ready": True}
        if backend == "demo":
            item["note"] = "contract smoke only; does not run a real model"
            warnings.append(f"providers.{name}: demo backend")
        elif backend == "command":
            command = _command_parts(provider["command"])
            executable = command[0]
            resolved = shutil.which(executable)
            if resolved is None and Path(executable).is_file():
                resolved = str(Path(executable).resolve())
            if resolved is None:
                errors.append(f"providers.{name}: executable not found: {executable}")
                item["ready"] = False
            item["executable"] = resolved
            missing_files = []
            for token in command[1:]:
                if "{" in token or not token.lower().endswith(".py"):
                    continue
                candidate = Path(token).expanduser()
                if not candidate.is_file():
                    missing_files.append(str(candidate))
            if missing_files:
                errors.append(f"providers.{name}: adapter file not found: {missing_files}")
                item["ready"] = False
            item["adapter_files_missing"] = missing_files
        else:
            item["url"] = provider["url"]
            item["note"] = "persistent service endpoint; doctor does not load the model"
        provider_report[name] = item

    manifest_report = None
    if manifest_path is not None:
        try:
            scenes = load_manifest(manifest_path)
            missing_media = [
                value
                for scene in scenes
                for value in (*scene.images, *((scene.video,) if scene.video else ()))
                if not Path(value).is_file()
            ]
            if missing_media:
                errors.append(f"manifest: {len(missing_media)} media path(s) do not exist")
            single_view = sum(len(scene.images) == 1 for scene in scenes)
            video_scenes = sum(scene.video is not None for scene in scenes)
            if video_scenes:
                for executable in ("ffmpeg", "ffprobe"):
                    if shutil.which(executable) is None:
                        errors.append(f"manifest: video input requires {executable}")
            pointclouds = []
            missing_pointclouds = []
            invalid_pointclouds = []
            sidecars = 0
            assignment_type_ids = []
            initial_asset_manifest = False
            balance_contract = False
            replacement_manifest = False
            shard_metadata: list[dict[str, Any]] = []
            assignment_ids: list[str] = []
            expects_pointcloud = any(
                "pointcloud_path" in (scene.metadata or {})
                or (scene.metadata or {}).get("initial_asset_version")
                for scene in scenes
            )
            for scene in scenes:
                metadata = scene.metadata or {}
                initial_asset_manifest = initial_asset_manifest or bool(
                    metadata.get("initial_asset_version")
                )
                balance_contract = balance_contract or bool(
                    metadata.get("assignment_balance_contract")
                )
                replacement_manifest = replacement_manifest or bool(
                    metadata.get("replacement_policy")
                )
                if metadata.get("production_shard_contract"):
                    shard_metadata.append(metadata)
                raw_pointcloud = str(metadata.get("pointcloud_path", "")).strip()
                if not raw_pointcloud:
                    if expects_pointcloud:
                        missing_pointclouds.append(f"{scene.scene_id}:<unset>")
                    continue
                pointcloud = Path(raw_pointcloud)
                if not pointcloud.is_file():
                    missing_pointclouds.append(str(pointcloud))
                else:
                    try:
                        pointclouds.append(inspect_ply(pointcloud))
                    except ValueError as exc:
                        invalid_pointclouds.append(str(exc))
                explicit_sidecar = metadata.get("reconstruction_sidecar")
                candidates = [Path(explicit_sidecar)] if explicit_sidecar else [
                    pointcloud.with_suffix(".reconstruction.json"),
                    pointcloud.with_suffix(".sidecar.json"),
                ]
                sidecars += int(any(path.is_file() for path in candidates))
                assignments = list(metadata.get("question_assignments") or [])
                assignment_ids.extend(str(item.get("assignment_id", "")) for item in assignments)
                assignment_type_ids.extend(
                    str(item.get("question_type_id", "")) for item in assignments
                )
            if missing_pointclouds:
                errors.append(
                    f"manifest: {len(missing_pointclouds)} pointcloud path(s) do not exist"
                )
            if invalid_pointclouds:
                errors.append(f"manifest: {len(invalid_pointclouds)} invalid PLY file(s)")
            unknown_types = sorted(set(assignment_type_ids) - set(QUESTION_TYPE_IDS))
            if unknown_types:
                errors.append(f"manifest: unknown assignment type IDs: {unknown_types}")
            assignment_counts = Counter(assignment_type_ids)
            assignment_targets = None
            assignment_variance = None
            production_shard = bool(shard_metadata)
            production_shard_report = None
            if production_shard:
                if len(shard_metadata) != len(scenes):
                    errors.append("manifest: production shard contract is missing from some scenes")
                contracts = {str(item.get("production_shard_contract")) for item in shard_metadata}
                ledger_ids = {str(item.get("production_ledger_id")) for item in shard_metadata}
                digests = {str(item.get("production_ledger_sha256")) for item in shard_metadata}
                shard_ids = {str(item.get("production_shard_id")) for item in shard_metadata}
                parent_scene_counts = {
                    int(item.get("production_parent_scene_count", 0)) for item in shard_metadata
                }
                parent_assignment_counts = {
                    int(item.get("production_parent_assignment_count", 0)) for item in shard_metadata
                }
                parent_targets_values = {
                    tuple(sorted((item.get("production_parent_type_targets") or {}).items()))
                    for item in shard_metadata
                }
                if contracts != {"parent-ledger-v1"}:
                    errors.append(f"manifest: unsupported production shard contract: {sorted(contracts)}")
                if any(len(values) != 1 for values in (
                    ledger_ids, digests, parent_scene_counts,
                    parent_assignment_counts, parent_targets_values,
                )):
                    errors.append("manifest: production shard metadata is inconsistent across scenes")
                if not shard_ids or "" in shard_ids:
                    errors.append("manifest: production shard IDs are empty")
                digest = next(iter(digests), "")
                if len(digest) != 64 or any(character not in string.hexdigits for character in digest):
                    errors.append("manifest: production ledger SHA-256 is invalid")
                parent_targets = dict(next(iter(parent_targets_values), ()))
                if set(parent_targets) != set(QUESTION_TYPE_IDS):
                    errors.append("manifest: production parent type target keys are incomplete")
                elif any(
                    not isinstance(value, int) or value < 0 for value in parent_targets.values()
                ):
                    errors.append("manifest: production parent type targets are invalid")
                parent_assignment_count = next(iter(parent_assignment_counts), 0)
                parent_scene_count = next(iter(parent_scene_counts), 0)
                if parent_assignment_count != parent_scene_count * 2:
                    errors.append("manifest: production parent scene/assignment counts disagree")
                if parent_targets and sum(parent_targets.values()) != parent_assignment_count:
                    errors.append("manifest: production parent type targets do not sum to the ledger")
                if any(assignment_counts[key] > parent_targets.get(key, 0) for key in assignment_counts):
                    errors.append("manifest: shard assignment count exceeds its parent type target")
                if not all(assignment_ids) or len(assignment_ids) != len(set(assignment_ids)):
                    errors.append("manifest: production shard assignment IDs are empty or duplicated")
                if len(assignment_ids) != len(scenes) * 2:
                    errors.append("manifest: production shard must carry exactly two assignments per scene")
                production_shard_report = {
                    "contract": next(iter(contracts), None),
                    "shard_id": next(iter(shard_ids), None) if len(shard_ids) == 1 else None,
                    "shard_ids": sorted(shard_ids),
                    "ledger_id": next(iter(ledger_ids), None),
                    "ledger_sha256": digest or None,
                    "parent_scene_count": parent_scene_count,
                    "parent_assignment_count": parent_assignment_count,
                    "parent_type_targets": dict(sorted(parent_targets.items())),
                }
            balance_required = (
                balance_contract
                or (initial_asset_manifest and len(scenes) in {15, 50, 1500})
            ) and not replacement_manifest and not production_shard
            if balance_required:
                assignment_targets = balanced_type_targets(len(scenes), int(config["seed"]))
                if assignment_counts != Counter(assignment_targets):
                    errors.append(
                        "manifest: initial-asset minor-type quotas are not minimum-variance; "
                        f"target={assignment_targets}, found={dict(sorted(assignment_counts.items()))}"
                    )
                values = [assignment_counts[type_id] for type_id in QUESTION_TYPE_IDS]
                mean = sum(values) / len(values)
                assignment_variance = sum(
                    (value - mean) ** 2 for value in values
                ) / len(values)
            if pointclouds and sidecars < len(pointclouds):
                warnings.append(
                    f"manifest: {len(pointclouds) - sidecars} pointcloud(s) have no reconstruction sidecar; "
                    "MapAnything rerun is required for pixel-to-point fusion"
                )
            manifest_report = {
                "path": str(manifest_path),
                "scene_count": len(scenes),
                "environment_count": len({scene.environment_id for scene in scenes}),
                "image_count": sum(len(scene.images) for scene in scenes),
                "video_scene_count": video_scenes,
                "single_image_scene_count": single_view,
                "multi_image_scene_count": sum(len(scene.images) > 1 for scene in scenes),
                "missing_media_count": len(missing_media),
                "missing_image_count": len(missing_media),
                "single_view_scene_count": single_view,
                "pointcloud_count": len(pointclouds),
                "missing_pointcloud_count": len(missing_pointclouds),
                "invalid_pointcloud_count": len(invalid_pointclouds),
                "pointcloud_sidecar_count": sidecars,
                "point_count_min": min((item["point_count"] for item in pointclouds), default=0),
                "point_count_max": max((item["point_count"] for item in pointclouds), default=0),
                "assignment_count": len(assignment_type_ids),
                "assignment_type_count": len(set(assignment_type_ids)),
                "assignment_target_by_type_id": assignment_targets,
                "assignment_by_type_id": dict(sorted(assignment_counts.items())),
                "assignment_minor_type_min": min(assignment_counts.values(), default=0),
                "assignment_minor_type_max": max(assignment_counts.values(), default=0),
                "assignment_minor_type_population_variance": assignment_variance,
                "production_shard": production_shard_report,
            }
        except Exception as exc:
            errors.append(f"manifest: {type(exc).__name__}: {exc}")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "providers": provider_report,
        "manifest": manifest_report,
    }
