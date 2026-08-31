"""Read-only preflight checks for manifests and external provider commands."""

from __future__ import annotations

import shlex
import shutil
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
            balance_required = (
                balance_contract
                or (initial_asset_manifest and len(scenes) in {15, 50, 1500})
            ) and not replacement_manifest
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
