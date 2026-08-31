"""Read-only preflight checks for manifests and external provider commands."""

from __future__ import annotations

import shlex
import shutil
from pathlib import Path
from typing import Any

from selfbench.config import load_config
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
        else:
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
        provider_report[name] = item

    manifest_report = None
    if manifest_path is not None:
        try:
            scenes = load_manifest(manifest_path)
            missing_images = [
                image
                for scene in scenes
                for image in scene.images
                if not Path(image).is_file()
            ]
            if missing_images:
                errors.append(f"manifest: {len(missing_images)} image path(s) do not exist")
            single_view = sum(len(scene.images) < 2 for scene in scenes)
            if single_view:
                warnings.append(
                    f"manifest: {single_view} scene(s) have fewer than two source views"
                )
            manifest_report = {
                "path": str(manifest_path),
                "scene_count": len(scenes),
                "environment_count": len({scene.environment_id for scene in scenes}),
                "image_count": sum(len(scene.images) for scene in scenes),
                "missing_image_count": len(missing_images),
                "single_view_scene_count": single_view,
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
