"""Create a scene manifest from unlabeled image folders."""

from __future__ import annotations

from pathlib import Path

from selfbench.io import slug, stable_hash, write_jsonl
from selfbench.models import IMAGE_SUFFIXES


def _images(path: Path) -> list[Path]:
    return sorted(
        item.resolve()
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    )


def build_manifest(
    input_root: Path,
    output: Path,
    layout: str,
    images_per_scene: int,
    source: str,
) -> list[dict]:
    input_root = input_root.resolve()
    if not input_root.is_dir():
        raise NotADirectoryError(input_root)
    groups: list[tuple[str, list[Path]]] = []
    if layout == "subdirs":
        for directory in sorted(item for item in input_root.iterdir() if item.is_dir()):
            images = _images(directory)
            if images:
                groups.append((directory.name, images))
    elif layout == "flat":
        images = _images(input_root)
        if images_per_scene < 1:
            raise ValueError("--images-per-scene must be positive for flat layout")
        for offset in range(0, len(images), images_per_scene):
            chunk = images[offset:offset + images_per_scene]
            if len(chunk) == images_per_scene:
                groups.append((f"scene-{offset // images_per_scene:06d}", chunk))
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    rows = []
    used = set()
    for name, images in groups:
        relative = "|".join(str(item.relative_to(input_root)) for item in images)
        scene_id = f"{slug(name)}-{stable_hash(relative, 8)}"
        if scene_id in used:
            raise ValueError(f"Duplicate generated scene id: {scene_id}")
        used.add(scene_id)
        rows.append({
            "scene_id": scene_id,
            "environment_id": scene_id,
            "images": [str(item) for item in images],
            "source": source,
            "metadata": {"input_group": name},
        })
    write_jsonl(output, rows)
    return rows
