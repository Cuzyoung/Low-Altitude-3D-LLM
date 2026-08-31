"""Validate a scene record before model work starts."""

from pathlib import Path

from selfbench.io import write_json
from selfbench.models import IMAGE_SUFFIXES, StageContext


def run(ctx: StageContext) -> None:
    missing = [image for image in ctx.scene.images if not Path(image).is_file()]
    invalid = [image for image in ctx.scene.images if Path(image).suffix.lower() not in IMAGE_SUFFIXES]
    minimum = int(ctx.config["thresholds"]["min_support_views"])
    if missing:
        raise FileNotFoundError(f"{ctx.scene.scene_id}: missing images: {missing[:3]}")
    if invalid:
        raise ValueError(f"{ctx.scene.scene_id}: unsupported image files: {invalid[:3]}")
    if len(ctx.scene.images) < minimum:
        raise ValueError(
            f"{ctx.scene.scene_id}: requires at least {minimum} images for cross-modal support"
        )
    write_json(ctx.stage_file("ingest", "scene.json"), ctx.scene.as_dict())
