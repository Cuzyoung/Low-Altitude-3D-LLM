"""Normalize single-image, multi-image, or video input before model work."""

from pathlib import Path

from selfbench.io import write_json
from selfbench.media import extract_video_frames
from selfbench.models import IMAGE_SUFFIXES, VIDEO_SUFFIXES, StageContext


def run(ctx: StageContext) -> None:
    input_config = ctx.config["inputs"]
    scene = ctx.scene.as_dict()
    if ctx.scene.video:
        video = Path(ctx.scene.video)
        if video.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(f"{ctx.scene.scene_id}: unsupported video file: {video}")
        images, frame_manifest = extract_video_frames(
            video,
            ctx.stage_dir("ingest") / "video_frames",
            ctx.scene.video_frame_indices,
            int(input_config["video_frame_count"]),
            int(input_config["video_timeout_seconds"]),
        )
        media_type = "video"
        minimum = int(input_config["video_min_support_views"])
        scene["images"] = images
        scene["video_frame_manifest"] = frame_manifest
    else:
        images = list(ctx.scene.images)
        media_type = "single_image" if len(images) == 1 else "multi_image"
        minimum = int(input_config[f"{media_type}_min_support_views"])
    missing = [image for image in images if not Path(image).is_file()]
    invalid = [image for image in images if Path(image).suffix.lower() not in IMAGE_SUFFIXES]
    if missing:
        raise FileNotFoundError(f"{ctx.scene.scene_id}: missing images: {missing[:3]}")
    if invalid:
        raise ValueError(f"{ctx.scene.scene_id}: unsupported image files: {invalid[:3]}")
    if len(images) < minimum:
        raise ValueError(
            f"{ctx.scene.scene_id}: {media_type} requires at least {minimum} support view(s)"
        )
    scene["media_type"] = media_type
    scene["required_support_views"] = minimum
    write_json(ctx.stage_file("ingest", "scene.json"), scene)
