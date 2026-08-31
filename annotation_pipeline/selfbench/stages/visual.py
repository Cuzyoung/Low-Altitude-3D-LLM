"""Generate image-only objects, regions, captions, and event proposals."""

from selfbench.io import read_json, write_json
from selfbench.models import StageContext
from selfbench.providers import make_provider


REQUIRED_KEYS = {"views", "entities", "regions", "event_candidates"}


def run(ctx: StageContext) -> None:
    scene = read_json(ctx.stage_file("ingest", "scene.json"))
    provider = make_provider(ctx.config, "visual")
    result = provider.invoke("annotate_scene", {"scene": scene}, ctx.stage_dir("visual"))
    missing = REQUIRED_KEYS - set(result)
    if missing:
        raise ValueError(f"visual provider response missing: {sorted(missing)}")
    result["input_provenance"] = {
        "media_type": scene["media_type"],
        "source_video": scene.get("video"),
        "video_frame_manifest": scene.get("video_frame_manifest"),
        "required_support_views": scene["required_support_views"],
    }
    write_json(ctx.stage_file("visual", "metadata.json"), result)
