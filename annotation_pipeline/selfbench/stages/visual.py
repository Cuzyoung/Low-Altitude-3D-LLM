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
    write_json(ctx.stage_file("visual", "metadata.json"), result)
