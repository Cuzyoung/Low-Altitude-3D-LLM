"""Lift visual entities into 3D and create one cross-modal scene graph."""

from selfbench.io import read_json, write_json
from selfbench.models import StageContext
from selfbench.providers import make_provider


def run(ctx: StageContext) -> None:
    visual = read_json(ctx.stage_file("visual", "metadata.json"))
    reconstruction = read_json(ctx.stage_file("reconstruct", "reconstruction.json"))
    provider = make_provider(ctx.config, "fusion")
    result = provider.invoke(
        "fuse_cross_modal",
        {
            "visual": visual,
            "reconstruction": reconstruction,
            "thresholds": ctx.config["thresholds"],
        },
        ctx.stage_dir("fusion"),
    )
    required = {"map_path", "observers", "entities", "regions", "events", "cross_modal"}
    missing = required - set(result)
    if missing:
        raise ValueError(f"fusion provider response missing: {sorted(missing)}")
    write_json(ctx.stage_file("fusion", "scene_graph.json"), result)
