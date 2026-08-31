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
    required = {
        "map_path", "point_count", "point_order_id", "coordinate_frame",
        "observers", "entities", "regions", "events", "cross_modal",
    }
    missing = required - set(result)
    if missing:
        raise ValueError(f"fusion provider response missing: {sorted(missing)}")
    cross_modal = result.get("cross_modal")
    if not isinstance(cross_modal, dict):
        raise ValueError("fusion provider response cross_modal must be an object")
    provenance = dict(visual.get("input_provenance") or {})
    cross_modal["required_support_views"] = int(
        provenance.get("required_support_views", ctx.config["thresholds"]["min_support_views"])
    )
    cross_modal["media_type"] = provenance.get("media_type", "multi_image")
    result["input_provenance"] = provenance
    write_json(ctx.stage_file("fusion", "scene_graph.json"), result)
