"""Build one scene-level point cloud from all input images."""

from selfbench.io import read_json, write_json
from selfbench.models import StageContext
from selfbench.providers import make_provider


def run(ctx: StageContext) -> None:
    scene = read_json(ctx.stage_file("ingest", "scene.json"))
    provider = make_provider(ctx.config, "reconstruction")
    result = provider.invoke("reconstruct_scene", {"scene": scene}, ctx.stage_dir("reconstruct"))
    for key in (
        "map_path", "point_count", "point_order_id", "coordinate_frame",
        "views", "primary_repeat",
    ):
        if key not in result:
            raise ValueError(f"reconstruction provider response missing: {key}")
    if isinstance(result["point_count"], bool) or int(result["point_count"]) < 1:
        raise ValueError("reconstruction point_count must be a positive integer")
    write_json(ctx.stage_file("reconstruct", "reconstruction.json"), result)
