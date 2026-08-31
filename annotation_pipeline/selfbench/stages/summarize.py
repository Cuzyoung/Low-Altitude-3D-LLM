"""Create language metadata because source scenes have no paired language."""

from selfbench.io import read_json, write_json
from selfbench.models import StageContext
from selfbench.providers import make_provider


def run(ctx: StageContext) -> None:
    graph = read_json(ctx.stage_file("fusion", "scene_graph.json"))
    visual = read_json(ctx.stage_file("visual", "metadata.json"))
    provider = make_provider(ctx.config, "llm")
    result = provider.invoke(
        "summarize_scene",
        {
            "scene_graph": graph,
            "visual_caption": visual.get("caption"),
            "instruction": (
                "Return a grounded scene summary, normalized object/region vocabulary, "
                "and event summaries. Do not invent entities absent from scene_graph."
            ),
        },
        ctx.stage_dir("summarize"),
    )
    if not str(result.get("summary", "")).strip():
        raise ValueError("LLM metadata response requires a non-empty summary")
    write_json(ctx.stage_file("summarize", "scene_summary.json"), result)
