"""Create language metadata because source scenes have no paired language."""

from selfbench.io import read_json, write_json
from selfbench.language import LANGUAGE, require_english_annotation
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
                "Return an English grounded scene summary, English normalized object/region "
                "vocabulary, and English event summaries. Do not invent entities absent "
                "from scene_graph."
            ),
        },
        ctx.stage_dir("summarize"),
    )
    if not str(result.get("summary", "")).strip():
        raise ValueError("LLM metadata response requires a non-empty summary")
    require_english_annotation(result, "scene_summary")
    result["language"] = LANGUAGE
    write_json(ctx.stage_file("summarize", "scene_summary.json"), result)
