"""Strict automatic validation; no human approval stage exists."""

from __future__ import annotations

from collections import Counter

from selfbench.io import read_jsonl, write_json
from selfbench.models import QUESTION_TYPES, StageContext


def validate_rows(
    questions: list[dict],
    answers: list[dict],
    min_support_views: int,
) -> dict:
    errors: list[str] = []
    answer_by_id = {row["qa_id"]: row for row in answers}
    type_counts = Counter()
    for row in questions:
        qa_id = row.get("qa_id", "<missing>")
        subbench = row.get("subbench")
        question_type = row.get("question_type")
        if subbench not in QUESTION_TYPES or question_type not in QUESTION_TYPES[subbench]:
            errors.append(f"{qa_id}: unknown question type")
        else:
            type_counts[question_type] += 1
        options = dict(row.get("options") or {})
        if set(options) != set("ABCD") or len(set(options.values())) != 4:
            errors.append(f"{qa_id}: requires four unique A-D options")
        answer = answer_by_id.get(qa_id)
        if not answer or answer.get("answer") not in options:
            errors.append(f"{qa_id}: invalid or missing answer")
        visual_items = list((row.get("visual_input") or {}).get("items") or [])
        view_ids = {item.get("view_id") for item in visual_items if item.get("view_id")}
        if len(view_ids) < min_support_views:
            errors.append(f"{qa_id}: insufficient 2D support views")
        pointcloud = row.get("pointcloud_input") or {}
        if not pointcloud.get("map_path") or not pointcloud.get("point_queries"):
            errors.append(f"{qa_id}: missing 3D map/query evidence")
        checks = row.get("cross_modal_checks") or {}
        if not checks.get("passed"):
            errors.append(f"{qa_id}: cross-modal fusion did not pass")
        if row.get("llm_answer_check") and not row["llm_answer_check"].get("passed"):
            errors.append(f"{qa_id}: LLM answer check disagrees with fact engine")
    missing_answers = sorted(set(answer_by_id) - {row.get("qa_id") for row in questions})
    errors.extend(f"{qa_id}: answer without question" for qa_id in missing_answers)
    return {
        "ok": not errors,
        "question_count": len(questions),
        "answer_count": len(answers),
        "type_counts": dict(sorted(type_counts.items())),
        "errors": errors,
    }


def run(ctx: StageContext) -> None:
    questions = read_jsonl(ctx.stage_file("qa", "all_questions.jsonl"))
    answers = read_jsonl(ctx.stage_file("qa", "all_answers.jsonl"))
    report = validate_rows(
        questions,
        answers,
        int(ctx.config["thresholds"]["min_support_views"]),
    )
    write_json(ctx.stage_file("validate", "report.json"), report)
    if not report["ok"]:
        preview = "; ".join(report["errors"][:5])
        raise ValueError(f"{ctx.scene.scene_id}: validation failed: {preview}")
