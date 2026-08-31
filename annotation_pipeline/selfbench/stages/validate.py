"""Strict automatic validation; no human approval stage exists."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from selfbench.io import read_jsonl, write_json
from selfbench.language import LANGUAGE, is_english_annotation
from selfbench.models import QUESTION_TYPES, StageContext
from selfbench.query_contract import read_query_record


def validate_rows(
    questions: list[dict],
    answers: list[dict],
    min_support_views: int,
    require_questions: bool = False,
    language: str = LANGUAGE,
) -> dict:
    errors: list[str] = []
    if require_questions and not questions:
        errors.append("assigned scene has no evidence-eligible questions")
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
        if row.get("language") != language:
            errors.append(f"{qa_id}: language must be {language}")
        if not is_english_annotation(row.get("question", "")):
            errors.append(f"{qa_id}: question contains non-English script")
        options = dict(row.get("options") or {})
        if set(options) != set("ABCD") or len(set(options.values())) != 4:
            errors.append(f"{qa_id}: requires four unique A-D options")
        if not is_english_annotation(options):
            errors.append(f"{qa_id}: options contain non-English script")
        answer = answer_by_id.get(qa_id)
        if not answer or answer.get("answer") not in options:
            errors.append(f"{qa_id}: invalid or missing answer")
        elif answer.get("language") != language:
            errors.append(f"{qa_id}: answer language must be {language}")
        visual_items = list((row.get("visual_input") or {}).get("items") or [])
        view_ids = {item.get("view_id") for item in visual_items if item.get("view_id")}
        checks = row.get("cross_modal_checks") or {}
        required_views = int(checks.get("required_support_views", min_support_views))
        if len(view_ids) < required_views:
            errors.append(f"{qa_id}: insufficient 2D support views")
        pointcloud = row.get("pointcloud_input") or {}
        query_path = pointcloud.get("query_path")
        if not query_path:
            errors.append(f"{qa_id}: missing canonical query_path")
        else:
            try:
                query_record = read_query_record(Path(str(query_path)))
            except (OSError, ValueError) as exc:
                errors.append(f"{qa_id}: invalid canonical query: {exc}")
            else:
                embedded = dict(pointcloud)
                embedded.pop("query_path", None)
                if query_record != embedded:
                    errors.append(f"{qa_id}: embedded query differs from query_path")
                if query_record.get("qa_id") != qa_id:
                    errors.append(f"{qa_id}: canonical query qa_id mismatch")
                if query_record.get("scene_id") != row.get("scene_id"):
                    errors.append(f"{qa_id}: canonical query scene_id mismatch")
                if query_record.get("question") != row.get("question"):
                    errors.append(f"{qa_id}: canonical query question mismatch")
                if query_record.get("options") != options:
                    errors.append(f"{qa_id}: canonical query options mismatch")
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
        require_questions=bool(
            (ctx.scene.metadata or {}).get("question_assignments")
        ),
        language=str(ctx.config["qa"]["language"]),
    )
    write_json(ctx.stage_file("validate", "report.json"), report)
    if not report["ok"]:
        preview = "; ".join(report["errors"][:5])
        raise ValueError(f"{ctx.scene.scene_id}: validation failed: {preview}")
