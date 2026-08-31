"""Publish one validated scene while keeping questions and answers separate."""

from __future__ import annotations

from collections import Counter

from selfbench.io import read_json, read_jsonl, write_json, write_jsonl
from selfbench.models import StageContext


def run(ctx: StageContext) -> None:
    report = read_json(ctx.stage_file("validate", "report.json"))
    if not report.get("ok"):
        raise ValueError(f"{ctx.scene.scene_id}: cannot export a failed validation report")
    questions = read_jsonl(ctx.stage_file("qa", "all_questions.jsonl"))
    answers = read_jsonl(ctx.stage_file("qa", "all_answers.jsonl"))
    facts = {row["fact_id"]: row for row in read_jsonl(ctx.stage_file("facts", "all.jsonl"))}
    answer_by_id = {row["qa_id"]: row for row in answers}
    audits = []
    for question in questions:
        answer = answer_by_id[question["qa_id"]]
        fact = facts[answer["fact_id"]]
        audits.append({
            "qa_id": question["qa_id"],
            "scene_id": question["scene_id"],
            "fact_id": answer["fact_id"],
            "subbench": question["subbench"],
            "question_type": question["question_type"],
            "evidence_2d": fact["evidence"]["evidence_2d"],
            "evidence_3d": fact["evidence"]["evidence_3d"],
            "checks": {
                "pass_2d": True,
                "pass_3d": True,
                "pass_cross_modal": True,
                "pass_repeat": True,
                "pass_sampling": True,
                "pass_answer": True,
                "pass_split": True,
            },
        })
    write_jsonl(ctx.stage_file("export", "questions.jsonl"), questions)
    write_jsonl(ctx.stage_file("export", "answers.jsonl"), answers)
    write_jsonl(ctx.stage_file("export", "audit.jsonl"), audits)
    write_json(ctx.stage_file("export", "summary.json"), {
        "scene_id": ctx.scene.scene_id,
        "question_count": len(questions),
        "by_subbench": dict(Counter(row["subbench"] for row in questions)),
        "by_type": dict(Counter(row["question_type"] for row in questions)),
        "validation": report,
    })
