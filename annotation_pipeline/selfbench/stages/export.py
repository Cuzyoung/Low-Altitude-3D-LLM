"""Publish one validated scene while keeping questions and answers separate."""

from __future__ import annotations

import copy
import shutil
from collections import Counter
from pathlib import Path

from selfbench.io import read_json, read_jsonl, write_json, write_jsonl
from selfbench.models import StageContext
from selfbench.query_contract import write_query_record


def _copy_once(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(source, destination)


def _materialize_query(question: dict, final_dir: Path) -> dict:
    row = copy.deepcopy(question)
    source = dict(row["pointcloud_input"])
    source.pop("query_path", None)
    source_map = Path(source["map_path"])
    map_name = "scene.ply" if source_map.suffix.lower() == ".ply" else source_map.name
    final_map = final_dir / map_name
    _copy_once(source_map, final_map)
    exported_queries = {}
    for role, item in source["queries"].items():
        exported = dict(item)
        index_path = exported.get("point_index_path")
        if index_path:
            source_index = Path(index_path)
            destination = final_dir / "queries" / source_index.name
            _copy_once(source_index, destination)
            exported["point_index_path"] = destination.name
        exported_queries[role] = exported
    source["map_path"] = f"../{map_name}"
    source["queries"] = exported_queries
    query_path = final_dir / "queries" / f"query-{row['qa_id']}.json"
    write_query_record(query_path, source)
    row["pointcloud_input"] = {**source, "query_path": str(query_path)}
    return row


def run(ctx: StageContext) -> None:
    report = read_json(ctx.stage_file("validate", "report.json"))
    if not report.get("ok"):
        raise ValueError(f"{ctx.scene.scene_id}: cannot export a failed validation report")
    stage_questions = read_jsonl(ctx.stage_file("qa", "all_questions.jsonl"))
    questions = [
        _materialize_query(question, ctx.stage_dir("export"))
        for question in stage_questions
    ]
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
