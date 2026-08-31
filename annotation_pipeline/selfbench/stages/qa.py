"""Turn verified facts into modality-neutral four-option QA records."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from selfbench.io import read_json, read_jsonl, stable_hash, write_jsonl
from selfbench.models import QUESTION_TYPES, SUBBENCHES, StageContext
from selfbench.providers import make_provider


def _build_question(
    fact: dict[str, Any],
    graph: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    qa_id = "qa-" + stable_hash(f"{fact['scene_id']}|{fact['fact_id']}")
    choices = list(fact["choices"])
    rng = random.Random(seed ^ int(stable_hash(qa_id, 8), 16))
    rng.shuffle(choices)
    options = {letter: item["text"] for letter, item in zip("ABCD", choices)}
    answer = next(
        letter
        for letter, item in zip("ABCD", choices)
        if item["value"] == fact["answer_value"]
    )
    entity_map = {item["entity_id"]: item for item in graph["entities"]}
    region_map = {item["region_id"]: item for item in graph["regions"]}
    query_roles = {
        entity_id: entity_map[entity_id].get("query_label")
        for entity_id in fact["entity_ids"]
        if entity_id in entity_map
    }
    query_roles.update({
        region_id: region_map[region_id].get("query_label")
        for region_id in fact["region_ids"]
        if region_id in region_map
    })
    question = {
        "qa_id": qa_id,
        "scene_id": fact["scene_id"],
        "subbench": fact["subbench"],
        "question_type": fact["question_type"],
        "visual_input": fact["evidence"]["evidence_2d"],
        "pointcloud_input": {
            **fact["evidence"]["evidence_3d"],
            "query_roles": query_roles,
        },
        "question": fact["question"],
        "options": options,
        "cross_modal_checks": fact["evidence"]["cross_modal_checks"],
    }
    answer_row = {
        "qa_id": qa_id,
        "scene_id": fact["scene_id"],
        "fact_id": fact["fact_id"],
        "answer": answer,
        "answer_value": fact["answer_value"],
        "subbench": fact["subbench"],
        "question_type": fact["question_type"],
    }
    return question, answer_row


def run(ctx: StageContext) -> None:
    facts = read_jsonl(ctx.stage_file("facts", "all.jsonl"))
    graph = read_json(ctx.stage_file("fusion", "scene_graph.json"))
    seed = int(ctx.config["seed"])
    pairs = [_build_question(fact, graph, seed) for fact in facts]
    questions = [item[0] for item in pairs]
    answers = [item[1] for item in pairs]
    bucket = int(stable_hash(ctx.scene.environment_id, 8), 16) / float(16 ** 8)
    split = "train" if bucket < 0.6875 else ("validation" if bucket < 0.84375 else "test")
    for row in questions + answers:
        row["environment_id"] = ctx.scene.environment_id
        row["split"] = split

    qa_config = ctx.config["qa"]
    if qa_config.get("rewrite_with_llm") and questions:
        provider = make_provider(ctx.config, "llm")
        result = provider.invoke(
            "rewrite_qa",
            {
                "questions": questions,
                "instruction": (
                    "Rewrite only the question wording. Preserve qa_id, semantics, query labels, "
                    "and all answer options. Do not mention image or point cloud."
                ),
            },
            ctx.stage_dir("qa"),
        )
        rewrites = dict(result.get("questions") or {})
        for row in questions:
            replacement = str(rewrites.get(row["qa_id"], "")).strip()
            if replacement:
                row["question"] = replacement

    if qa_config.get("llm_answer_check") and questions:
        provider = make_provider(ctx.config, "llm")
        answer_map = {row["qa_id"]: row["answer"] for row in answers}
        review_rows = [{**row, "answer": answer_map[row["qa_id"]]} for row in questions]
        result = provider.invoke("answer_check", {"questions": review_rows}, ctx.stage_dir("qa"))
        candidate = dict(result.get("answers") or {})
        for row in questions:
            row["llm_answer_check"] = {
                "candidate": candidate.get(row["qa_id"]),
                "passed": candidate.get(row["qa_id"]) == answer_map[row["qa_id"]],
            }

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in questions:
        grouped[(row["subbench"], row["question_type"])].append(row)
    maximum = int(qa_config.get("max_per_type_per_scene", 0))
    if maximum > 0:
        grouped = {key: rows[:maximum] for key, rows in grouped.items()}
        allowed = {row["qa_id"] for rows in grouped.values() for row in rows}
        questions = [row for row in questions if row["qa_id"] in allowed]
        answers = [row for row in answers if row["qa_id"] in allowed]

    for subbench in SUBBENCHES:
        subbench_rows = [row for row in questions if row["subbench"] == subbench]
        write_jsonl(ctx.stage_dir("qa") / subbench / "all.jsonl", subbench_rows)
        for question_type in QUESTION_TYPES[subbench]:
            rows = grouped.get((subbench, question_type), [])
            write_jsonl(ctx.stage_dir("qa") / subbench / f"{question_type}.jsonl", rows)
    write_jsonl(ctx.stage_file("qa", "all_questions.jsonl"), questions)
    write_jsonl(ctx.stage_file("qa", "all_answers.jsonl"), answers)
