"""Turn verified facts into modality-neutral four-option QA records."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from selfbench.io import read_json, read_jsonl, stable_hash, write_jsonl
from selfbench.language import LANGUAGE, is_english_annotation
from selfbench.models import QUESTION_TYPE_ID_BY_NAME, QUESTION_TYPES, SUBBENCHES, StageContext
from selfbench.providers import make_provider
from selfbench.query_contract import SCHEMA_VERSION, file_sha256, write_query_record


def _build_question(
    fact: dict[str, Any],
    graph: dict[str, Any],
    seed: int,
    query_root: Path,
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
    query_roles: dict[str, dict[str, Any]] = {}
    for entity_id in fact["entity_ids"]:
        if entity_id not in entity_map:
            continue
        item = entity_map[entity_id]
        role = str(item.get("query_label", "")).strip()
        if not role:
            raise ValueError(f"{qa_id}: entity {entity_id} has no query_label")
        if role == "O":
            raise ValueError(f"{qa_id}: entity {entity_id} illegally uses reserved observer role O")
        if role in query_roles:
            raise ValueError(f"{qa_id}: duplicate query role {role}")
        query_roles[role] = {
            "entity_id": entity_id,
            "point_index_path": str(Path(item["point_query"]).resolve()),
        }
    for region_id in fact["region_ids"]:
        if region_id not in region_map:
            continue
        item = region_map[region_id]
        role = str(item.get("query_label", "")).strip()
        if not role:
            raise ValueError(f"{qa_id}: region {region_id} has no query_label")
        if role == "O":
            raise ValueError(f"{qa_id}: region {region_id} illegally uses reserved observer role O")
        if role in query_roles:
            raise ValueError(f"{qa_id}: duplicate query role {role}")
        query_roles[role] = {
            "region_id": region_id,
            "point_index_path": str(Path(item["point_query"]).resolve()),
        }
    observer_id = fact.get("observer_id")
    if observer_id:
        if "O" in query_roles:
            raise ValueError(f"{qa_id}: observer role O collides with a point query")
        observer_map = {item["observer_id"]: item for item in graph["observers"]}
        if observer_id not in observer_map:
            raise ValueError(f"{qa_id}: unknown observer {observer_id}")
        observer = observer_map[observer_id]
        query_roles["O"] = {
            "observer_id": observer_id,
            "coordinate": observer["position"],
            "forward_vector": observer["forward"],
            "up_vector": observer["up"],
        }
    map_path = Path(graph["map_path"]).resolve()
    query_record = {
        "schema_version": SCHEMA_VERSION,
        "language": LANGUAGE,
        "qa_id": qa_id,
        "scene_id": fact["scene_id"],
        "map_path": str(map_path),
        "map_digest": file_sha256(map_path),
        "point_count": int(graph["point_count"]),
        "point_order_id": str(graph["point_order_id"]),
        "coordinate_frame": str(graph["coordinate_frame"]),
        "queries": query_roles,
        "question": fact["question"],
        "options": options,
    }
    query_path = query_root / f"{qa_id}.json"
    write_query_record(query_path, query_record)
    question = {
        "qa_id": qa_id,
        "language": LANGUAGE,
        "scene_id": fact["scene_id"],
        "subbench": fact["subbench"],
        "question_type": fact["question_type"],
        "visual_input": fact["evidence"]["evidence_2d"],
        "pointcloud_input": {
            **query_record,
            "query_path": str(query_path),
        },
        "question": fact["question"],
        "options": options,
        "cross_modal_checks": fact["evidence"]["cross_modal_checks"],
    }
    answer_row = {
        "qa_id": qa_id,
        "language": LANGUAGE,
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
    query_root = ctx.stage_dir("qa") / "queries"
    pairs = [_build_question(fact, graph, seed, query_root) for fact in facts]
    questions = [item[0] for item in pairs]
    answers = [item[1] for item in pairs]
    bucket = int(stable_hash(ctx.scene.environment_id, 8), 16) / float(16 ** 8)
    split = "train" if bucket < 0.6875 else ("validation" if bucket < 0.84375 else "test")
    for row in questions + answers:
        row["environment_id"] = ctx.scene.environment_id
        row["split"] = split
        row["question_type_id"] = QUESTION_TYPE_ID_BY_NAME[row["question_type"]]
    assignment_plan = list((ctx.scene.metadata or {}).get("question_assignments") or [])
    if assignment_plan:
        for row in questions:
            row["scene_assignment_plan"] = assignment_plan

    qa_config = ctx.config["qa"]
    if qa_config.get("rewrite_with_llm") and questions:
        provider = make_provider(ctx.config, "llm")
        rewrite_rows = [
            {
                "qa_id": row["qa_id"],
                "question": row["question"],
                "options": row["options"],
            }
            for row in questions
        ]
        result = provider.invoke(
            "rewrite_qa",
            {
                "questions": rewrite_rows,
                "instruction": (
                    "Rewrite only the question wording in English. Preserve qa_id, semantics, "
                    "query labels, and all answer options. Do not mention image or point cloud."
                ),
            },
            ctx.stage_dir("qa"),
        )
        rewrites = dict(result.get("questions") or {})
        for row in questions:
            replacement = str(rewrites.get(row["qa_id"], "")).strip()
            if replacement and is_english_annotation(replacement):
                row["question"] = replacement
                row["llm_rewrite"] = {"accepted": True, "language": LANGUAGE}
            elif replacement:
                row["llm_rewrite"] = {
                    "accepted": False,
                    "reason": "non_english_script",
                    "fallback": "deterministic_english_template",
                }

    if qa_config.get("llm_answer_check") and questions:
        provider = make_provider(ctx.config, "llm")
        answer_map = {row["qa_id"]: row["answer"] for row in answers}
        review_rows = [
            {
                "qa_id": row["qa_id"],
                "question": row["question"],
                "options": row["options"],
                "answer": answer_map[row["qa_id"]],
            }
            for row in questions
        ]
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

    for row in questions:
        pointcloud = dict(row["pointcloud_input"])
        query_path = Path(pointcloud.pop("query_path"))
        pointcloud["question"] = row["question"]
        pointcloud["options"] = row["options"]
        write_query_record(query_path, pointcloud)
        row["pointcloud_input"] = {**pointcloud, "query_path": str(query_path)}

    for subbench in SUBBENCHES:
        subbench_rows = [row for row in questions if row["subbench"] == subbench]
        write_jsonl(ctx.stage_dir("qa") / subbench / "all.jsonl", subbench_rows)
        for question_type in QUESTION_TYPES[subbench]:
            rows = grouped.get((subbench, question_type), [])
            write_jsonl(ctx.stage_dir("qa") / subbench / f"{question_type}.jsonl", rows)
    write_jsonl(ctx.stage_file("qa", "all_questions.jsonl"), questions)
    write_jsonl(ctx.stage_file("qa", "all_answers.jsonl"), answers)
