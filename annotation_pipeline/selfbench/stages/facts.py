"""Build deterministic facts for all eligible Situated, Scene, and Event tasks."""

from __future__ import annotations

import itertools
import math
from typing import Any

from selfbench.io import read_json, stable_hash, write_jsonl
from selfbench.models import StageContext, SUBBENCHES


DIRECTION_TEXT = {
    "front": "in front",
    "right": "to the right",
    "back": "behind",
    "left": "to the left",
}
EVENT_TYPES = (
    "pedestrian_unsafe_position",
    "pedestrian_safe_position",
    "vehicle_rule_violation",
    "crosswalk_obstruction",
    "traffic_congestion",
    "construction_activity",
    "normal_traffic",
    "flood_affected_infrastructure",
    "pedestrian_ground_context",
    "vehicle_ground_context",
    "infrastructure_ground_context",
    "vegetation_ground_context",
    "object_region_context",
)
SEVERITIES = ("low", "medium", "high", "critical")


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _sub(a: list[float], b: list[float]) -> list[float]:
    return [x - y for x, y in zip(a, b)]


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _norm(value: list[float]) -> float:
    return math.sqrt(max(1e-12, _dot(value, value)))


def _unit(value: list[float]) -> list[float]:
    size = _norm(value)
    return [item / size for item in value]


def _distance(a: list[float], b: list[float]) -> float:
    return _norm(_sub(a, b))


def _direction(origin: list[float], target: list[float], observer: dict[str, Any]) -> str:
    delta = _sub(target, origin)
    forward = _unit(observer["forward"])
    right = _unit(_cross(forward, observer["up"]))
    horizontal_forward = _dot(delta, forward)
    horizontal_right = _dot(delta, right)
    if abs(horizontal_forward) >= abs(horizontal_right):
        return "front" if horizontal_forward >= 0 else "back"
    return "right" if horizontal_right >= 0 else "left"


def _entity_text(entity: dict[str, Any]) -> str:
    return f"Object {entity['query_label']}"


def _region_text(region: dict[str, Any]) -> str:
    return f"Region {region['query_label']}"


def _choice(value: str, text: str) -> dict[str, str]:
    return {"value": str(value), "text": str(text)}


def _evidence(
    graph: dict[str, Any],
    entity_ids: list[str],
    region_ids: list[str],
    observer_id: str | None,
) -> dict[str, Any]:
    entities = {item["entity_id"]: item for item in graph["entities"]}
    regions = {item["region_id"]: item for item in graph["regions"]}
    visual_rows = []
    point_queries = []
    selected_items = []
    for entity_id in entity_ids:
        item = entities[entity_id]
        selected_items.append(item)
        visual_rows.extend(item.get("image_evidence", []))
        point_queries.append(item["point_query"])
    for region_id in region_ids:
        item = regions[region_id]
        selected_items.append(item)
        visual_rows.extend(item.get("image_evidence", []))
        point_queries.append(item["point_query"])
    unique_visual = []
    seen = set()
    for row in visual_rows:
        key = (row.get("view_id"), row.get("image"), str(row.get("bbox")), row.get("mask"))
        if key not in seen:
            seen.add(key)
            unique_visual.append(row)
    item_checks = [dict(item.get("cross_modal") or {}) for item in selected_items]
    graph_checks = dict(graph["cross_modal"])
    graph_checks["passed"] = bool(graph_checks.get("passed")) and all(
        check.get("passed") for check in item_checks
    )
    graph_checks["evidence_item_count"] = len(selected_items)
    if item_checks:
        graph_checks["support_views"] = min(
            int(check.get("support_view_count", len(check.get("support_views") or [])))
            for check in item_checks
        )
        for key in ("projection_precision", "mask_coverage"):
            values = [float(check[key]) for check in item_checks if check.get(key) is not None]
            if values:
                graph_checks[key] = min(values)
    return {
        "evidence_2d": {"items": unique_visual},
        "evidence_3d": {
            "map_path": graph["map_path"],
            "point_queries": point_queries,
            "entity_ids": entity_ids,
            "region_ids": region_ids,
            "observer_id": observer_id,
        },
        "cross_modal_checks": graph_checks,
    }


def _fact(
    graph: dict[str, Any],
    subbench: str,
    question_type: str,
    question: str,
    choices: list[dict[str, str]],
    answer_value: str,
    entity_ids: list[str],
    region_ids: list[str],
    observer_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    values = [row["value"] for row in choices]
    texts = [row["text"] for row in choices]
    if len(choices) != 4 or len(set(values)) != 4 or len(set(texts)) != 4:
        raise ValueError(f"{question_type}: choices must contain four unique values/texts")
    if answer_value not in values:
        raise ValueError(f"{question_type}: answer is absent from choices")
    fact_id = "fact-" + stable_hash(
        f"{graph['scene_id']}|{question_type}|{answer_value}|{'|'.join(values)}"
    )
    return {
        "fact_id": fact_id,
        "language": "en",
        "scene_id": graph["scene_id"],
        "subbench": subbench,
        "question_type": question_type,
        "question": question,
        "choices": choices,
        "answer_value": answer_value,
        "entity_ids": entity_ids,
        "region_ids": region_ids,
        "observer_id": observer_id,
        "details": details or {},
        "evidence": _evidence(graph, entity_ids, region_ids, observer_id),
    }


def _numeric_choices(correct: int) -> list[dict[str, str]]:
    candidates = [correct, correct + 1, max(0, correct - 1), correct + 2, max(0, correct - 2)]
    values = []
    for item in candidates:
        if item not in values:
            values.append(item)
        if len(values) == 4:
            break
    while len(values) < 4:
        values.append(max(values) + 1)
    return [_choice(str(value), str(value)) for value in values]


def _event_choices(correct: str) -> list[dict[str, str]]:
    values = [correct] + [value for value in EVENT_TYPES if value != correct]
    return [_choice(value, value.replace("_", " ")) for value in values[:4]]


def build_facts(graph: dict[str, Any]) -> list[dict[str, Any]]:
    all_entities = list(graph["entities"])
    regions = list(graph["regions"])
    observers = list(graph["observers"])
    if not all_entities or not observers:
        return []
    entities = all_entities[:4]
    regions = regions[:4]
    observer = observers[0]
    observer_pos = observer["position"]
    entity_by_id = {item["entity_id"]: item for item in entities}
    all_entity_by_id = {item["entity_id"]: item for item in all_entities}
    region_by_id = {item["region_id"]: item for item in regions}
    entity_choices = [_choice(item["entity_id"], _entity_text(item)) for item in entities]
    region_choices = [_choice(item["region_id"], _region_text(item)) for item in regions]
    facts: list[dict[str, Any]] = []

    target = entities[0]
    direction = _direction(observer_pos, target["centroid"], observer)
    facts.append(_fact(
        graph, "situated", "situated_clock_direction",
        f"What is the primary direction of {_entity_text(target)} relative to observer O?",
        [_choice(key, text) for key, text in DIRECTION_TEXT.items()],
        direction, [target["entity_id"]], [], observer["observer_id"],
    ))

    if len(entities) == 4:
        nearest = min(entities, key=lambda item: _distance(observer_pos, item["centroid"]))
        facts.append(_fact(
            graph, "situated", "situated_distance_choice",
            "Which of the marked objects A-D is closest to observer O?",
            entity_choices, nearest["entity_id"],
            [item["entity_id"] for item in entities], [], observer["observer_id"],
        ))

    if len(entities) >= 3:
        ordered = sorted(entities[:3], key=lambda item: _distance(observer_pos, item["centroid"]))
        correct_order = ">".join(item["entity_id"] for item in ordered)
        permutations = list(itertools.permutations(entities[:3]))
        correct_permutation = tuple(ordered)
        selected_permutations = [correct_permutation] + [
            permutation for permutation in permutations if permutation != correct_permutation
        ][:3]
        order_choices = [
            _choice(
                ">".join(item["entity_id"] for item in permutation),
                " → ".join(_entity_text(item) for item in permutation),
            )
            for permutation in selected_permutations
        ]
        facts.append(_fact(
            graph, "situated", "situated_range_order",
            "Which option orders the three marked objects correctly from nearest to farthest relative to observer O?",
            order_choices, correct_order,
            [item["entity_id"] for item in entities[:3]], [], observer["observer_id"],
        ))

    if len(entities) >= 2:
        pair_direction = _direction(entities[0]["centroid"], entities[1]["centroid"], observer)
        facts.append(_fact(
            graph, "situated", "situated_pair_direction",
            f"In observer O's local coordinate frame, where is {_entity_text(entities[1])} relative to {_entity_text(entities[0])}?",
            [_choice(key, text) for key, text in DIRECTION_TEXT.items()],
            pair_direction, [entities[0]["entity_id"], entities[1]["entity_id"]], [],
            observer["observer_id"],
        ))

    if len(entities) == 4:
        front_entities = [
            item for item in entities
            if _direction(observer_pos, item["centroid"], observer) == "front"
        ] or entities
        composed = min(front_entities, key=lambda item: _distance(observer_pos, item["centroid"]))
        facts.append(_fact(
            graph, "situated", "situated_compositional_grounding",
            "Which marked object is both in front of observer O and closest to O among the front candidates?",
            entity_choices, composed["entity_id"],
            [item["entity_id"] for item in entities], [], observer["observer_id"],
        ))

    recognized = entities[0]
    labels = [recognized["label"], "bus", "motorcycle", "building"]
    labels = list(dict.fromkeys(labels))
    while len(labels) < 4:
        labels.append(f"other-{len(labels)}")
    facts.append(_fact(
        graph, "scene", "scene_object_recognition",
        f"What is the semantic category of {_entity_text(recognized)} in the scene?",
        [_choice(label, label) for label in labels[:4]], recognized["label"],
        [recognized["entity_id"]], [],
    ))

    if regions:
        count_region = next(
            (
                item for item in regions
                if any(value in all_entity_by_id for value in item.get("entity_ids", []))
            ),
            regions[0],
        )
        counted_ids = [
            item for item in count_region.get("entity_ids", []) if item in all_entity_by_id
        ]
        count = len(counted_ids)
        facts.append(_fact(
            graph, "scene", "scene_semantic_count",
            f"How many marked objects are contained in {_region_text(count_region)}?",
            _numeric_choices(count), str(count),
            counted_ids, [count_region["region_id"]],
        ))

    if len(entities) == 4:
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2)]
        pair_distances = {
            f"{entities[a]['entity_id']}+{entities[b]['entity_id']}":
            _distance(entities[a]["centroid"], entities[b]["centroid"])
            for a, b in pairs
        }
        closest_pair = min(pair_distances, key=pair_distances.get)
        pair_choices = [
            _choice(
                f"{entities[a]['entity_id']}+{entities[b]['entity_id']}",
                f"{_entity_text(entities[a])} and {_entity_text(entities[b])}",
            )
            for a, b in pairs
        ]
        facts.append(_fact(
            graph, "scene", "scene_object_relation",
            "Which pair of marked objects has the smallest distance between their 3D centers?",
            pair_choices, closest_pair,
            [item["entity_id"] for item in entities], [],
            details={"distances": pair_distances},
        ))

    if len(entities) == 4 and regions:
        relational_region = max(
            regions,
            key=lambda item: len(
                [value for value in item.get("entity_ids", []) if value in entity_by_id]
            ),
        )
        member_ids = [
            item for item in relational_region.get("entity_ids", []) if item in entity_by_id
        ]
        if member_ids:
            candidates = [entity_by_id[item] for item in member_ids]
            grounded = min(candidates, key=lambda item: _distance(observer_pos, item["centroid"]))
            facts.append(_fact(
                graph, "scene", "scene_relational_grounding",
                f"Which marked object belongs to {_region_text(relational_region)} and is closest to the reference observer position?",
                entity_choices, grounded["entity_id"],
                [item["entity_id"] for item in entities], [relational_region["region_id"]],
                observer["observer_id"],
            ))

    if len(regions) == 4:
        densest = max(regions, key=lambda item: len(item.get("entity_ids", [])))
        facts.append(_fact(
            graph, "scene", "scene_layout_topology",
            "Which of the four marked functional regions contains the most marked objects?",
            region_choices, densest["region_id"],
            sorted({
                entity_id
                for region in regions
                for entity_id in region.get("entity_ids", [])
                if entity_id in all_entity_by_id
            }),
            [item["region_id"] for item in regions],
        ))

    events = list(graph.get("events", []))
    if events:
        event = events[0]
        participant_ids = [
            item for item in event.get("participants", []) if item in all_entity_by_id
        ]
        event_region_id = event.get("region_id")
        event_region_ids = [event_region_id] if event_region_id in region_by_id else []
        if participant_ids and event_region_ids:
            facts.append(_fact(
                graph, "event", "event_state_classification",
                "Based on the static arrangement of objects and functional regions, which audited scene state is present?",
                _event_choices(str(event["type"])),
                event["type"], participant_ids, event_region_ids,
            ))

        choice_participants = [item for item in participant_ids if item in all_entity_by_id]
        if len(all_entities) >= 4 and choice_participants and event_region_ids:
            participant_id = choice_participants[0]
            participant = all_entity_by_id[participant_id]
            participant_choice_entities = [participant] + [
                item for item in all_entities if item["entity_id"] != participant_id
            ][:3]
            participant_choices = [
                _choice(item["entity_id"], _entity_text(item))
                for item in participant_choice_entities
            ]
            facts.append(_fact(
                graph, "event", "event_participant_grounding",
                "Which marked object is the primary participant in the audited scene state?",
                participant_choices, participant_id,
                [item["entity_id"] for item in participant_choice_entities], event_region_ids,
            ))

        if len(regions) == 4 and participant_ids and event_region_ids:
            facts.append(_fact(
                graph, "event", "event_location_grounding",
                "In which marked functional region is the audited scene state grounded?",
                region_choices, event_region_id,
                participant_ids,
                [item["region_id"] for item in regions],
            ))

        if event.get("evidence") and participant_ids and event_region_ids:
            correct_evidence = str(event["evidence"][0])
            evidence_choices = [
                _choice(correct_evidence, correct_evidence),
                _choice("building beside road", "a building is beside the road"),
                _choice("vegetation near parking", "vegetation is near the parking area"),
                _choice("objects have different colors", "scene objects have different colors"),
            ]
            facts.append(_fact(
                graph, "event", "event_evidence_selection",
                "Which cross-modal fact most directly supports the audited scene-state label?",
                evidence_choices, correct_evidence,
                participant_ids, event_region_ids,
            ))

        if event.get("severity") in SEVERITIES and participant_ids and event_region_ids:
            severity_choices = [_choice(value, value) for value in SEVERITIES]
            facts.append(_fact(
                graph, "event", "event_severity_priority",
                "Under the predefined audit rules, what priority level is assigned to this scene state?",
                severity_choices, event["severity"],
                participant_ids, event_region_ids,
            ))
    return facts


def run(ctx: StageContext) -> None:
    graph = read_json(ctx.stage_file("fusion", "scene_graph.json"))
    facts = build_facts(graph)
    for subbench in SUBBENCHES:
        rows = [row for row in facts if row["subbench"] == subbench]
        write_jsonl(ctx.stage_file("facts", f"{subbench}.jsonl"), rows)
    write_jsonl(ctx.stage_file("facts", "all.jsonl"), facts)
