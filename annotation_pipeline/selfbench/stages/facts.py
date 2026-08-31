"""Build deterministic facts for all eligible Situated, Scene, and Event tasks."""

from __future__ import annotations

import itertools
import math
from typing import Any

from selfbench.io import read_json, stable_hash, write_jsonl
from selfbench.models import StageContext, SUBBENCHES


DIRECTION_TEXT = {
    "front": "前方",
    "right": "右方",
    "back": "后方",
    "left": "左方",
}
EVENT_TYPES = (
    "crosswalk_obstruction",
    "traffic_congestion",
    "construction_activity",
    "normal_traffic",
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
    return f"对象 {entity['query_label']}"


def _region_text(region: dict[str, Any]) -> str:
    return f"区域 {region['query_label']}"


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
    for entity_id in entity_ids:
        item = entities[entity_id]
        visual_rows.extend(item.get("image_evidence", []))
        point_queries.append(item["point_query"])
    for region_id in region_ids:
        item = regions[region_id]
        visual_rows.extend(item.get("image_evidence", []))
        point_queries.append(item["point_query"])
    unique_visual = []
    seen = set()
    for row in visual_rows:
        key = (row.get("view_id"), row.get("image"), str(row.get("bbox")), row.get("mask"))
        if key not in seen:
            seen.add(key)
            unique_visual.append(row)
    return {
        "evidence_2d": {"items": unique_visual},
        "evidence_3d": {
            "map_path": graph["map_path"],
            "point_queries": point_queries,
            "entity_ids": entity_ids,
            "region_ids": region_ids,
            "observer_id": observer_id,
        },
        "cross_modal_checks": graph["cross_modal"],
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


def build_facts(graph: dict[str, Any]) -> list[dict[str, Any]]:
    entities = list(graph["entities"])
    regions = list(graph["regions"])
    observers = list(graph["observers"])
    if len(entities) < 4 or len(regions) < 4 or not observers:
        return []
    entities = entities[:4]
    regions = regions[:4]
    observer = observers[0]
    observer_pos = observer["position"]
    entity_by_id = {item["entity_id"]: item for item in entities}
    region_by_id = {item["region_id"]: item for item in regions}
    entity_choices = [_choice(item["entity_id"], _entity_text(item)) for item in entities]
    region_choices = [_choice(item["region_id"], _region_text(item)) for item in regions]
    facts: list[dict[str, Any]] = []

    target = entities[0]
    direction = _direction(observer_pos, target["centroid"], observer)
    facts.append(_fact(
        graph, "situated", "situated_clock_direction",
        f"相对于观察者 O，{_entity_text(target)}位于哪个主要方向？",
        [_choice(key, text) for key, text in DIRECTION_TEXT.items()],
        direction, [target["entity_id"]], [], observer["observer_id"],
    ))

    nearest = min(entities, key=lambda item: _distance(observer_pos, item["centroid"]))
    facts.append(_fact(
        graph, "situated", "situated_distance_choice",
        "A–D 四个标记对象中，哪个对象离观察者 O 最近？",
        entity_choices, nearest["entity_id"],
        [item["entity_id"] for item in entities], [], observer["observer_id"],
    ))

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
        "以下哪项是三个标记对象相对观察者 O 的正确由近到远顺序？",
        order_choices, correct_order,
        [item["entity_id"] for item in entities[:3]], [], observer["observer_id"],
    ))

    pair_direction = _direction(entities[0]["centroid"], entities[1]["centroid"], observer)
    facts.append(_fact(
        graph, "situated", "situated_pair_direction",
        f"在观察者 O 的局部坐标系中，{_entity_text(entities[1])}位于{_entity_text(entities[0])}的哪个方向？",
        [_choice(key, text) for key, text in DIRECTION_TEXT.items()],
        pair_direction, [entities[0]["entity_id"], entities[1]["entity_id"]], [],
        observer["observer_id"],
    ))

    front_entities = [
        item for item in entities
        if _direction(observer_pos, item["centroid"], observer) == "front"
    ] or entities
    composed = min(front_entities, key=lambda item: _distance(observer_pos, item["centroid"]))
    facts.append(_fact(
        graph, "situated", "situated_compositional_grounding",
        "哪个标记对象位于观察者 O 的前方候选中，并且离 O 最近？",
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
        f"场景中{_entity_text(recognized)}的语义类别是什么？",
        [_choice(label, label) for label in labels[:4]], recognized["label"],
        [recognized["entity_id"]], [],
    ))

    count_region = regions[0]
    count = len(count_region.get("entity_ids", []))
    facts.append(_fact(
        graph, "scene", "scene_semantic_count",
        f"{_region_text(count_region)}内共有多少个已标记对象？",
        _numeric_choices(count), str(count),
        list(count_region.get("entity_ids", [])), [count_region["region_id"]],
    ))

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
            f"{_entity_text(entities[a])} 与 {_entity_text(entities[b])}",
        )
        for a, b in pairs
    ]
    facts.append(_fact(
        graph, "scene", "scene_object_relation",
        "以下哪一对标记对象的 3D 中心距离最近？",
        pair_choices, closest_pair,
        [item["entity_id"] for item in entities], [],
        details={"distances": pair_distances},
    ))

    member_ids = [item for item in regions[0].get("entity_ids", []) if item in entity_by_id]
    candidates = [entity_by_id[item] for item in member_ids] or entities
    grounded = min(candidates, key=lambda item: _distance(observer_pos, item["centroid"]))
    facts.append(_fact(
        graph, "scene", "scene_relational_grounding",
        f"哪个标记对象属于{_region_text(regions[0])}，且离参考观察位置最近？",
        entity_choices, grounded["entity_id"],
        [item["entity_id"] for item in entities], [regions[0]["region_id"]],
        observer["observer_id"],
    ))

    densest = max(regions, key=lambda item: len(item.get("entity_ids", [])))
    facts.append(_fact(
        graph, "scene", "scene_layout_topology",
        "四个标记功能区域中，哪个区域包含的已标记对象最多？",
        region_choices, densest["region_id"],
        [item["entity_id"] for item in entities],
        [item["region_id"] for item in regions],
    ))

    events = list(graph.get("events", []))
    if events:
        event = events[0]
        event_type_choices = list(EVENT_TYPES)
        if event["type"] not in event_type_choices:
            event_type_choices[-1] = event["type"]
        facts.append(_fact(
            graph, "event", "event_state_classification",
            "根据对象与功能区域的静态配置，当前标记事件属于哪种状态？",
            [_choice(value, value.replace("_", " ")) for value in event_type_choices],
            event["type"], list(event.get("participants", [])), [event["region_id"]],
        ))

        participant = event["participants"][0]
        facts.append(_fact(
            graph, "event", "event_participant_grounding",
            "哪个标记对象是当前事件的核心参与者？",
            entity_choices, participant,
            [item["entity_id"] for item in entities], [event["region_id"]],
        ))

        facts.append(_fact(
            graph, "event", "event_location_grounding",
            "当前事件主要发生在哪个标记功能区域？",
            region_choices, event["region_id"],
            list(event.get("participants", [])),
            [item["region_id"] for item in regions],
        ))

        correct_evidence = event["evidence"][0]
        evidence_choices = [
            _choice(correct_evidence, correct_evidence),
            _choice("building beside road", "建筑位于道路一侧"),
            _choice("vegetation near parking", "植被靠近停车区域"),
            _choice("objects have different colors", "场景对象具有不同颜色"),
        ]
        facts.append(_fact(
            graph, "event", "event_evidence_selection",
            "以下哪项跨模态事实最直接支持当前事件标签？",
            evidence_choices, correct_evidence,
            list(event.get("participants", [])), [event["region_id"]],
        ))

        severity_choices = [_choice(value, value) for value in SEVERITIES]
        facts.append(_fact(
            graph, "event", "event_severity_priority",
            "按照数据集预先定义的事件规则，当前事件的严重度等级是什么？",
            severity_choices, event["severity"],
            list(event.get("participants", [])), [event["region_id"]],
        ))
    return facts


def run(ctx: StageContext) -> None:
    graph = read_json(ctx.stage_file("fusion", "scene_graph.json"))
    facts = build_facts(graph)
    for subbench in SUBBENCHES:
        rows = [row for row in facts if row["subbench"] == subbench]
        write_jsonl(ctx.stage_file("facts", f"{subbench}.jsonl"), rows)
    write_jsonl(ctx.stage_file("facts", "all.jsonl"), facts)
