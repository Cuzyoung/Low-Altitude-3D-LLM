"""Global evidence-preserving question assignment for the final benchmark."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any


@dataclass
class _Edge:
    to: int
    reverse: int
    capacity: int
    original_capacity: int


class _Dinic:
    def __init__(self, size: int) -> None:
        self.graph: list[list[_Edge]] = [[] for _ in range(size)]

    def add(self, source: int, target: int, capacity: int) -> _Edge:
        forward = _Edge(target, len(self.graph[target]), capacity, capacity)
        reverse = _Edge(source, len(self.graph[source]), 0, 0)
        self.graph[source].append(forward)
        self.graph[target].append(reverse)
        return forward

    def flow(self, source: int, sink: int) -> int:
        total = 0
        while True:
            level = [-1] * len(self.graph)
            level[source] = 0
            queue = deque([source])
            while queue:
                node = queue.popleft()
                for edge in self.graph[node]:
                    if edge.capacity and level[edge.to] < 0:
                        level[edge.to] = level[node] + 1
                        queue.append(edge.to)
            if level[sink] < 0:
                return total
            cursor = [0] * len(self.graph)

            def send(node: int, amount: int) -> int:
                if node == sink:
                    return amount
                while cursor[node] < len(self.graph[node]):
                    edge = self.graph[node][cursor[node]]
                    if edge.capacity and level[edge.to] == level[node] + 1:
                        pushed = send(edge.to, min(amount, edge.capacity))
                        if pushed:
                            edge.capacity -= pushed
                            self.graph[edge.to][edge.reverse].capacity += pushed
                            return pushed
                    cursor[node] += 1
                return 0

            while pushed := send(source, 10**9):
                total += pushed


def _plan_by_scene(questions: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    plans: dict[str, list[dict[str, Any]]] = {}
    for row in questions:
        raw = row.get("scene_assignment_plan")
        if not raw:
            continue
        scene_id = row["scene_id"]
        plan = [dict(item) for item in raw]
        previous = plans.setdefault(scene_id, plan)
        if previous != plan:
            raise ValueError(f"{scene_id}: inconsistent scene_assignment_plan")
    return plans


def select_assigned_questions(
    questions: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    audits: list[dict[str, Any]],
    assignment_plans: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Choose two evidence-eligible questions per scene at exact requested type quotas.

    The initial assignment is preferred.  When a requested type is unavailable for a
    scene, the max-flow solution exchanges that type with another scene while keeping
    the global count of every type unchanged.  It never selects an unavailable type.
    """

    embedded_plans = _plan_by_scene(questions)
    if assignment_plans is None:
        plans = embedded_plans
    else:
        plans = {
            scene_id: [dict(item) for item in plan]
            for scene_id, plan in assignment_plans.items()
        }
        for scene_id, embedded in embedded_plans.items():
            if scene_id not in plans:
                raise ValueError(f"{scene_id}: candidate QA has no external assignment plan")
            if plans[scene_id] != embedded:
                raise ValueError(f"{scene_id}: embedded and external assignment plans differ")
    if not plans:
        return questions, answers, audits, {"enabled": False, "reason": "no assignment plans"}
    question_scenes = {row["scene_id"] for row in questions}
    unexpected_scenes = question_scenes - set(plans)
    if unexpected_scenes:
        raise ValueError(
            f"assignment plans are missing for candidate scenes: {sorted(unexpected_scenes)}"
        )
    for scene_id, plan in plans.items():
        if len(plan) != 2:
            raise ValueError(f"{scene_id}: assignment plan must contain exactly two rows")

    candidates: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in sorted(questions, key=lambda item: item["qa_id"]):
        candidates[row["scene_id"]].setdefault(row["question_type_id"], row)
    type_ids = sorted({item["question_type_id"] for plan in plans.values() for item in plan})
    quotas = Counter(item["question_type_id"] for plan in plans.values() for item in plan)
    scenes = sorted(plans)

    source = 0
    scene_offset = 1
    type_offset = scene_offset + len(scenes)
    sink = type_offset + len(type_ids)
    network = _Dinic(sink + 1)
    scene_nodes = {scene_id: scene_offset + index for index, scene_id in enumerate(scenes)}
    type_nodes = {type_id: type_offset + index for index, type_id in enumerate(type_ids)}
    selected_edges: dict[tuple[str, str], _Edge] = {}
    for scene_id in scenes:
        network.add(source, scene_nodes[scene_id], 2)
        preferred = [item["question_type_id"] for item in plans[scene_id]]
        eligible = [type_id for type_id in preferred if type_id in candidates[scene_id]]
        eligible += sorted(set(candidates[scene_id]) & set(type_ids) - set(eligible))
        for type_id in eligible:
            selected_edges[(scene_id, type_id)] = network.add(
                scene_nodes[scene_id], type_nodes[type_id], 1
            )
    for type_id in type_ids:
        network.add(type_nodes[type_id], sink, quotas[type_id])
    required = len(scenes) * 2
    achieved = network.flow(source, sink)
    if achieved != required:
        eligibility = {
            scene_id: sorted(candidates[scene_id])
            for scene_id in scenes
        }
        raise ValueError(
            f"assignment infeasible without lowering evidence: matched {achieved}/{required}; "
            f"eligibility={eligibility}"
        )

    chosen: dict[str, list[str]] = defaultdict(list)
    for (scene_id, type_id), edge in selected_edges.items():
        if edge.original_capacity == 1 and edge.capacity == 0:
            chosen[scene_id].append(type_id)
    if any(len(chosen[scene_id]) != 2 for scene_id in scenes):
        raise AssertionError("max-flow result did not select two types per scene")

    tokens_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    own_tokens: dict[tuple[str, str], dict[str, Any]] = {}
    for scene_id, plan in plans.items():
        for item in plan:
            token = dict(item)
            tokens_by_type[token["question_type_id"]].append(token)
            own_tokens[(scene_id, token["question_type_id"])] = token
    used_assignment_ids: set[str] = set()
    assignment_for: dict[tuple[str, str], dict[str, Any]] = {}
    for scene_id in scenes:
        for type_id in chosen[scene_id]:
            token = own_tokens.get((scene_id, type_id))
            if token:
                assignment_for[(scene_id, type_id)] = token
                used_assignment_ids.add(token["assignment_id"])
    for scene_id in scenes:
        for type_id in chosen[scene_id]:
            key = (scene_id, type_id)
            if key in assignment_for:
                continue
            token = next(
                item for item in tokens_by_type[type_id]
                if item["assignment_id"] not in used_assignment_ids
            )
            assignment_for[key] = token
            used_assignment_ids.add(token["assignment_id"])

    selected_questions = []
    selection_by_qa: dict[str, dict[str, Any]] = {}
    reassigned = 0
    for scene_id in scenes:
        for type_id in sorted(chosen[scene_id]):
            row = dict(candidates[scene_id][type_id])
            row.pop("scene_assignment_plan", None)
            token = assignment_for[(scene_id, type_id)]
            original_scene = token["selfbench_scene_id"]
            changed = original_scene != scene_id
            reassigned += int(changed)
            assignment = {
                "assignment_id": token["assignment_id"],
                "assignment_original_scene_id": original_scene,
                "assignment_reassigned": changed,
                "assignment_reason": (
                    "cross_scene_evidence_preserving_swap" if changed else "original_assignment"
                ),
                "question_slot": token["question_slot"],
            }
            row.update(assignment)
            selected_questions.append(row)
            selection_by_qa[row["qa_id"]] = assignment

    selected_ids = set(selection_by_qa)
    selected_answers = []
    for row in answers:
        if row["qa_id"] in selected_ids:
            selected_answers.append({**row, **selection_by_qa[row["qa_id"]]})
    selected_audits = []
    for row in audits:
        if row["qa_id"] in selected_ids:
            selected_audits.append({**row, **selection_by_qa[row["qa_id"]]})

    actual = Counter(row["question_type_id"] for row in selected_questions)
    if actual != quotas:
        raise AssertionError(f"selected quotas differ: expected {quotas}, found {actual}")
    report = {
        "enabled": True,
        "scene_count": len(scenes),
        "question_count": len(selected_questions),
        "target_by_question_type_id": dict(sorted(quotas.items())),
        "selected_by_question_type_id": dict(sorted(actual.items())),
        "reassigned_assignment_count": reassigned,
    }
    return selected_questions, selected_answers, selected_audits, report
