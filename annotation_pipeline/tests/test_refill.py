from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from selfbench.io import read_jsonl, write_json, write_jsonl
from selfbench.refill import build_refill_manifest


def _assignment(scene_id: str, slot: int, type_id: str) -> dict:
    return {
        "assignment_id": f"{scene_id}-q{slot}",
        "selfbench_scene_id": scene_id,
        "question_slot": slot,
        "question_type_id": type_id,
        "question_type": f"type-{type_id}",
    }


def _scene(scene_id: str, dataset: str, types: tuple[str, str]) -> dict:
    plan = [_assignment(scene_id, index + 1, value) for index, value in enumerate(types)]
    return {
        "scene_id": scene_id,
        "environment_id": scene_id,
        "source": dataset,
        "images": [f"/{scene_id}.jpg"],
        "metadata": {
            "question_assignments": plan,
            "question_type_ids": list(types),
            "pointcloud_path": f"/{scene_id}.ply",
        },
    }


class RefillTest(unittest.TestCase):
    def test_refill_preserves_missing_pair_and_uses_same_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.jsonl"
            reserve = root / "reserve.jsonl"
            output = root / "refill.jsonl"
            run = root / "run"
            accepted = _scene("scene-a", "A", ("0_0", "1_0"))
            rejected = _scene("scene-b", "B", ("2_0", "2_1"))
            candidate_a = _scene("reserve-a", "A", ("0_1", "1_1"))
            candidate_b = _scene("reserve-b", "B", ("0_2", "1_2"))
            write_jsonl(target, [accepted, rejected])
            write_jsonl(reserve, [accepted, rejected, candidate_a, candidate_b])
            write_json(
                run / "scenes" / "scene-a" / "00_ingest" / "scene.json", accepted
            )
            write_jsonl(run / "scenes" / "scene-a" / "final" / "questions.jsonl", [
                {"question_type_id": "0_0"},
                {"question_type_id": "1_0"},
            ])
            write_json(run / "scenes" / "scene-b" / "state.json", {
                "scene_id": "scene-b",
                "stages": {"validate": {"status": "failed", "error": "no evidence"}},
            })
            report = build_refill_manifest(target, reserve, run, output)
            rows = read_jsonl(output)
        self.assertEqual(report["replacement_scene_count"], 1)
        self.assertEqual(report["missing_assignment_count"], 2)
        self.assertEqual(rows[0]["scene_id"], "reserve-b")
        self.assertEqual(rows[0]["metadata"]["replacement_for_scene_id"], "scene-b")
        self.assertEqual(
            [item["assignment_id"] for item in rows[0]["metadata"]["question_assignments"]],
            ["scene-b-q1", "scene-b-q2"],
        )
        self.assertEqual(
            rows[0]["metadata"]["reserve_original_question_assignments"][0]["assignment_id"],
            "reserve-b-q1",
        )

    def test_refill_rejects_scene_with_only_one_evidence_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.jsonl"
            reserve = root / "reserve.jsonl"
            output = root / "refill.jsonl"
            run = root / "run"
            original = _scene("scene-a", "A", ("0_0", "1_0"))
            candidate = _scene("reserve-a", "A", ("0_1", "1_1"))
            write_jsonl(target, [original])
            write_jsonl(reserve, [original, candidate])
            write_json(run / "scenes/scene-a/00_ingest/scene.json", original)
            write_jsonl(run / "scenes/scene-a/final/questions.jsonl", [
                {"question_type_id": "0_0"},
            ])
            report = build_refill_manifest(target, reserve, run, output)
            rows = read_jsonl(output)
        self.assertEqual(report["replacement_scene_count"], 1)
        self.assertEqual(rows[0]["scene_id"], "reserve-a")


if __name__ == "__main__":
    unittest.main()
