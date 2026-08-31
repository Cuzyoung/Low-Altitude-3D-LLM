from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from selfbench.assets import import_initial_assets
from selfbench.assignment import select_assigned_questions
from selfbench.fetch import build_download_plan
from selfbench.io import read_json, read_jsonl, write_json, write_jsonl
from selfbench.models import QUESTION_TYPE_IDS, STAGES
from selfbench.runner import rebuild_run_summary
from selfbench.stages.validate import validate_rows


def _plan(scene: str, slot: int, type_id: str) -> dict:
    return {
        "assignment_id": f"{scene}-q{slot}",
        "selfbench_scene_id": scene,
        "question_slot": slot,
        "question_type_id": type_id,
        "question_type": QUESTION_TYPE_IDS[type_id],
    }


class AssignmentTest(unittest.TestCase):
    def test_empty_evidence_with_explicit_plan_is_infeasible(self) -> None:
        plans = {
            "scene-empty": [
                _plan("scene-empty", 1, "0_0"),
                _plan("scene-empty", 2, "1_0"),
            ]
        }
        with self.assertRaisesRegex(ValueError, r"matched 0/2"):
            select_assigned_questions([], [], [], plans)

    def test_validation_fails_closed_for_empty_assigned_scene(self) -> None:
        report = validate_rows([], [], min_support_views=2, require_questions=True)
        self.assertFalse(report["ok"])
        self.assertIn(
            "assigned scene has no evidence-eligible questions", report["errors"]
        )

    def test_cross_scene_swap_keeps_exact_quotas(self) -> None:
        plans = {
            "scene-1": [_plan("scene-1", 1, "0_0"), _plan("scene-1", 2, "0_1")],
            "scene-2": [_plan("scene-2", 1, "1_0"), _plan("scene-2", 2, "1_1")],
        }
        eligible = {
            "scene-1": ["0_0", "1_0"],
            "scene-2": ["0_1", "1_1"],
        }
        questions = []
        answers = []
        audits = []
        for scene, type_ids in eligible.items():
            for type_id in type_ids:
                qa_id = f"qa-{scene}-{type_id}"
                questions.append({
                    "qa_id": qa_id,
                    "scene_id": scene,
                    "question_type_id": type_id,
                    "question_type": QUESTION_TYPE_IDS[type_id],
                    "scene_assignment_plan": plans[scene],
                })
                answers.append({"qa_id": qa_id})
                audits.append({"qa_id": qa_id})
        selected, selected_answers, selected_audits, report = select_assigned_questions(
            questions, answers, audits
        )
        self.assertEqual(len(selected), 4)
        self.assertEqual(len(selected_answers), 4)
        self.assertEqual(len(selected_audits), 4)
        self.assertEqual(report["reassigned_assignment_count"], 2)
        self.assertEqual(set(report["selected_by_question_type_id"]), {
            "0_0", "0_1", "1_0", "1_1"
        })
        self.assertTrue(all(
            sum(row["scene_id"] == scene for row in selected) == 2
            for scene in plans
        ))

    def test_imports_balanced_15_scene_slice(self) -> None:
        source = Path(
            "/home/aiscuser/gzy-56/lyf/spatial-qa/selfbench-initial-assets/"
            "outputs/seed-20260831/scenes.jsonl"
        )
        if not source.is_file():
            self.skipTest("initial asset fixture is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "manifest.jsonl"
            report = import_initial_assets(source, output, scene_count=15)
            rows = read_jsonl(output)
            plan = build_download_plan(output, Path("/tmp/selfbench-pilot"))
        self.assertEqual(report["scene_count"], 15)
        self.assertEqual(report["assignment_count"], 30)
        self.assertEqual(set(report["by_question_type_id"]), set(QUESTION_TYPE_IDS))
        self.assertEqual(set(report["by_question_type_id"].values()), {2})
        self.assertEqual(report["minor_type_population_variance"], 0.0)
        self.assertEqual(report["minor_type_balance"], "exact")
        self.assertEqual(set(report["by_dataset"].values()), {3})
        self.assertEqual(len(rows), 15)
        self.assertTrue(all(
            row["metadata"]["assignment_balance_contract"] == "minimum-variance-v1"
            for row in rows
        ))
        self.assertGreaterEqual(len(plan), 30)
        self.assertTrue(all(
            item.remote.startswith(("sftdata/", "Pointcloud-VQA/")) for item in plan
        ))

    def test_imports_minimum_variance_50_scene_slice(self) -> None:
        source = Path(
            "/home/aiscuser/gzy-56/lyf/spatial-qa/selfbench-initial-assets/"
            "outputs/seed-20260831/scenes.jsonl"
        )
        if not source.is_file():
            self.skipTest("initial asset fixture is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            report = import_initial_assets(
                source, Path(tmp) / "manifest.jsonl", scene_count=50
            )
        self.assertEqual(set(report["by_dataset"].values()), {10})
        self.assertEqual(report["by_question_type_id"], report["target_by_question_type_id"])
        self.assertEqual(report["minor_type_min"], 6)
        self.assertEqual(report["minor_type_max"], 7)
        self.assertAlmostEqual(report["minor_type_population_variance"], 2 / 9)
        self.assertEqual(report["minor_type_balance"], "minimum_variance")

    def test_completion_gate_verifies_original_assignment_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            target = root / "target.jsonl"
            plans = {
                "scene-1": [_plan("scene-1", 1, "0_0"), _plan("scene-1", 2, "0_1")],
                "scene-2": [_plan("scene-2", 1, "1_0"), _plan("scene-2", 2, "1_1")],
            }
            write_jsonl(target, [
                {"scene_id": scene, "metadata": {"question_assignments": plan}}
                for scene, plan in plans.items()
            ])
            for scene, plan in plans.items():
                scene_root = run / "scenes" / scene
                write_json(scene_root / "00_ingest" / "scene.json", {
                    "scene_id": scene, "metadata": {"question_assignments": plan}
                })
                questions = []
                answers = []
                audits = []
                for item in plan:
                    qa_id = f"qa-{item['assignment_id']}"
                    questions.append({
                        "qa_id": qa_id,
                        "scene_id": scene,
                        "question_type_id": item["question_type_id"],
                        "question_type": item["question_type"],
                        "subbench": "situated" if item["question_type_id"].startswith("0_") else "scene",
                        "split": "train",
                    })
                    answers.append({"qa_id": qa_id})
                    audits.append({"qa_id": qa_id})
                write_jsonl(scene_root / "final" / "questions.jsonl", questions)
                write_jsonl(scene_root / "final" / "answers.jsonl", answers)
                write_jsonl(scene_root / "final" / "audit.jsonl", audits)
                write_json(scene_root / "state.json", {
                    "scene_id": scene,
                    "stages": {stage: {"status": "completed"} for stage in STAGES},
                })
            summary = rebuild_run_summary(run, target)
            completion = read_json(run / "dataset" / "completion.json")
        self.assertEqual(summary["status"], "completed")
        self.assertTrue(completion["ok"])
        self.assertTrue(all(completion["checks"].values()))


if __name__ == "__main__":
    unittest.main()
