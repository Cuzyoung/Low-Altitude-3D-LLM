from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from selfbench.indexer import build_manifest
from selfbench.io import read_json, read_jsonl
from selfbench.models import QUESTION_TYPES
from selfbench.runner import run_manifest, status


class SelfBenchPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.images = self.root / "images"
        for scene_name in ("scene-a", "scene-b"):
            scene = self.images / scene_name
            scene.mkdir(parents=True)
            (scene / "view-1.jpg").write_bytes(b"demo")
            (scene / "view-2.jpg").write_bytes(b"demo")
        self.manifest = self.root / "scenes.jsonl"
        build_manifest(self.images, self.manifest, "subdirs", 2, "unit-test")
        self.run_root = self.root / "run"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_index_and_end_to_end_demo(self) -> None:
        manifest_rows = read_jsonl(self.manifest)
        self.assertEqual(len(manifest_rows), 2)
        summary = run_manifest(
            self.manifest,
            self.run_root,
            None,
            workers=2,
            resume=True,
        )
        self.assertEqual(summary["scene_count"], 2)
        self.assertEqual(summary["question_count"], 30)
        self.assertEqual(summary["answer_count"], 30)
        self.assertFalse(summary["failures"])
        self.assertEqual(set(summary["by_subbench"]), {"situated", "scene", "event"})
        self.assertEqual(set(summary["by_type"]), {
            item for values in QUESTION_TYPES.values() for item in values
        })
        self.assertEqual(status(self.run_root)["scene_status"], {"completed": 2})

        for scene in manifest_rows:
            scene_root = self.run_root / "scenes" / scene["scene_id"]
            questions = read_jsonl(scene_root / "final" / "questions.jsonl")
            answers = read_jsonl(scene_root / "final" / "answers.jsonl")
            audit = read_jsonl(scene_root / "final" / "audit.jsonl")
            self.assertEqual(len(questions), 15)
            self.assertEqual(len(answers), 15)
            self.assertEqual(len(audit), 15)
            self.assertTrue(read_json(scene_root / "70_validation" / "report.json")["ok"])
            for subbench, types in QUESTION_TYPES.items():
                rows = read_jsonl(scene_root / "60_qa" / subbench / "all.jsonl")
                self.assertEqual(len(rows), 5)
                for question_type in types:
                    path = scene_root / "60_qa" / subbench / f"{question_type}.jsonl"
                    self.assertEqual(len(read_jsonl(path)), 1)
            for row in questions:
                self.assertEqual(set(row["options"]), set("ABCD"))
                self.assertGreaterEqual(
                    len({item["view_id"] for item in row["visual_input"]["items"]}),
                    2,
                )
                self.assertTrue(row["pointcloud_input"]["point_queries"])
                self.assertIn(row["split"], {"train", "validation", "test"})

    def test_resume_keeps_completed_pipeline_valid(self) -> None:
        run_manifest(self.manifest, self.run_root, None, workers=1, resume=True)
        before = read_json(self.run_root / "run_summary.json")
        run_manifest(self.manifest, self.run_root, None, workers=1, resume=True)
        after = read_json(self.run_root / "run_summary.json")
        self.assertEqual(before["question_count"], after["question_count"])
        self.assertEqual(status(self.run_root)["scene_status"], {"completed": 2})


if __name__ == "__main__":
    unittest.main()
