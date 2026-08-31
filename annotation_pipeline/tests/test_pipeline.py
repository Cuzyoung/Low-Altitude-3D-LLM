from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from selfbench.assets import import_initial_assets
from selfbench.indexer import build_manifest
from selfbench.io import read_json, read_jsonl, write_json, write_jsonl
from selfbench.language import is_english_annotation
from selfbench.models import QUESTION_TYPES
from selfbench.query_contract import SCHEMA_VERSION, read_query_record
from selfbench.runner import _cumulative_run_progress, run_manifest, status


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
                self.assertEqual(row["language"], "en")
                self.assertTrue(is_english_annotation(row["question"]))
                self.assertTrue(is_english_annotation(row["options"]))
                self.assertEqual(set(row["options"]), set("ABCD"))
                self.assertGreaterEqual(
                    len({item["view_id"] for item in row["visual_input"]["items"]}),
                    2,
                )
                pointcloud = row["pointcloud_input"]
                self.assertEqual(pointcloud["schema_version"], SCHEMA_VERSION)
                self.assertTrue(pointcloud["queries"])
                query_path = Path(pointcloud["query_path"])
                self.assertTrue(query_path.is_file())
                self.assertEqual(read_query_record(query_path)["qa_id"], row["qa_id"])
                self.assertIn(row["split"], {"train", "validation", "test"})

    def test_resume_keeps_completed_pipeline_valid(self) -> None:
        run_manifest(self.manifest, self.run_root, None, workers=1, resume=True)
        before = read_json(self.run_root / "run_summary.json")
        run_manifest(self.manifest, self.run_root, None, workers=1, resume=True)
        after = read_json(self.run_root / "run_summary.json")
        self.assertEqual(before["question_count"], after["question_count"])
        self.assertEqual(status(self.run_root)["scene_status"], {"completed": 2})

    def test_balanced_15_scene_slice_publishes_english_qa(self) -> None:
        source = Path(
            "/home/aiscuser/gzy-56/lyf/spatial-qa/selfbench-initial-assets/"
            "outputs/seed-20260831/scenes.jsonl"
        )
        if not source.is_file():
            self.skipTest("initial asset fixture is unavailable")
        image = self.root / "balanced-view.jpg"
        image.write_bytes(b"demo")
        imported = self.root / "balanced-import.jsonl"
        report = import_initial_assets(source, imported, scene_count=15)
        rows = read_jsonl(imported)
        for row in rows:
            row.pop("video", None)
            row.pop("video_frame_indices", None)
            row["images"] = [str(image)]
        local_manifest = self.root / "balanced-local.jsonl"
        write_jsonl(local_manifest, rows)
        output = self.root / "balanced-run"
        summary = run_manifest(local_manifest, output, None, workers=4, resume=False)
        questions = read_jsonl(output / "dataset" / "questions.jsonl")
        self.assertEqual(report["minor_type_population_variance"], 0.0)
        self.assertEqual(set(summary["by_type"].values()), {2})
        self.assertEqual(len(questions), 30)
        self.assertTrue(all(row["language"] == "en" for row in questions))
        self.assertTrue(all(
            is_english_annotation(row["question"]) and
            is_english_annotation(row["options"])
            for row in questions
        ))

    def test_cumulative_progress_keeps_failures_from_prior_batches(self) -> None:
        completed = self.run_root / "scenes" / "scene-completed"
        rejected = self.run_root / "scenes" / "scene-rejected"
        write_json(completed / "state.json", {
            "scene_id": "scene-completed",
            "stages": {stage: {"status": "completed"} for stage in (
                "ingest", "visual", "reconstruct", "fusion", "summarize",
                "facts", "qa", "validate", "export",
            )},
        })
        write_json(rejected / "state.json", {
            "scene_id": "scene-rejected",
            "stages": {
                "ingest": {"status": "completed"},
                "visual": {"status": "completed"},
                "validate": {
                    "status": "failed",
                    "error": "ValueError: no evidence",
                    "finished_at": "2026-08-31T12:00:00Z",
                },
            },
        })
        progress = _cumulative_run_progress(self.run_root)
        self.assertEqual(progress["attempted_scene_count"], 2)
        self.assertEqual(progress["completed_scene_count"], 1)
        self.assertEqual(progress["rejected_scene_count"], 1)
        self.assertEqual(progress["failures"], {
            "scene-rejected": "ValueError: no evidence"
        })
        self.assertEqual(progress["rejections"][0]["failed_stage"], "validate")

    def test_single_image_scene_runs_with_one_view_policy(self) -> None:
        image_root = self.root / "single"
        image_root.mkdir()
        (image_root / "only-view.jpg").write_bytes(b"demo")
        manifest = self.root / "single.jsonl"
        rows = build_manifest(image_root, manifest, "flat", 1, "single-image-test")
        self.assertEqual(len(rows), 1)
        output = self.root / "single-run"
        summary = run_manifest(manifest, output, None, workers=1, resume=True)
        self.assertEqual(summary["question_count"], 15)
        scene = read_json(output / "scenes" / rows[0]["scene_id"] / "00_ingest" / "scene.json")
        self.assertEqual(scene["media_type"], "single_image")
        self.assertEqual(scene["required_support_views"], 1)
        questions = read_jsonl(output / "dataset" / "questions.jsonl")
        self.assertTrue(all(row["cross_modal_checks"]["required_support_views"] == 1 for row in questions))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_video_scene_extracts_deterministic_frames_and_runs(self) -> None:
        video_root = self.root / "videos"
        video_root.mkdir()
        video = video_root / "scene.mp4"
        subprocess.run(
            [
                shutil.which("ffmpeg") or "ffmpeg",
                "-hide_banner", "-loglevel", "error", "-nostdin",
                "-f", "lavfi", "-i", "testsrc=size=64x64:rate=8",
                "-t", "2", "-c:v", "mpeg4", "-y", str(video),
            ],
            check=True,
        )
        manifest = self.root / "videos.jsonl"
        rows = build_manifest(video_root, manifest, "videos", 1, "video-test")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["video"], str(video.resolve()))
        output = self.root / "video-run"
        summary = run_manifest(manifest, output, None, workers=1, resume=True)
        self.assertEqual(summary["question_count"], 15)
        ingest = output / "scenes" / rows[0]["scene_id"] / "00_ingest"
        scene = read_json(ingest / "scene.json")
        frame_manifest = read_json(ingest / "video_frames" / "frames.json")
        self.assertEqual(scene["media_type"], "video")
        self.assertEqual(len(scene["images"]), 8)
        self.assertEqual(scene["required_support_views"], 1)
        self.assertEqual(len(frame_manifest["frames"]), 8)
        self.assertEqual(frame_manifest["sampling"], "uniform")


if __name__ == "__main__":
    unittest.main()
