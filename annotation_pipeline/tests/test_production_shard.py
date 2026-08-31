from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from selfbench.doctor import inspect
from selfbench.io import write_jsonl
from selfbench.models import QUESTION_TYPE_IDS


class ProductionShardDoctorTest(unittest.TestCase):
    def _row(self, root: Path, scene_id: str, assignment_ids: tuple[str, str]) -> dict:
        image = root / f"{scene_id}.jpg"
        pointcloud = root / f"{scene_id}.ply"
        image.write_bytes(b"image")
        pointcloud.write_text(
            "ply\nformat ascii 1.0\nelement vertex 1\n"
            "property float x\nproperty float y\nproperty float z\n"
            "end_header\n0 0 0\n",
            encoding="ascii",
        )
        assignments = [
            {"assignment_id": assignment_ids[0], "question_type_id": "0_0"},
            {"assignment_id": assignment_ids[1], "question_type_id": "1_0"},
        ]
        return {
            "scene_id": scene_id,
            "environment_id": scene_id,
            "images": [str(image)],
            "source": "test",
            "metadata": {
                "pointcloud_path": str(pointcloud),
                "initial_asset_version": "selfbench-initial-v1",
                "assignment_balance_contract": "exact-15x200-v1",
                "question_assignments": assignments,
                "production_shard_contract": "parent-ledger-v1",
                "production_ledger_id": "ledger-1",
                "production_ledger_sha256": "a" * 64,
                "production_parent_scene_count": 1500,
                "production_parent_assignment_count": 3000,
                "production_parent_type_targets": {
                    type_id: 200 for type_id in QUESTION_TYPE_IDS
                },
                "production_shard_id": "batch-0001",
            },
        }

    def test_parent_ledger_shard_does_not_require_per_batch_balance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "batch.jsonl"
            write_jsonl(manifest, [self._row(root, "scene-1", ("q1", "q2"))])
            report = inspect(None, manifest)
            self.assertTrue(report["ok"], report["errors"])
            self.assertEqual(
                report["manifest"]["production_shard"]["parent_assignment_count"], 3000
            )

    def test_parent_ledger_shard_rejects_duplicate_assignment_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "batch.jsonl"
            write_jsonl(manifest, [self._row(root, "scene-1", ("duplicate", "duplicate"))])
            report = inspect(None, manifest)
            self.assertFalse(report["ok"])
            self.assertTrue(any("duplicated" in value for value in report["errors"]))

    def test_epoch_accepts_multiple_shard_ids_from_one_parent_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "epoch.jsonl"
            first = self._row(root, "scene-1", ("q1", "q2"))
            second = self._row(root, "scene-2", ("q3", "q4"))
            second["metadata"]["production_shard_id"] = "batch-0002"
            write_jsonl(manifest, [first, second])
            report = inspect(None, manifest)
            self.assertTrue(report["ok"], report["errors"])
            shard = report["manifest"]["production_shard"]
            self.assertIsNone(shard["shard_id"])
            self.assertEqual(shard["shard_ids"], ["batch-0001", "batch-0002"])


if __name__ == "__main__":
    unittest.main()
