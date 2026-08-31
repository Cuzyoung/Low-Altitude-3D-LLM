from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from selfbench.io import write_json
from selfbench.production_epoch import run_production_epoch


class ProductionEpochTest(unittest.TestCase):
    def test_target_and_refill_share_one_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "target.jsonl"
            reserve = root / "reserve.jsonl"
            target.write_text("", encoding="utf-8")
            reserve.write_text("", encoding="utf-8")
            spec = root / "spec.json"
            write_json(spec, {
                "schema_version": "selfbench-production-epoch-v1",
                "epoch_id": "epoch-test",
                "target_manifest": str(target),
                "reserve_manifest": str(reserve),
                "staging_root": str(root / "staging"),
                "blob_manager": str(root / "blob_manager.py"),
                "max_refill_rounds": 3,
                "seed": 7,
            })
            processing = {"status": "completed", "invocation_failure_count": 0}
            refill_reports = [
                {"replacement_scene_count": 1},
                {"replacement_scene_count": 0},
            ]
            with (
                patch("selfbench.production_epoch.process_manifest", return_value=processing) as run,
                patch("selfbench.production_epoch.build_refill_manifest", side_effect=refill_reports) as refill,
                patch("selfbench.production_epoch.fetch_manifest_assets", return_value={"failures": []}),
                patch("selfbench.production_epoch.inspect", return_value={"ok": True, "errors": []}),
            ):
                report = run_production_epoch(
                    spec, root / "run", root / "config.json", workers=3
                )
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["refill_round_count"], 1)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(refill.call_count, 2)


if __name__ == "__main__":
    unittest.main()
