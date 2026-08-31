from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from selfbench.quality_audit import build_quality_audit


class QualityAuditTest(unittest.TestCase):
    def test_summarizes_accepted_and_rejected_attempts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            for number, accepted in enumerate((True, False)):
                scene = run / "scenes" / f"scene-{number}"
                (scene / "00_ingest").mkdir(parents=True)
                (scene / "30_fusion").mkdir()
                (scene / "70_validation").mkdir()
                (scene / "00_ingest" / "scene.json").write_text(json.dumps({
                    "scene_id": f"scene-{number}", "source": "demo", "media_type": "single_image",
                    "metadata": {"dataset": "Demo"},
                }))
                (scene / "30_fusion" / "scene_graph.json").write_text(json.dumps({
                    "point_count": 100, "entities": [{"cross_modal": {
                        "projection_precision": .9, "mask_coverage": .8,
                        "support_view_count": 1, "point_count": 20,
                    }}], "regions": [], "events": [], "cross_modal": {
                        "passed": accepted, "eligible_entity_count": int(accepted),
                    },
                }))
                (scene / "70_validation" / "report.json").write_text(json.dumps({"ok": accepted}))
                state = {"stages": {"validate": {"status": "completed" if accepted else "failed", "error": "no evidence"}}}
                (scene / "state.json").write_text(json.dumps(state))
                if accepted:
                    (scene / "final").mkdir()
                    (scene / "final" / "questions.jsonl").write_text("{}\n")
            report = build_quality_audit(run, root / "out")
            self.assertEqual(report["scope"]["attempted_scene_count"], 2)
            self.assertEqual(report["scope"]["accepted_scene_count"], 1)
            self.assertEqual(report["by_dataset"]["Demo"]["rejected"], 1)
            self.assertFalse(report["calibration_decision"]["automatic_threshold_change"])
            self.assertTrue((root / "out" / "quality_audit.html").is_file())


if __name__ == "__main__":
    unittest.main()
