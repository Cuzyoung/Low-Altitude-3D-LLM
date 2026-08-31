from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).parents[1] / "scripts" / "gpu_inference_window.py"
SPEC = importlib.util.spec_from_file_location("gpu_inference_window", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class GPUWindowTest(unittest.TestCase):
    def test_exact_keepalive_detection(self) -> None:
        with patch.object(MODULE, "_command", return_value=["python", "/blob/thinking.py"]):
            self.assertTrue(MODULE._is_keepalive(10))
        with patch.object(MODULE, "_command", return_value=["python", "/tmp/thinking.py"]):
            self.assertFalse(MODULE._is_keepalive(11))

    def test_report_is_atomic_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            MODULE._write_report(path, {"status": "ok"})
            self.assertEqual(path.read_text(encoding="utf-8").strip(), '{\n  "status": "ok"\n}')


if __name__ == "__main__":
    unittest.main()
