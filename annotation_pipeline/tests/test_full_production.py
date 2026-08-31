from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from selfbench.full_production import _safe_release


class FullProductionControllerTest(unittest.TestCase):
    def test_safe_release_only_removes_batch_child(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "staging"
            batch = root / "batch-0001"
            batch.mkdir(parents=True)
            (batch / "asset.bin").write_bytes(b"data")
            _safe_release(batch, root)
            self.assertFalse(batch.exists())
            self.assertTrue(root.exists())
            with self.assertRaisesRegex(ValueError, "outside staging root"):
                _safe_release(root, root)


if __name__ == "__main__":
    unittest.main()
