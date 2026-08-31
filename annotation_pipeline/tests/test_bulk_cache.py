from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from selfbench.bulk_cache import mirror_dataset_roots
from selfbench.fetch import fetch_manifest_assets
from selfbench.io import read_jsonl, write_jsonl


class BulkSourceCacheTest(unittest.TestCase):
    def test_completed_root_is_reused_without_another_download(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            remote_root = "sftdata/VQA/example/images"

            def fake_download(command, **kwargs):
                destination = Path(command[-1])
                destination.mkdir(parents=True, exist_ok=True)
                (destination / "view.jpg").write_bytes(b"image")
                return subprocess.CompletedProcess(command, 0)

            with patch("selfbench.bulk_cache.subprocess.run", side_effect=fake_download) as run:
                first = mirror_dataset_roots(
                    cache,
                    Path("/tools/blob_manager.py"),
                    roots=(remote_root,),
                    workers=1,
                )
                second = mirror_dataset_roots(
                    cache,
                    Path("/tools/blob_manager.py"),
                    roots=(remote_root,),
                    workers=1,
                )

            self.assertEqual(first["status"], "completed")
            self.assertTrue(second["roots"][remote_root]["reused"])
            self.assertEqual(run.call_count, 1)

    def test_manifest_is_indexed_from_completed_bulk_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            image = cache / "sftdata/VQA/example/images/view.jpg"
            pointcloud = cache / "Pointcloud-VQA/example/scene.ply"
            image.parent.mkdir(parents=True)
            pointcloud.parent.mkdir(parents=True)
            image.write_bytes(b"image")
            pointcloud.write_bytes(b"ply")
            source_manifest = root / "remote.jsonl"
            local_manifest = root / "local.jsonl"
            write_jsonl(source_manifest, [{
                "scene_id": "scene-1",
                "images": ["/sftdata/VQA/example/images/view.jpg"],
                "metadata": {
                    "pointcloud_path": "/Pointcloud-VQA/example/scene.ply"
                },
            }])

            report = fetch_manifest_assets(
                source_manifest,
                root / "unused-exact-staging",
                local_manifest,
                Path("/tools/blob_manager.py"),
                source_cache_root=cache,
            )

            row = read_jsonl(local_manifest)[0]
            self.assertEqual(report["mode"], "bulk-cache-index")
            self.assertEqual(report["downloaded_count"], 0)
            self.assertEqual(report["reused_count"], 2)
            self.assertEqual(Path(row["images"][0]), image.resolve())
            self.assertEqual(
                Path(row["metadata"]["pointcloud_path"]), pointcloud.resolve()
            )


if __name__ == "__main__":
    unittest.main()
