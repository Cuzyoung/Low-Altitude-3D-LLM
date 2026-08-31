from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from selfbench.config import load_config
from selfbench.doctor import inspect
from selfbench.indexer import build_manifest
from selfbench.providers import CommandProvider, ProviderError


class ProductionReadinessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_config_rejects_command_without_output_contract(self) -> None:
        config = self.root / "bad.json"
        config.write_text(json.dumps({
            "providers": {
                "visual": {
                    "backend": "command",
                    "command": [sys.executable, "adapter.py", "{request}"],
                }
            }
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing placeholders"):
            load_config(config)

    def test_config_rejects_non_english_benchmark_language(self) -> None:
        config = self.root / "non-english.json"
        config.write_text(json.dumps({"qa": {"language": "zh-CN"}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "English-only"):
            load_config(config)

    def test_command_provider_never_reuses_stale_response(self) -> None:
        adapter = self.root / "no_output.py"
        adapter.write_text("raise SystemExit(0)\n", encoding="utf-8")
        output_dir = self.root / "provider"
        output_dir.mkdir()
        stale = output_dir / "noop.response.json"
        stale.write_text('{"stale": true}', encoding="utf-8")
        provider = CommandProvider({
            "command": [
                sys.executable,
                str(adapter),
                "--request",
                "{request}",
                "--output",
                "{output}",
            ]
        })
        with self.assertRaisesRegex(ProviderError, "did not create"):
            provider.invoke("noop", {"value": 1}, output_dir)
        self.assertFalse(stale.exists())

    def test_doctor_checks_manifest_and_demo_providers(self) -> None:
        images = self.root / "images" / "scene-a"
        images.mkdir(parents=True)
        (images / "view-1.jpg").write_bytes(b"demo")
        (images / "view-2.jpg").write_bytes(b"demo")
        manifest = self.root / "manifest.jsonl"
        build_manifest(self.root / "images", manifest, "subdirs", 2, "unit-test")
        report = inspect(None, manifest)
        self.assertTrue(report["ok"])
        self.assertEqual(report["manifest"]["scene_count"], 1)
        self.assertEqual(report["manifest"]["missing_image_count"], 0)
        self.assertEqual(set(report["providers"]), {
            "visual", "reconstruction", "fusion", "llm"
        })


if __name__ == "__main__":
    unittest.main()
