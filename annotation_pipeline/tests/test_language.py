from __future__ import annotations

import unittest

from selfbench.language import is_english_annotation, require_english_annotation


class EnglishLanguageContractTest(unittest.TestCase):
    def test_accepts_english_annotations(self) -> None:
        self.assertTrue(is_english_annotation({
            "question": "Where is Object A relative to observer O?",
            "options": ["left", "right", "in front", "behind"],
        }))

    def test_rejects_non_latin_script_drift(self) -> None:
        self.assertFalse(is_english_annotation("Object A is on the 左 side."))
        with self.assertRaisesRegex(ValueError, "must be English"):
            require_english_annotation("场景摘要", "scene_summary")


if __name__ == "__main__":
    unittest.main()
