from __future__ import annotations

import unittest

from adapters.qwen_vllm_adapter import _compact_payload, _parse_json_content, _task_prompt


class QwenAdapterTest(unittest.TestCase):
    def test_non_thinking_json_parser_accepts_plain_or_fenced_object(self) -> None:
        self.assertEqual(_parse_json_content('{"summary":"ok"}'), {"summary": "ok"})
        self.assertEqual(
            _parse_json_content('```json\n{"questions": {"qa-1": "问题"}}\n```'),
            {"questions": {"qa-1": "问题"}},
        )
        with self.assertRaises(ValueError):
            _parse_json_content('[1, 2]')

    def test_prompt_forbids_invention(self) -> None:
        prompt = _task_prompt("summarize_scene", {"scene_id": "scene-1"})
        self.assertIn("grounded only", prompt)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            _task_prompt("unknown", {})

    def test_qa_prompt_drops_large_cross_modal_assets(self) -> None:
        payload = {
            "questions": [{
                "qa_id": "qa-1",
                "question": "对象 A 在哪里？",
                "options": {"A": "左", "B": "右", "C": "前", "D": "后"},
                "pointcloud_input": {"map_path": "/large/scene.ply", "queries": {"A": {}}},
                "visual_input": {"items": [{"mask": "x" * 10000}]},
                "cross_modal_checks": {"audit": "y" * 10000},
                "answer": "A",
            }],
        }
        rewrite = _compact_payload("rewrite_qa", payload)
        review = _compact_payload("answer_check", payload)
        self.assertNotIn("pointcloud_input", rewrite["questions"][0])
        self.assertNotIn("visual_input", review["questions"][0])
        self.assertEqual(review["questions"][0]["answer"], "A")
        self.assertLess(len(_task_prompt("rewrite_qa", payload)), 1000)


if __name__ == "__main__":
    unittest.main()
