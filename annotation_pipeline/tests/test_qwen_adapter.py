from __future__ import annotations

import unittest
from unittest.mock import patch

from adapters.qwen_vllm_adapter import (
    _compact_payload,
    _max_tokens_for_task,
    _parse_json_content,
    _task_prompt,
)


class QwenAdapterTest(unittest.TestCase):
    def test_non_thinking_json_parser_accepts_plain_or_fenced_object(self) -> None:
        self.assertEqual(_parse_json_content('{"summary":"ok"}'), {"summary": "ok"})
        self.assertEqual(
            _parse_json_content('```json\n{"questions": {"qa-1": "Where is A?"}}\n```'),
            {"questions": {"qa-1": "Where is A?"}},
        )
        with self.assertRaises(ValueError):
            _parse_json_content('[1, 2]')

    def test_prompt_forbids_invention(self) -> None:
        prompt = _task_prompt("summarize_scene", {"scene_id": "scene-1"})
        self.assertIn("grounded only", prompt)
        self.assertIn("English", prompt)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            _task_prompt("unknown", {})

    def test_qa_prompt_drops_large_cross_modal_assets(self) -> None:
        payload = {
            "questions": [{
                "qa_id": "qa-1",
                "question": "Where is Object A?",
                "options": {"A": "left", "B": "right", "C": "front", "D": "behind"},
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

    def test_summary_compaction_keeps_event_semantics_without_audit_paths(self) -> None:
        payload = {
            "scene_graph": {
                "events": [{
                    "event_id": "event-1",
                    "type": "vehicle-on-road",
                    "status": "observed",
                    "evidence": ["entity-1 is supported by region-1"],
                    "gold_audit": {
                        "inputs": ["/large/local/mask.png"],
                        "rule_id": "vehicle-on-road-v1",
                        "passed": True,
                    },
                }],
            },
        }
        event = _compact_payload("summarize_scene", payload)["scene_graph"]["events"][0]
        self.assertEqual(event["event_id"], "event-1")
        self.assertEqual(event["audit_rule_id"], "vehicle-on-road-v1")
        self.assertTrue(event["audit_passed"])
        self.assertNotIn("gold_audit", event)
        self.assertNotIn("mask.png", str(event))

    def test_global_output_limit_does_not_override_task_safe_budget(self) -> None:
        with patch.dict("os.environ", {"SELFBENCH_QWEN_MAX_TOKENS": "4096"}, clear=True):
            self.assertEqual(_max_tokens_for_task("summarize_scene"), 2048)
            self.assertEqual(_max_tokens_for_task("rewrite_qa"), 1536)
            self.assertEqual(_max_tokens_for_task("answer_check"), 512)
        with patch.dict(
            "os.environ",
            {
                "SELFBENCH_QWEN_MAX_TOKENS": "4096",
                "SELFBENCH_QWEN_SUMMARIZE_SCENE_MAX_TOKENS": "768",
            },
            clear=True,
        ):
            self.assertEqual(_max_tokens_for_task("summarize_scene"), 768)


if __name__ == "__main__":
    unittest.main()
