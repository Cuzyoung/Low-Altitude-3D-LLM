from __future__ import annotations

import unittest

from selfbench.stages.facts import EVENT_TYPES, _event_choices, build_facts


def _item_cross_modal() -> dict[str, object]:
    return {
        "passed": True,
        "support_view_count": 1,
        "support_views": ["view-0"],
        "projection_precision": 0.9,
        "mask_coverage": 0.9,
    }


class FactGenerationTest(unittest.TestCase):
    def test_flood_event_is_a_supported_four_choice_state(self) -> None:
        event_type = "flood_affected_infrastructure"
        self.assertIn(event_type, EVENT_TYPES)
        choices = _event_choices(event_type)
        self.assertEqual(len(choices), 4)
        self.assertEqual(choices[0]["value"], event_type)

    def test_semantic_count_uses_all_fused_entities(self) -> None:
        entities = []
        for index in range(6):
            entities.append({
                "entity_id": f"entity-{index}",
                "query_label": chr(ord("A") + min(index, 3)),
                "label": "car",
                "centroid": [float(index + 1), float(index % 2), 0.0],
                "point_query": {"entity_id": f"entity-{index}"},
                "image_evidence": [{"view_id": "view-0", "image": "view.jpg"}],
                "cross_modal": _item_cross_modal(),
            })
        road_members = [item["entity_id"] for item in entities]
        regions = []
        for index, label in enumerate(("road", "sidewalk", "building", "grass")):
            regions.append({
                "region_id": f"region-{index}",
                "query_label": chr(ord("W") + index),
                "label": label,
                "entity_ids": road_members if index == 0 else [],
                "point_query": {"region_id": f"region-{index}"},
                "image_evidence": [{"view_id": "view-0", "image": "view.jpg"}],
                "cross_modal": _item_cross_modal(),
            })
        graph = {
            "scene_id": "scene-count-all",
            "map_path": "scene.ply",
            "entities": entities,
            "regions": regions,
            "observers": [{
                "observer_id": "observer-0",
                "position": [0.0, 0.0, 0.0],
                "forward": [1.0, 0.0, 0.0],
                "up": [0.0, 0.0, 1.0],
            }],
            "events": [],
            "cross_modal": {"passed": True},
        }

        facts = build_facts(graph)
        count_fact = next(
            item for item in facts if item["question_type"] == "scene_semantic_count"
        )
        self.assertEqual(count_fact["answer_value"], "6")
        self.assertEqual(count_fact["entity_ids"], road_members)
        self.assertEqual(
            count_fact["evidence"]["evidence_3d"]["entity_ids"], road_members
        )

    def test_event_participant_outside_top_four_is_still_a_choice(self) -> None:
        entities = []
        for index in range(6):
            entities.append({
                "entity_id": f"entity-{index}",
                "query_label": chr(ord("A") + index),
                "label": "building",
                "centroid": [float(index + 1), 0.0, 0.0],
                "point_query": {"entity_id": f"entity-{index}"},
                "image_evidence": [{"view_id": "view-0", "image": "view.jpg"}],
                "cross_modal": _item_cross_modal(),
            })
        region = {
            "region_id": "region-water",
            "query_label": "W",
            "label": "water",
            "entity_ids": ["entity-5"],
            "point_query": {"region_id": "region-water"},
            "image_evidence": [{"view_id": "view-0", "image": "view.jpg"}],
            "cross_modal": _item_cross_modal(),
        }
        graph = {
            "scene_id": "scene-event-participant",
            "map_path": "scene.ply",
            "entities": entities,
            "regions": [region],
            "observers": [{
                "observer_id": "observer-0",
                "position": [0.0, 0.0, 0.0],
                "forward": [1.0, 0.0, 0.0],
                "up": [0.0, 0.0, 1.0],
            }],
            "events": [{
                "event_id": "event-1",
                "type": "flood_affected_infrastructure",
                "participants": ["entity-5"],
                "region_id": "region-water",
                "evidence": ["entity-5 is adjacent to region-water"],
                "severity": "medium",
            }],
            "cross_modal": {"passed": True},
        }

        facts = build_facts(graph)
        participant_fact = next(
            item for item in facts if item["question_type"] == "event_participant_grounding"
        )
        self.assertEqual(participant_fact["answer_value"], "entity-5")
        self.assertIn("entity-5", participant_fact["entity_ids"])
        self.assertEqual(len(participant_fact["entity_ids"]), 4)


if __name__ == "__main__":
    unittest.main()
