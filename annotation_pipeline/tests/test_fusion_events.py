from __future__ import annotations

import unittest

from selfbench.static_events import static_state_event


class StaticStateEventTest(unittest.TestCase):
    def test_building_region_membership_creates_auditable_neutral_state(self) -> None:
        entities = [{
            "entity_id": "entity-1",
            "label": "building",
            "point_query": "/queries/entity-1.npz",
        }]
        regions = [{
            "region_id": "region-1",
            "label": "earth, ground",
            "entity_ids": ["entity-1"],
            "point_query": "/queries/region-1.npz",
        }]

        event = static_state_event(entities, regions)

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event["type"], "infrastructure_ground_context")
        self.assertEqual(event["severity"], "low")
        self.assertTrue(event["gold_audit"]["passed"])
        self.assertEqual(event["gold_audit"]["rule_id"], "fused-entity-support-surface-v1")

    def test_vehicle_on_road_preserves_traffic_semantics(self) -> None:
        entities = [{
            "entity_id": "entity-1",
            "label": "car",
            "point_query": "/queries/entity-1.npz",
        }]
        regions = [{
            "region_id": "region-1",
            "label": "road, route",
            "entity_ids": ["entity-1"],
            "point_query": "/queries/region-1.npz",
        }]

        event = static_state_event(entities, regions)

        assert event is not None
        self.assertEqual(event["type"], "normal_traffic")
        self.assertEqual(event["severity"], "low")


if __name__ == "__main__":
    unittest.main()
