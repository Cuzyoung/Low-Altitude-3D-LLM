from __future__ import annotations

import unittest

from adapters.query_roles import entity_query_label, region_query_label


class FusionQueryLabelTest(unittest.TestCase):
    def test_large_scene_labels_are_unique_and_reserve_observer(self) -> None:
        entity_labels = [entity_query_label(index) for index in range(80)]
        region_labels = [region_query_label(index) for index in range(20)]
        labels = entity_labels + region_labels

        self.assertEqual(entity_labels[:4], ["A", "B", "C", "D"])
        self.assertEqual(region_labels[:4], ["W", "X", "Y", "Z"])
        self.assertNotIn("O", labels)
        self.assertEqual(len(labels), len(set(labels)))


if __name__ == "__main__":
    unittest.main()
