from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from selfbench.query_contract import (
    SCHEMA_VERSION,
    file_sha256,
    read_index_npz,
    read_query_record,
    validate_index_npz,
    write_index_npz,
    write_query_record,
)


class QueryContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_dependency_free_npz_round_trip(self) -> None:
        path = self.root / "object-A.npz"
        write_index_npz(path, [0, 2, 7, 9])
        self.assertEqual(read_index_npz(path), [0, 2, 7, 9])
        self.assertEqual(validate_index_npz(path, point_count=10), [0, 2, 7, 9])
        with self.assertRaisesRegex(ValueError, "outside map point count"):
            validate_index_npz(path, point_count=9)

    def test_query_record_validates_relative_assets_and_observer(self) -> None:
        scene = self.root / "scene.ply"
        scene.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 8\nend_header\n")
        indices = self.root / "queries" / "object-A.npz"
        write_index_npz(indices, [1, 3, 5])
        query_path = self.root / "queries" / "query.json"
        record = {
            "schema_version": SCHEMA_VERSION,
            "qa_id": "qa-test",
            "scene_id": "scene-test",
            "map_path": "../scene.ply",
            "map_digest": file_sha256(scene),
            "point_count": 8,
            "point_order_id": "test-order-v1",
            "coordinate_frame": "selfbench-world-v1",
            "queries": {
                "A": {"entity_id": "entity-1", "point_index_path": "object-A.npz"},
                "O": {
                    "observer_id": "observer-1",
                    "coordinate": [0.0, 0.0, 0.0],
                    "forward_vector": [1.0, 0.0, 0.0],
                    "up_vector": [0.0, 0.0, 1.0],
                },
            },
            "language": "en",
            "question": "Which option is correct?",
            "options": {"A": "one", "B": "two", "C": "three", "D": "four"},
        }
        write_query_record(query_path, record)
        self.assertEqual(read_query_record(query_path), record)
        tampered = json.loads(query_path.read_text(encoding="utf-8"))
        tampered["map_digest"] = "sha256:bad"
        query_path.write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "map_digest"):
            read_query_record(query_path)


if __name__ == "__main__":
    unittest.main()
