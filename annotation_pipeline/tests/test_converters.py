from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from selfbench.converters import convert_query_to_colored_ply
from selfbench.query_contract import SCHEMA_VERSION, file_sha256, write_index_npz, write_query_record


class ColoredPointcloudConverterTest(unittest.TestCase):
    def test_recolors_roles_and_preserves_vertex_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene.ply"
            header = (
                b"ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
                b"property float x\nproperty float y\nproperty float z\n"
                b"property uchar red\nproperty uchar green\nproperty uchar blue\n"
                b"property uchar alpha\nend_header\n"
            )
            pack = struct.Struct("<fffBBBB")
            rows = [pack.pack(float(i), 0.0, 1.0, 10, 20, 30, 255) for i in range(4)]
            scene.write_bytes(header + b"".join(rows))
            query_dir = root / "queries"
            write_index_npz(query_dir / "a.npz", [1, 2])
            write_index_npz(query_dir / "b.npz", [2, 3])
            query_path = query_dir / "query.json"
            write_query_record(query_path, {
                "schema_version": SCHEMA_VERSION,
                "qa_id": "qa-test",
                "scene_id": "scene-test",
                "map_path": "../scene.ply",
                "map_digest": file_sha256(scene),
                "point_count": 4,
                "point_order_id": "order-v1",
                "coordinate_frame": "world-v1",
                "queries": {
                    "A": {"entity_id": "one", "point_index_path": "a.npz"},
                    "B": {"entity_id": "two", "point_index_path": "b.npz"},
                    "O": {
                        "coordinate": [0, 0, 0], "forward_vector": [1, 0, 0],
                        "up_vector": [0, 0, 1],
                    },
                },
                "question": "where?",
                "options": {"A": "left", "B": "right"},
            })
            result = convert_query_to_colored_ply(query_path, root / "out")
            payload = (root / "out" / "scene.colored.ply").read_bytes()[len(header):]
            unpacked = [pack.unpack_from(payload, i * pack.size) for i in range(4)]
            self.assertEqual([row[0] for row in unpacked], [0.0, 1.0, 2.0, 3.0])
            self.assertEqual(unpacked[0][3:6], (10, 20, 30))
            self.assertEqual(unpacked[1][3:6], (255, 64, 64))
            self.assertEqual(unpacked[2][3:6], (64, 128, 255))
            self.assertEqual(unpacked[3][3:6], (64, 128, 255))
            self.assertEqual(result["overlap_point_count"], 1)
            self.assertEqual(json.loads((root / "out" / "conversion.json").read_text())["qa_id"], "qa-test")


if __name__ == "__main__":
    unittest.main()
