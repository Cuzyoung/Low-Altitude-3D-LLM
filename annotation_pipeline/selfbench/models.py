"""Shared immutable models and stage layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SUBBENCHES = ("situated", "scene", "event")
QUESTION_TYPES = {
    "situated": (
        "situated_clock_direction",
        "situated_distance_choice",
        "situated_range_order",
        "situated_pair_direction",
        "situated_compositional_grounding",
    ),
    "scene": (
        "scene_object_recognition",
        "scene_semantic_count",
        "scene_object_relation",
        "scene_relational_grounding",
        "scene_layout_topology",
    ),
    "event": (
        "event_state_classification",
        "event_participant_grounding",
        "event_location_grounding",
        "event_evidence_selection",
        "event_severity_priority",
    ),
}
STAGE_DIRS = {
    "ingest": "00_ingest",
    "visual": "10_visual",
    "reconstruct": "20_3d",
    "fusion": "30_fusion",
    "summarize": "40_metadata",
    "facts": "50_facts",
    "qa": "60_qa",
    "validate": "70_validation",
    "export": "final",
}
STAGES = tuple(STAGE_DIRS)


@dataclass(frozen=True)
class SceneRecord:
    scene_id: str
    environment_id: str
    images: tuple[str, ...]
    source: str = "unlabeled-images"
    metadata: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "SceneRecord":
        scene_id = str(row.get("scene_id", "")).strip()
        environment_id = str(row.get("environment_id", scene_id)).strip()
        images = tuple(str(Path(item).resolve()) for item in row.get("images", []))
        if not scene_id:
            raise ValueError("scene_id is required")
        if not environment_id:
            raise ValueError(f"{scene_id}: environment_id is required")
        if not images:
            raise ValueError(f"{scene_id}: at least one image is required")
        return cls(
            scene_id=scene_id,
            environment_id=environment_id,
            images=images,
            source=str(row.get("source", "unlabeled-images")),
            metadata=dict(row.get("metadata") or {}),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "environment_id": self.environment_id,
            "images": list(self.images),
            "source": self.source,
            "metadata": self.metadata or {},
        }


@dataclass(frozen=True)
class StageContext:
    scene: SceneRecord
    run_root: Path
    config: dict[str, Any]

    @property
    def scene_root(self) -> Path:
        return self.run_root / "scenes" / self.scene.scene_id

    def stage_dir(self, stage: str) -> Path:
        return self.scene_root / STAGE_DIRS[stage]

    def stage_file(self, stage: str, name: str) -> Path:
        return self.stage_dir(stage) / name
