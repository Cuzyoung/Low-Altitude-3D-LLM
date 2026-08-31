"""Deterministic static scene-state rules backed by fused 2D/3D evidence."""

from __future__ import annotations

from typing import Any


VEHICLE_LABELS = ("car", "vehicle", "truck", "bus", "van", "bicycle", "motorbike")


def static_state_event(
    entities: list[dict[str, Any]],
    regions: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Create a neutral, fully auditable state when no stronger event survives fusion."""

    entity_by_id = {str(item["entity_id"]): item for item in entities}
    participant = region = None
    for candidate_region in regions[:4]:
        for entity_id in candidate_region.get("entity_ids") or []:
            if str(entity_id) in entity_by_id:
                participant = entity_by_id[str(entity_id)]
                region = candidate_region
                break
        if participant is not None:
            break
    if participant is None or region is None:
        return None

    entity_label = str(participant.get("label", "unknown")).lower()
    region_label = str(region.get("label", "unknown")).lower()
    severity = "low"
    if "person" in entity_label and "road" in region_label:
        state, severity = "pedestrian_unsafe_position", "high"
    elif "person" in entity_label and "sidewalk" in region_label:
        state = "pedestrian_safe_position"
    elif "person" in entity_label:
        state = "pedestrian_ground_context"
    elif any(label in entity_label for label in VEHICLE_LABELS) and "sidewalk" in region_label:
        state, severity = "vehicle_rule_violation", "high"
    elif any(label in entity_label for label in VEHICLE_LABELS) and "road" in region_label:
        state = "normal_traffic"
    elif any(label in entity_label for label in VEHICLE_LABELS):
        state = "vehicle_ground_context"
    elif any(label in entity_label for label in ("building", "house", "bridge", "tower")):
        state = "infrastructure_ground_context"
    elif any(label in entity_label for label in ("tree", "vegetation", "plant")):
        state = "vegetation_ground_context"
    else:
        state = "object_region_context"

    entity_id = str(participant["entity_id"])
    region_id = str(region["region_id"])
    return {
        "event_id": "event-static-state-001",
        "type": state,
        "participants": [entity_id],
        "region_id": region_id,
        "evidence": [
            f"{entity_id} has audited support-surface membership in {region_id} "
            f"({entity_label} on {region_label})"
        ],
        "severity": severity,
        "status": "programmatically_audited_static_state",
        "gold_audit": {
            "passed": True,
            "rule_id": "fused-entity-support-surface-v1",
            "inputs": [
                entity_id,
                region_id,
                str(participant["point_query"]),
                str(region["point_query"]),
            ],
            "meaning": (
                "Recomputable from frozen 2D support-surface membership after both the "
                "participant and region independently pass 3D mask-lift gates."
            ),
        },
    }
