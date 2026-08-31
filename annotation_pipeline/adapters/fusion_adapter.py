#!/usr/bin/env python3
"""Lift audited 2D masks through MapAnything dense sidecars into point queries."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(ROOT))

from query_roles import entity_query_label, region_query_label
from plyfile import PlyData
from selfbench.static_events import static_state_event


def _entity_priority(item: dict[str, Any]) -> tuple[int, str]:
    label = str(item.get("label", "")).lower()
    if "person" in label:
        rank = 0
    elif any(value in label for value in ("car", "vehicle", "truck", "bus", "van", "bicycle", "motorbike")):
        rank = 1
    elif any(value in label for value in ("building", "house", "bridge", "tower")):
        rank = 2
    else:
        rank = 3
    return rank, str(item["entity_id"])


def _region_priority(item: dict[str, Any]) -> tuple[int, int, str]:
    label = str(item.get("label", "")).lower()
    order = ("road", "sidewalk", "crosswalk", "building", "grass", "field", "water")
    rank = next((index for index, value in enumerate(order) if value in label), len(order))
    return rank, -len(item.get("entity_ids", [])), str(item["region_id"])


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_indices(path: Path, indices: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("point query must be a non-empty vector")
    np.savez_compressed(path, indices=np.unique(indices.astype("<i8")))


def _load_xyz(map_path: Path) -> np.ndarray:
    vertices = PlyData.read(map_path, mmap=True)["vertex"].data
    required = {"x", "y", "z"}
    names = set(vertices.dtype.names or ())
    if not required.issubset(names):
        raise ValueError(f"PLY has no x/y/z vertex fields: {map_path}")
    return np.column_stack((vertices["x"], vertices["y"], vertices["z"]))


def _mask_from_evidence(evidence: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    mask_path = evidence.get("mask_path") or evidence.get("mask")
    if not mask_path:
        raise ValueError("formal fusion requires a SAM2 mask_path; bbox-only evidence is rejected")
    with Image.open(Path(str(mask_path))) as image:
        mask = image.convert("L")
        if mask.size != (shape[1], shape[0]):
            mask = mask.resize((shape[1], shape[0]), resample=Image.Resampling.NEAREST)
        return np.asarray(mask) > 0


def _view_lookup(reconstruction: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for view in reconstruction["views"]:
        result[str(view["view_id"])] = view
        result[str(Path(view["image"]).resolve())] = view
    return result


def _lift_item(
    item: dict[str, Any],
    views: dict[str, dict[str, Any]],
    xyz: np.ndarray,
    output_path: Path,
    required_support_views: int,
    thresholds: dict[str, Any],
    repeat: dict[str, Any],
) -> dict[str, Any] | None:
    all_indices: list[np.ndarray] = []
    support_views: list[str] = []
    coverages: list[float] = []
    mask_scores: list[float] = []
    accepted_evidence: list[dict[str, Any]] = []
    for evidence in item.get("image_evidence") or []:
        view = views.get(str(evidence.get("view_id")))
        if view is None and evidence.get("image"):
            view = views.get(str(Path(str(evidence["image"])).resolve()))
        if view is None:
            continue
        with np.load(Path(view["dense_sidecar"]), allow_pickle=False) as dense:
            point_indices = dense["point_indices"]
            valid = dense["valid_mask"].astype(bool)
        mask = _mask_from_evidence(evidence, valid.shape)
        mask_pixels = int(mask.sum())
        if mask_pixels == 0:
            continue
        selected = point_indices[mask & valid]
        selected = selected[selected >= 0]
        coverage = len(selected) / mask_pixels
        mask_score = float(evidence.get("mask_score", evidence.get("confidence", 0.0)))
        if coverage < float(thresholds["min_mask_coverage"]):
            continue
        if mask_score < float(thresholds["min_projection_precision"]):
            continue
        all_indices.append(selected.astype(np.int64))
        support_views.append(str(view["view_id"]))
        coverages.append(coverage)
        mask_scores.append(mask_score)
        accepted_evidence.append(evidence)
    support_views = sorted(set(support_views))
    if len(support_views) < required_support_views or not all_indices:
        return None
    indices = np.unique(np.concatenate(all_indices))
    if len(indices) == 0 or int(indices[-1]) >= len(xyz):
        return None
    points = xyz[indices]
    finite = np.isfinite(points).all(axis=1)
    indices, points = indices[finite], points[finite]
    if len(indices) == 0:
        return None
    repeat_ok = bool(repeat.get("stable"))
    if not repeat_ok:
        return None
    _write_indices(output_path, indices)
    result = dict(item)
    result["image_evidence"] = accepted_evidence
    result["centroid"] = np.median(points, axis=0).astype(float).tolist()
    result["extent"] = (np.quantile(points, 0.95, axis=0) - np.quantile(points, 0.05, axis=0)).astype(float).tolist()
    result["point_query"] = str(output_path.resolve())
    result["support_views"] = support_views
    result["cross_modal"] = {
        "passed": True,
        "support_views": support_views,
        "support_view_count": len(support_views),
        "point_count": int(len(indices)),
        "projection_precision": min(mask_scores),
        "mask_coverage": min(coverages),
        "repeat_center_drift": repeat.get("center_drift"),
        "extent_ratio": repeat.get("extent_ratio"),
        "sampling_stable": repeat_ok,
    }
    return result


def fuse(payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    visual = payload["visual"]
    reconstruction = payload["reconstruction"]
    thresholds = payload["thresholds"]
    map_path = Path(reconstruction["map_path"]).resolve()
    xyz = _load_xyz(map_path)
    if len(xyz) != int(reconstruction["point_count"]):
        raise ValueError("reconstruction point_count does not match PLY vertex count")
    views = _view_lookup(reconstruction)
    media_type = str((visual.get("input_provenance") or {}).get("media_type", "multi_image"))
    required = int((visual.get("input_provenance") or {}).get(
        "required_support_views", thresholds["min_support_views"]
    ))
    repeat = dict(reconstruction.get("primary_repeat") or {})
    query_dir = output_dir / "queries"

    entities = []
    for item in visual.get("entities") or []:
        entity_id = str(item["entity_id"])
        fused = _lift_item(
            item, views, xyz, query_dir / f"{entity_id}.npz",
            required, thresholds, repeat,
        )
        if fused is not None:
            entities.append(fused)
    entities.sort(key=_entity_priority)
    for index, item in enumerate(entities):
        item["query_label"] = entity_query_label(index)
    entity_ids = {item["entity_id"] for item in entities}

    regions = []
    for item in visual.get("regions") or []:
        region_id = str(item["region_id"])
        fused = _lift_item(
            item, views, xyz, query_dir / f"{region_id}.npz",
            required, thresholds, repeat,
        )
        if fused is not None:
            fused["entity_ids"] = [
                value for value in item.get("entity_ids", []) if value in entity_ids
            ]
            regions.append(fused)
    regions.sort(key=_region_priority)
    for index, item in enumerate(regions):
        item["query_label"] = region_query_label(index)
    query_labels = [item["query_label"] for item in entities + regions]
    if "O" in query_labels or len(query_labels) != len(set(query_labels)):
        raise ValueError("fused entity/region query labels must be unique and reserve O")
    region_ids = {item["region_id"] for item in regions}

    events = []
    for event in visual.get("event_candidates") or []:
        participants = [value for value in event.get("participants", []) if value in entity_ids]
        region_id = event.get("region_id")
        audit = dict(event.get("gold_audit") or {})
        if participants and region_id in region_ids and audit.get("passed"):
            value = dict(event)
            value["participants"] = participants
            events.append(value)
    if not events:
        fallback_event = static_state_event(entities, regions)
        if fallback_event is not None:
            events.append(fallback_event)

    observers = [
        {
            "observer_id": f"observer-{view['view_id']}",
            "source_view": view["view_id"],
            "position": view["position"],
            "forward": view["forward"],
            "up": view["up"],
        }
        for view in reconstruction["views"]
    ]
    passed_items = entities + regions
    cross_modal = {
        "passed": bool(entities) and all(item["cross_modal"]["passed"] for item in passed_items),
        "media_type": media_type,
        "required_support_views": required,
        "primary_repeat": repeat,
        "eligible_entity_count": len(entities),
        "eligible_region_count": len(regions),
        "rejected_entity_count": len(visual.get("entities") or []) - len(entities),
        "rejected_region_count": len(visual.get("regions") or []) - len(regions),
    }
    return {
        "scene_id": visual["scene_id"],
        "map_path": str(map_path),
        "point_count": int(len(xyz)),
        "point_order_id": reconstruction["point_order_id"],
        "coordinate_frame": reconstruction["coordinate_frame"],
        "observers": observers,
        "entities": entities,
        "regions": regions,
        "events": events,
        "cross_modal": cross_modal,
        "provider": "selfbench-mask-lift-v1",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.task != "fuse_cross_modal":
        raise SystemExit("fusion adapter only supports fuse_cross_modal")
    payload = json.loads(args.request.read_text(encoding="utf-8"))
    result = fuse(payload, args.output.parent)
    _write_json(args.output, result)


if __name__ == "__main__":
    main()
