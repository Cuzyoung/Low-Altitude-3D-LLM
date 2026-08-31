#!/usr/bin/env python3
"""Persistent MapAnything reconstruction service for SelfBench."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mapanything.models import MapAnything
from mapanything.utils.image import load_images
from plyfile import PlyData, PlyElement


MODEL_REVISION = "a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa"
MODEL_ID = "facebook/map-anything"
MODEL_LICENSE = "CC-BY-NC-4.0"


def _cpu_array(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().float().cpu().numpy()
    result = np.asarray(value)
    if result.ndim and result.shape[0] == 1:
        result = result[0]
    return result


def _write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    if len(points) != len(colors) or not len(points):
        raise ValueError("point cloud requires equally sized non-empty points and colors")
    vertices = np.empty(
        len(points),
        dtype=[
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("alpha", "u1"),
        ],
    )
    vertices["x"], vertices["y"], vertices["z"] = points.T.astype(np.float32)
    vertices["red"], vertices["green"], vertices["blue"] = colors.T.astype(np.uint8)
    vertices["alpha"] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertices, "vertex")], text=False, byte_order="<").write(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class MapAnythingRuntime:
    def __init__(self, model_path: Path, device: str, verify_repeat: bool = True) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        self.model_path = model_path.resolve()
        self.device = torch.device(device)
        self.model = MapAnything.from_pretrained(
            str(self.model_path), local_files_only=True
        ).to(self.device).eval()
        self.verify_repeat = verify_repeat
        self.lock = threading.Lock()

    def _infer(self, views: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self.model.infer(
            views,
            memory_efficient_inference=True,
            use_amp=True,
            amp_dtype="bf16",
            apply_mask=True,
            mask_edges=True,
            apply_confidence_mask=False,
            confidence_percentile=10,
        )

    @staticmethod
    def _cloud_for_repeat(predictions: list[dict[str, Any]]) -> np.ndarray:
        chunks = []
        for prediction in predictions:
            points = _cpu_array(prediction["pts3d"])
            mask = _cpu_array(prediction["mask"]).astype(bool).squeeze()
            valid = mask & np.isfinite(points).all(axis=-1)
            chunks.append(points[valid].astype(np.float32))
        return np.concatenate(chunks, axis=0)

    @staticmethod
    def _repeat_metrics(primary: np.ndarray, repeat: np.ndarray) -> dict[str, Any]:
        first_center = np.median(primary, axis=0)
        second_center = np.median(repeat, axis=0)
        first_extent = np.quantile(primary, 0.95, axis=0) - np.quantile(primary, 0.05, axis=0)
        second_extent = np.quantile(repeat, 0.95, axis=0) - np.quantile(repeat, 0.05, axis=0)
        center_drift = float(
            np.linalg.norm(second_center - first_center)
            / max(float(np.linalg.norm(first_extent)), 1e-6)
        )
        ratios = second_extent / np.maximum(first_extent, 1e-6)
        stable = center_drift <= 0.03 and bool(np.all((ratios >= 0.80) & (ratios <= 1.25)))
        return {
            "stable": stable,
            "not_run": False,
            "center_drift": center_drift,
            "extent_ratio": float(np.median(ratios)),
            "extent_ratios_xyz": ratios.astype(float).tolist(),
            "primary_point_count": int(len(primary)),
            "repeat_point_count": int(len(repeat)),
        }

    def reconstruct(self, payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
        scene = dict(payload["scene"])
        images = [str(Path(item).resolve()) for item in scene.get("images") or []]
        if not images or any(not Path(item).is_file() for item in images):
            raise ValueError("MapAnything requires existing normalized scene images")
        views = load_images(images, verbose=False)
        with self.lock:
            predictions = self._infer(views)
            repeat_predictions = self._infer(views) if self.verify_repeat else None
        if repeat_predictions is None:
            repeat_metrics = {
                "stable": False,
                "not_run": True,
                "center_drift": None,
                "extent_ratio": None,
            }
        else:
            repeat_metrics = self._repeat_metrics(
                self._cloud_for_repeat(predictions),
                self._cloud_for_repeat(repeat_predictions),
            )
            del repeat_predictions
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        output_dir.mkdir(parents=True, exist_ok=True)
        dense_dir = output_dir / "dense_views"
        dense_dir.mkdir(parents=True, exist_ok=True)
        all_points = []
        all_colors = []
        view_records = []
        offset = 0
        for index, (image, prediction) in enumerate(zip(images, predictions)):
            points = _cpu_array(prediction["pts3d"])
            points_cam = _cpu_array(prediction["pts3d_cam"])
            confidence = _cpu_array(prediction["conf"]).squeeze()
            mask = _cpu_array(prediction["mask"]).astype(bool).squeeze()
            rgb = _cpu_array(prediction["img_no_norm"])
            if rgb.shape[-1] != 3 or points.shape[-1] != 3:
                raise ValueError("unexpected MapAnything dense output shape")
            if confidence.shape != mask.shape or points.shape[:2] != mask.shape:
                raise ValueError(
                    "MapAnything point/confidence/mask grids do not share one pixel layout"
                )
            valid = mask & np.isfinite(points).all(axis=-1) & np.isfinite(confidence)
            selected_points = points[valid].astype(np.float32)
            selected_rgb = rgb[valid]
            if selected_rgb.max(initial=0) <= 1.5:
                selected_rgb = selected_rgb * 255.0
            selected_rgb = np.clip(np.rint(selected_rgb), 0, 255).astype(np.uint8)
            point_indices = np.full(valid.shape, -1, dtype=np.int64)
            point_indices[valid] = np.arange(offset, offset + len(selected_points), dtype=np.int64)
            offset += len(selected_points)
            all_points.append(selected_points)
            all_colors.append(selected_rgb)
            intrinsics = _cpu_array(prediction["intrinsics"]).astype(np.float32)
            camera_pose = _cpu_array(prediction["camera_poses"]).astype(np.float32)
            sidecar_path = dense_dir / f"view-{index:03d}.npz"
            np.savez_compressed(
                sidecar_path,
                pts3d=points.astype(np.float32),
                pts3d_cam=points_cam.astype(np.float32),
                confidence=confidence.astype(np.float32),
                valid_mask=valid,
                point_indices=point_indices,
                intrinsics=intrinsics,
                camera_pose=camera_pose,
            )
            rotation = camera_pose[:3, :3]
            view_records.append({
                "view_id": f"view-{index:03d}",
                "image": image,
                "position": camera_pose[:3, 3].astype(float).tolist(),
                "forward": rotation[:, 2].astype(float).tolist(),
                "up": (-rotation[:, 1]).astype(float).tolist(),
                "intrinsics": intrinsics.astype(float).tolist(),
                "camera_pose": camera_pose.astype(float).tolist(),
                "dense_sidecar": str(sidecar_path.resolve()),
                "valid_point_count": int(valid.sum()),
                "image_height": int(valid.shape[0]),
                "image_width": int(valid.shape[1]),
            })
        cloud = np.concatenate(all_points, axis=0)
        colors = np.concatenate(all_colors, axis=0)
        map_path = output_dir / "scene.ply"
        _write_ply(map_path, cloud, colors)
        map_digest = _sha256(map_path)
        provenance = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "license": MODEL_LICENSE,
            "model_path": str(self.model_path),
            "source_images": images,
            "source_pointcloud_path": (scene.get("metadata") or {}).get("pointcloud_path"),
            "reused_source_pointcloud": False,
            "point_order": "view-major, row-major valid-mask order",
            "map_sha256": map_digest,
        }
        provenance_path = output_dir / "provenance.json"
        provenance_path.write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return {
            "scene_id": scene["scene_id"],
            "map_path": str(map_path.resolve()),
            "point_count": int(len(cloud)),
            "point_order_id": f"mapanything-view-major-valid-v1:{map_digest[:16]}",
            "coordinate_frame": "mapanything-world-cam0-opencv-rdf-v1",
            "views": view_records,
            "primary_repeat": repeat_metrics,
            "provenance_path": str(provenance_path.resolve()),
            "provider": "mapanything-service",
        }


class Handler(BaseHTTPRequestHandler):
    runtime: MapAnythingRuntime

    def _json(self, status: int, value: dict[str, Any]) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._json(200, {"ok": True, "model": MODEL_ID, "revision": MODEL_REVISION})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/invoke":
            self._json(404, {"error": "not found"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(size).decode("utf-8"))
            if request.get("task") != "reconstruct_scene":
                raise ValueError("MapAnything service only supports reconstruct_scene")
            result = self.runtime.reconstruct(
                request["payload"], Path(request["output_dir"])
            )
        except Exception as exc:
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._json(200, result)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-repeat", action="store_true")
    args = parser.parse_args()
    Handler.runtime = MapAnythingRuntime(
        args.model, args.device, verify_repeat=not args.skip_repeat
    )
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
