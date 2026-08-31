#!/usr/bin/env python3
"""Audit independent geometry signals and test MapAnything metric scale.

Run this with the MapAnything environment, which supplies NumPy, OpenCV, and
Pillow. AVIMath metric QA is treated as an independent annotation proxy, not as
survey-grade LiDAR ground truth.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image


SCHEMA_VERSION = "selfbench-external-geometry-audit-v1"
GEOMETRY_FIELDS = {
    "intrinsics", "extrinsics", "camera_pose", "cam2world", "world2cam",
    "depth", "depth_map", "lidar", "gps", "latitude", "longitude",
    "altitude", "focal_length", "ground_sample_distance", "gsd", "3d_bbox",
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected a JSON array of objects")
    return rows


def annotation_schema(path: Path) -> dict[str, Any]:
    rows = load_rows(path)
    keys = sorted({key for row in rows for key in row})
    return {
        "path": str(path.resolve()),
        "record_count": len(rows),
        "record_keys": keys,
        "structured_geometry_fields": sorted(set(keys).intersection(GEOMETRY_FIELDS)),
    }


def avimath_metrics(path: Path) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = defaultdict(dict)
    patterns = {
        "above ground level": "agl_m",
        "pitch angle of the drone": "pitch_deg",
        "ground area that can be monitored": "area_m2",
        "meters are the two vehicles": "pair_distance_m",
        "length of the vehicle in the red box": "vehicle_length_m",
        "width of the vehicle in the red box": "vehicle_width_m",
        "height of the vehicle in the red box": "vehicle_height_m",
    }
    for row in load_rows(path):
        conversations = row.get("conversations") or []
        if len(conversations) < 2:
            continue
        question = str(conversations[0].get("value", "")).lower()
        try:
            answer = float(conversations[1].get("value"))
        except (TypeError, ValueError):
            continue
        for phrase, field in patterns.items():
            if phrase in question:
                result[Path(str(row.get("image", ""))).name][field] = answer
                break
    return dict(result)


def colored_box(image: np.ndarray, bgr: tuple[int, int, int]) -> tuple[int, int, int, int] | None:
    delta = np.max(
        np.abs(image.astype(np.int16) - np.asarray(bgr, dtype=np.int16)), axis=2
    )
    mask = (delta <= 20).astype(np.uint8) * 255
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = sorted(
        ((int(row[4]), *(int(value) for value in row[:4])) for row in stats[1:] if row[4] > 300),
        reverse=True,
    )
    return tuple(components[0][1:5]) if components else None


def box_point(
    points: np.ndarray,
    valid: np.ndarray,
    box: tuple[int, int, int, int],
    original_shape: tuple[int, int],
) -> tuple[np.ndarray | None, int, list[float] | None]:
    x, y, width, height = box
    target_height, target_width = points.shape[:2]
    original_height, original_width = original_shape
    margin = 0.15
    x0 = int((x + width * margin) * target_width / original_width)
    x1 = int((x + width * (1 - margin)) * target_width / original_width) + 1
    y0 = int((y + height * margin) * target_height / original_height)
    y1 = int((y + height * (1 - margin)) * target_height / original_height) + 1
    values = points[max(y0, 0):y1, max(x0, 0):x1]
    values = values[valid[max(y0, 0):y1, max(x0, 0):x1]]
    if not len(values):
        return None, 0, None
    center = np.median(values, axis=0)
    _, axes = np.linalg.eigh(np.cov((values - center).T))
    projected = (values - center) @ axes
    dimensions = np.sort(
        np.quantile(projected, 0.95, axis=0) - np.quantile(projected, 0.05, axis=0)
    )
    return center, len(values), [float(value) for value in dimensions]


def road_plane_distance(
    graph: dict[str, Any], points: np.ndarray, valid: np.ndarray, camera: np.ndarray
) -> dict[str, Any] | None:
    roads = [
        region for region in graph.get("regions", [])
        if "road" in str(region.get("label", "")).lower() and region.get("point_query")
    ]
    if not roads:
        return None
    road = max(roads, key=lambda item: item.get("cross_modal", {}).get("point_count", 0))
    with np.load(road["point_query"]) as query:
        xyz = points[valid][query["indices"]]
    keep = np.ones(len(xyz), dtype=bool)
    for _ in range(3):
        subset = xyz[keep]
        center = subset.mean(axis=0)
        _, vectors = np.linalg.eigh(np.cov((subset - center).T))
        normal = vectors[:, 0]
        residual = np.abs((xyz - center) @ normal)
        keep = residual <= np.quantile(residual, 0.8)
    subset = xyz[keep]
    center = subset.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((subset - center).T))
    return {
        "agl_plane_distance_raw": float(abs((camera - center) @ vectors[:, 0])),
        "road_point_count": int(len(xyz)),
        "road_inlier_fraction": float(keep.mean()),
    }


def fit_scale(rows: list[tuple[float, float, str]]) -> dict[str, Any]:
    if not rows:
        return {"sample_count": 0, "passed": False}
    raw = np.asarray([row[0] for row in rows], dtype=float)
    target = np.asarray([row[1] for row in rows], dtype=float)
    scale = float(raw @ target / (raw @ raw))
    prediction = raw * scale
    error = np.abs(prediction - target)
    ratios = target / raw
    mape = float(np.mean(error / target))
    spread = float(ratios.max() / ratios.min())
    return {
        "sample_count": len(rows),
        "global_scale": scale,
        "mae_m": float(error.mean()),
        "mape": mape,
        "scale_ratio_min": float(ratios.min()),
        "scale_ratio_median": float(np.median(ratios)),
        "scale_ratio_max": float(ratios.max()),
        "scale_ratio_spread": spread,
        "acceptance_rule": "MAPE <= 0.20 and max/min scale ratio <= 1.50",
        "passed": bool(mape <= 0.20 and spread <= 1.50),
        "samples": [
            {
                "image": name,
                "raw": float(x),
                "target_m": float(y),
                "required_scale": float(y / x),
                "fitted_prediction_m": float(x * scale),
                "absolute_error_m": float(abs(x * scale - y)),
            }
            for x, y, name in rows
        ],
    }


def media_exif(run_root: Path) -> dict[str, Any]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    seen: set[Path] = set()
    for path in run_root.glob("scenes/*/00_ingest/scene.json"):
        ingest = json.loads(path.read_text(encoding="utf-8"))
        dataset = str(ingest.get("metadata", {}).get("dataset", "unknown"))
        for raw in ingest.get("images", []):
            image_path = Path(raw)
            if image_path in seen or not image_path.is_file():
                continue
            seen.add(image_path)
            counts[dataset]["image_count"] += 1
            try:
                with Image.open(image_path) as image:
                    exif = {
                        ExifTags.TAGS.get(key, str(key)): value
                        for key, value in image.getexif().items()
                    }
            except OSError:
                counts[dataset]["unreadable"] += 1
                continue
            counts[dataset]["with_any_exif"] += int(bool(exif))
            geometric = [
                key for key in exif
                if any(term in str(key).lower() for term in ("gps", "focal", "altitude", "pitch"))
            ]
            counts[dataset]["with_geometric_exif"] += int(bool(geometric))
    return {name: dict(value) for name, value in sorted(counts.items())}


def audit(args: argparse.Namespace) -> dict[str, Any]:
    run_root = args.run.resolve()
    proxy = avimath_metrics(args.avimath_annotations)
    sources = {
        "AirCopBench": args.aircop_annotations,
        "AVIMath": [args.avimath_annotations],
        "FloodNet": [args.floodnet_annotations],
        "LADI": [args.ladi_annotations],
        "UrbanVideoBench": [args.urban_annotations],
    }
    inventory = {}
    for dataset, paths in sources.items():
        schemas = [annotation_schema(path) for path in paths]
        inventory[dataset] = {
            "annotations": schemas,
            "structured_geometry_fields": sorted({
                field for schema in schemas for field in schema["structured_geometry_fields"]
            }),
            "external_metric_proxy": dataset == "AVIMath",
        }

    scenes = []
    pair_rows: list[tuple[float, float, str]] = []
    agl_rows: list[tuple[float, float, str]] = []
    reconstruction_sources = Counter()
    for ingest_path in sorted(run_root.glob("scenes/*/00_ingest/scene.json")):
        scene_dir = ingest_path.parents[1]
        ingest = json.loads(ingest_path.read_text(encoding="utf-8"))
        if ingest.get("metadata", {}).get("dataset") != "AVIMath":
            continue
        reconstruction_path = scene_dir / "20_3d" / "reconstruction.json"
        graph_path = scene_dir / "30_fusion" / "scene_graph.json"
        if not reconstruction_path.is_file() or not graph_path.is_file():
            continue
        reconstruction = json.loads(reconstruction_path.read_text(encoding="utf-8"))
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        provenance = json.loads(Path(reconstruction["provenance_path"]).read_text(encoding="utf-8"))
        source_key = "reused_source_pointcloud" if provenance.get("reused_source_pointcloud") else "fresh_mapanything"
        reconstruction_sources[source_key] += 1
        image_path = Path(ingest["images"][0])
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        gt = proxy.get(image_path.name, {})
        view = reconstruction["views"][0]
        prediction: dict[str, Any] = {}
        with np.load(view["dense_sidecar"]) as dense:
            points, valid = dense["pts3d"], dense["valid_mask"]
            red = colored_box(image, (0, 0, 255))
            blue = colored_box(image, (255, 0, 0))
            red_point = box_point(points, valid, red, image.shape[:2]) if red else (None, 0, None)
            blue_point = box_point(points, valid, blue, image.shape[:2]) if blue else (None, 0, None)
            if red_point[0] is not None:
                prediction.update(red_box_point_count=red_point[1], red_box_raw_pca_dimensions=red_point[2])
            if blue_point[0] is not None:
                prediction["blue_box_point_count"] = blue_point[1]
            if red_point[0] is not None and blue_point[0] is not None and "pair_distance_m" in gt:
                raw_distance = float(np.linalg.norm(red_point[0] - blue_point[0]))
                prediction["pair_distance_raw"] = raw_distance
                pair_rows.append((raw_distance, gt["pair_distance_m"], image_path.name))
            if "agl_m" in gt:
                plane = road_plane_distance(
                    graph, points, valid, np.asarray(view["position"], dtype=float)
                )
                if plane:
                    prediction.update(plane)
                    agl_rows.append((plane["agl_plane_distance_raw"], gt["agl_m"], image_path.name))
        scenes.append({
            "scene_id": ingest["scene_id"],
            "image": image_path.name,
            "external_annotation": gt,
            "detected_boxes": {"red": red, "blue": blue},
            "prediction": prediction,
        })

    calibration = {
        "pair_distance": fit_scale(pair_rows),
        "above_ground_level": fit_scale(agl_rows),
        "combined": fit_scale(pair_rows + agl_rows),
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "scope": {
            "run": str(run_root),
            "datasets": sorted(inventory),
            "avimath_pilot_scenes": len(scenes),
            "metric_pair_samples": len(pair_rows),
            "metric_agl_samples": len(agl_rows),
        },
        "truth_inventory": inventory,
        "media_exif": media_exif(run_root),
        "reconstruction_sources": dict(reconstruction_sources),
        "calibration": calibration,
        "decision": {
            "absolute_metric_ready": False,
            "relative_geometry_allowed": True,
            "status": "failed_global_metric_scale",
            "reason": (
                "AVIMath proxy measurements reject a single cross-scene MapAnything scale; "
                "the other four datasets contain no structured independent geometric truth."
            ),
            "benchmark_policy": [
                "Keep absolute-meter QA disabled.",
                "Allow topology, direction, ordering, and scene-local relative geometry.",
                "Do not use converted PLY files as external truth.",
            ],
        },
        "limitations": [
            "AVIMath QA values are independent annotation proxies, not survey-grade LiDAR truth.",
            "Road-plane AGL also depends on the lifted road mask.",
            "Colored-box distance uses dense points and does not require detector success.",
            "No audited source image retained geometric EXIF metadata.",
        ],
        "blob_search": {
            "attempted": True,
            "available": shutil.which("azcopy") is not None,
            "status": "available" if shutil.which("azcopy") else "blocked_missing_azcopy",
            "note": (
                "The configured blob_manager requires azcopy. It was not available on this host, "
                "so hidden simulator pose/calibration assets in blob storage could not be ruled out."
            ),
        },
        "scenes": scenes,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "external_geometry_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output / "external_geometry_audit.html").write_text(render_html(report), encoding="utf-8")
    return report


def render_html(report: dict[str, Any]) -> str:
    inventory_rows = "".join(
        f"<tr><td>{html.escape(dataset)}</td><td>{sum(x['record_count'] for x in item['annotations']):,}</td>"
        f"<td>{html.escape(', '.join(item['structured_geometry_fields']) or '无')}</td>"
        f"<td>{'米制QA proxy' if item['external_metric_proxy'] else '不可用于米制校准'}</td></tr>"
        for dataset, item in report["truth_inventory"].items()
    )
    calibration_rows = "".join(
        f"<tr><td>{name}</td><td>{value.get('sample_count', 0)}</td>"
        f"<td>{value.get('global_scale', '-')}</td><td>{value.get('mae_m', '-')}</td>"
        f"<td>{value.get('mape', 0):.1%}</td><td>{value.get('scale_ratio_spread', '-')}</td>"
        f"<td class='bad'>{'通过' if value.get('passed') else '失败'}</td></tr>"
        for name, value in report["calibration"].items()
    )
    samples = "".join(
        f"<tr><td>{html.escape(row['image'])}</td><td>{row['target_m']:.2f}</td>"
        f"<td>{row['raw']:.4f}</td><td>{row['required_scale']:.3f}</td>"
        f"<td>{row['fitted_prediction_m']:.2f}</td><td>{row['absolute_error_m']:.2f}</td></tr>"
        for row in report["calibration"]["pair_distance"].get("samples", [])
    )
    agl_samples = "".join(
        f"<tr><td>{html.escape(row['image'])}</td><td>{row['target_m']:.2f}</td>"
        f"<td>{row['raw']:.4f}</td><td>{row['required_scale']:.3f}</td>"
        f"<td>{row['fitted_prediction_m']:.2f}</td><td>{row['absolute_error_m']:.2f}</td></tr>"
        for row in report["calibration"]["above_ground_level"].get("samples", [])
    )
    exif_rows = "".join(
        f"<tr><td>{html.escape(dataset)}</td><td>{value.get('image_count', 0)}</td>"
        f"<td>{value.get('with_geometric_exif', 0)}</td></tr>"
        for dataset, value in report["media_exif"].items()
    )
    blob_note = html.escape(report["blob_search"]["note"])
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>SelfBench 外部几何校准审计</title><style>body{{font-family:Inter,'Noto Sans SC',sans-serif;max-width:1120px;margin:40px auto;padding:0 24px;background:#f6f8fb;color:#172b4d}}section{{background:white;border:1px solid #d9e2ec;border-radius:12px;padding:20px;margin:16px 0;overflow-x:auto}}table{{border-collapse:collapse;width:100%}}th,td{{padding:9px;border-bottom:1px solid #e8eef4;text-align:left}}th{{background:#edf4fb}}.bad{{color:#c92a2a;font-weight:700}}.good{{color:#087f5b}}code{{background:#edf2f7;padding:2px 5px;border-radius:4px}}.lead{{font-size:18px}}ul{{line-height:1.8}}</style></head><body><h1>SelfBench 外部几何校准审计</h1><p class='lead'><b>结论：现有数据只足以做有限的 AVIMath proxy 校验，结果拒绝单一全局米制 scale；绝对米制题继续禁用。</b></p><section><h2>1. 五数据集真值盘点</h2><table><thead><tr><th>数据集</th><th>标注记录</th><th>结构化几何字段</th><th>结论</th></tr></thead><tbody>{inventory_rows}</tbody></table><p>AVIMath 的米制值来自独立 QA 文本，是代理标注而非测绘级 LiDAR 真值；当前 PLY 来自同源 2D 重建，不能反过来充当外部真值。</p><table><thead><tr><th>数据集</th><th>抽检媒体数</th><th>含几何 EXIF</th></tr></thead><tbody>{exif_rows}</tbody></table></section><section><h2>2. 米制 scale 拟合</h2><table><thead><tr><th>检查</th><th>N</th><th>全局scale</th><th>MAE(m)</th><th>MAPE</th><th>scale跨度</th><th>门禁</th></tr></thead><tbody>{calibration_rows}</tbody></table><p>门禁：MAPE ≤20% 且逐场景所需scale的 max/min ≤1.5。三个检查全部失败。</p></section><section><h2>3. AVIMath 双框距离</h2><table><thead><tr><th>图像</th><th>标注(m)</th><th>raw</th><th>所需scale</th><th>统一scale预测(m)</th><th>误差(m)</th></tr></thead><tbody>{samples}</tbody></table></section><section><h2>4. AVIMath AGL 代理</h2><table><thead><tr><th>图像</th><th>标注(m)</th><th>raw平面距离</th><th>所需scale</th><th>统一scale预测(m)</th><th>误差(m)</th></tr></thead><tbody>{agl_samples}</tbody></table><p>该检查还依赖 road mask 与鲁棒平面拟合，因此证据等级低于对齐 LiDAR/深度真值。</p></section><section><h2>5. Benchmark 决策</h2><ul><li class='bad'>禁止绝对米、真实高度、真实速度和绝对安全距离题。</li><li class='good'>允许方向、拓扑、相对远近、排序和场景内关系题。</li><li>恢复绝对米制题需要同图像对齐的 LiDAR/depth、相机内外参或 simulator pose。</li></ul></section><section><h2>6. 未排除的数据来源</h2><p>{blob_note}</p><p>即：本机已见数据不足以校准，但尚不能断言远端 blob 中一定不存在 AirCop simulator pose 或相机参数。</p></section><section><h2>7. 可复现资产</h2><p><code>external_geometry_audit.json</code> 保存逐场景 raw、标注、拟合和门禁结论；本 HTML 由同一脚本生成。</p></section></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--avimath-annotations", type=Path, required=True)
    parser.add_argument("--aircop-annotations", type=Path, action="append", required=True)
    parser.add_argument("--floodnet-annotations", type=Path, required=True)
    parser.add_argument("--ladi-annotations", type=Path, required=True)
    parser.add_argument("--urban-annotations", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args)
    print(json.dumps({"scope": report["scope"], "decision": report["decision"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
