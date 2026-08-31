"""Provider boundary for visual, reconstruction, fusion, and LLM models."""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from selfbench.io import stable_hash, write_json
from selfbench.query_contract import write_index_npz


class ProviderError(RuntimeError):
    pass


class Provider:
    def invoke(self, task: str, payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
        raise NotImplementedError


class CommandProvider(Provider):
    """Run a configured model adapter without invoking a shell."""

    def __init__(self, config: dict[str, Any]) -> None:
        command = config.get("command")
        if isinstance(command, str):
            command = shlex.split(command)
        if not isinstance(command, list) or not command:
            raise ValueError("command backend requires a non-empty command string/list")
        self.command = [str(item) for item in command]
        self.timeout = int(config.get("timeout_seconds", 7200))
        self.env = {str(k): str(v) for k, v in dict(config.get("env") or {}).items()}

    def invoke(self, task: str, payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        request = output_dir / f"{task}.request.json"
        response = output_dir / f"{task}.response.json"
        if response.exists():
            response.unlink()
        write_json(request, payload)
        values = {"task": task, "request": str(request), "output": str(response)}
        command = [part.format(**values) for part in self.command]
        import os
        env = os.environ.copy()
        env.update(self.env)
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            (output_dir / f"{task}.stdout.log").write_text(stdout, encoding="utf-8")
            (output_dir / f"{task}.stderr.log").write_text(stderr, encoding="utf-8")
            raise ProviderError(f"{task} provider timed out after {self.timeout}s") from exc
        except OSError as exc:
            (output_dir / f"{task}.stdout.log").write_text("", encoding="utf-8")
            (output_dir / f"{task}.stderr.log").write_text(str(exc), encoding="utf-8")
            raise ProviderError(f"{task} provider could not start: {exc}") from exc
        (output_dir / f"{task}.stdout.log").write_text(completed.stdout, encoding="utf-8")
        (output_dir / f"{task}.stderr.log").write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0:
            raise ProviderError(f"{task} provider exited with {completed.returncode}")
        if not response.exists():
            raise ProviderError(f"{task} provider did not create {response}")
        value = json.loads(response.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ProviderError(f"{task} response must be a JSON object")
        return value


class HttpProvider(Provider):
    """Invoke a persistent model service without reloading weights per scene."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.url = str(config.get("url", "")).rstrip("/")
        if not self.url:
            raise ValueError("http backend requires url")
        self.timeout = int(config.get("timeout_seconds", 7200))
        self.headers = {str(k): str(v) for k, v in dict(config.get("headers") or {}).items()}

    def invoke(self, task: str, payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        request_path = output_dir / f"{task}.request.json"
        response_path = output_dir / f"{task}.response.json"
        write_json(request_path, payload)
        body = json.dumps(
            {"task": task, "payload": payload, "output_dir": str(output_dir.resolve())},
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", **self.headers}
        request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(f"{task} service HTTP {exc.code}: {detail[:1000]}") from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"{task} service unavailable at {self.url}: {exc}") from exc
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"{task} service returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise ProviderError(f"{task} service response must be a JSON object")
        write_json(response_path, value)
        return value


class DemoProvider(Provider):
    """Deterministic fixture provider used by tests and CLI smoke runs."""

    LABELS = ("car", "pedestrian", "bicycle", "truck")
    REGIONS = ("road", "crosswalk", "parking", "sidewalk")

    def __init__(self, name: str) -> None:
        self.name = name

    def invoke(self, task: str, payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
        if self.name == "visual":
            return self._visual(payload)
        if self.name == "reconstruction":
            return self._reconstruct(payload, output_dir)
        if self.name == "fusion":
            return self._fusion(payload, output_dir)
        if self.name == "llm":
            return self._llm(task, payload)
        raise ProviderError(f"Unknown demo provider: {self.name}")

    def _visual(self, payload: dict[str, Any]) -> dict[str, Any]:
        scene = payload["scene"]
        views = [
            {"view_id": f"view-{index:03d}", "image": image}
            for index, image in enumerate(scene["images"])
        ]
        if len(views) < 2:
            views = views * 2
        entities = []
        for index, label in enumerate(self.LABELS):
            evidence = []
            for view in views[:2]:
                offset = 20 + index * 12
                evidence.append({
                    "view_id": view["view_id"],
                    "image": view["image"],
                    "bbox": [offset, offset, offset + 40, offset + 30],
                    "mask": None,
                    "confidence": 0.99,
                })
            entities.append({
                "entity_id": f"entity-{index + 1:03d}",
                "label": label,
                "attributes": {"color": ("red", "blue", "green", "white")[index]},
                "image_evidence": evidence,
            })
        regions = []
        memberships = (
            ["entity-001", "entity-002", "entity-003"],
            ["entity-004"],
            ["entity-001", "entity-004"],
            ["entity-002", "entity-003"],
        )
        for index, (label, members) in enumerate(zip(self.REGIONS, memberships)):
            regions.append({
                "region_id": f"region-{index + 1:03d}",
                "label": label,
                "entity_ids": members,
                "image_evidence": [
                    {"view_id": view["view_id"], "image": view["image"], "mask": None}
                    for view in views[:2]
                ],
            })
        return {
            "scene_id": scene["scene_id"],
            "views": views,
            "caption": "An automatically described outdoor scene with roads, people, and vehicles.",
            "entities": entities,
            "regions": regions,
            "event_candidates": [{
                "event_id": "event-001",
                "type": "crosswalk_obstruction",
                "participants": ["entity-004"],
                "region_id": "region-002",
                "evidence": ["entity-004 overlaps region-002"],
                "severity": "high",
                "status": "model_proposed",
            }],
            "provider": "demo",
        }

    def _reconstruct(self, payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
        scene = payload["scene"]
        output_dir.mkdir(parents=True, exist_ok=True)
        map_path = output_dir / "scene-map.demo.json"
        write_json(map_path, {
            "scene_id": scene["scene_id"],
            "format": "demo-point-cloud",
            "points": [[float(i), float(i % 3), float(i % 2)] for i in range(64)],
        })
        views = []
        for index, image in enumerate(scene["images"]):
            angle = index * (2.0 * math.pi / max(1, len(scene["images"])))
            views.append({
                "view_id": f"view-{index:03d}",
                "image": image,
                "position": [8.0 * math.cos(angle), 8.0 * math.sin(angle), 8.0],
                "forward": [-math.cos(angle), -math.sin(angle), -0.25],
                "up": [0.0, 0.0, 1.0],
            })
        return {
            "scene_id": scene["scene_id"],
            "map_path": str(map_path),
            "point_count": 64,
            "point_order_id": "demo-point-order-v1",
            "coordinate_frame": "selfbench-world-v1",
            "views": views,
            "primary_repeat": {"stable": True, "center_drift": 0.01, "extent_ratio": 1.0},
            "provider": "demo",
        }

    def _fusion(self, payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
        visual = payload["visual"]
        reconstruction = payload["reconstruction"]
        centroids = ([2.0, 1.0, 0.8], [5.0, -2.0, 0.9], [8.0, 3.0, 1.1], [3.0, 4.0, 1.5])
        extents = ([4.2, 1.8, 1.5], [0.6, 0.6, 1.7], [1.8, 0.6, 1.2], [6.0, 2.4, 2.8])
        entities = []
        for index, item in enumerate(visual["entities"]):
            value = dict(item)
            value.update({
                "query_label": "ABCD"[index],
                "centroid": list(centroids[index]),
                "extent": list(extents[index]),
                "point_query": str(output_dir / "queries" / f"{item['entity_id']}.npz"),
                "support_views": [e["view_id"] for e in item["image_evidence"]],
                "cross_modal": {
                    "projection_precision": 0.95,
                    "mask_coverage": 0.90,
                    "repeat_center_drift": 0.01,
                    "extent_ratio": 1.0,
                    "sampling_stable": True,
                    "passed": True,
                },
            })
            write_index_npz(Path(value["point_query"]), range(index * 8, index * 8 + 8))
            entities.append(value)
        regions = []
        region_centers = ([4.0, 1.0, 0.0], [3.0, 4.0, 0.0], [1.0, -3.0, 0.0], [6.0, -2.0, 0.0])
        for index, item in enumerate(visual["regions"]):
            value = dict(item)
            value.update({
                "query_label": "WXYZ"[index],
                "centroid": list(region_centers[index]),
                "point_query": str(output_dir / "queries" / f"{item['region_id']}.npz"),
                "cross_modal": {"passed": True},
            })
            write_index_npz(Path(value["point_query"]), range(32 + index * 8, 40 + index * 8))
            regions.append(value)
        observers = []
        for view in reconstruction["views"]:
            observers.append({
                "observer_id": f"observer-{view['view_id']}",
                "source_view": view["view_id"],
                "position": view["position"],
                "forward": view["forward"],
                "up": view["up"],
            })
        return {
            "scene_id": visual["scene_id"],
            "map_path": reconstruction["map_path"],
            "point_count": reconstruction["point_count"],
            "point_order_id": reconstruction["point_order_id"],
            "coordinate_frame": reconstruction["coordinate_frame"],
            "observers": observers,
            "entities": entities,
            "regions": regions,
            "events": visual["event_candidates"],
            "cross_modal": {
                "passed": True,
                "support_views": 2,
                "primary_repeat": reconstruction["primary_repeat"],
            },
            "provider": "demo",
        }

    def _llm(self, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        if task == "summarize_scene":
            graph = payload["scene_graph"]
            labels = sorted({item["label"] for item in graph["entities"]})
            return {
                "summary": "The scene contains " + ", ".join(labels) + " across road-related semantic regions.",
                "scene_type": "urban-road",
                "keywords": labels,
                "event_summaries": [
                    {"event_id": item["event_id"], "summary": item["type"]}
                    for item in graph.get("events", [])
                ],
                "provider": "demo",
            }
        if task == "rewrite_qa":
            return {"questions": {row["qa_id"]: row["question"] for row in payload["questions"]}}
        if task == "answer_check":
            return {"answers": {row["qa_id"]: row["answer"] for row in payload["questions"]}}
        raise ProviderError(f"Unsupported demo LLM task: {task}")


def make_provider(config: dict[str, Any], name: str) -> Provider:
    provider_config = dict(config["providers"].get(name) or {})
    backend = provider_config.get("backend", "demo")
    if backend == "demo":
        return DemoProvider(name)
    if backend == "command":
        return CommandProvider(provider_config)
    if backend == "http":
        return HttpProvider(provider_config)
    raise ValueError(f"Unsupported {name} provider backend: {backend}")
