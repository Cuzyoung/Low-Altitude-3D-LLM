#!/usr/bin/env python3
"""Persistent VLM + Grounding DINO + SAM2 + OneFormer visual service.

Grounding DINO phrases are proposal-only.  The formal category saved in metadata is
always the OneFormer majority label inside the SAM2 mask.  DINOv2 is used only to
gate cross-view identity association.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    AutoTokenizer,
    OneFormerForUniversalSegmentation,
    OneFormerImageProcessor,
    OneFormerProcessor,
)


ONTOLOGY = (
    "person", "car", "truck", "bus", "bicycle", "motorcycle", "boat",
    "airplane", "traffic light", "traffic sign", "road", "sidewalk",
    "building", "house", "bridge", "water", "river", "field", "grass",
    "tree", "vegetation", "fence", "pole", "debris", "smoke", "fire",
)
VEHICLE_LABELS = {"car", "truck", "bus", "van", "vehicle", "motorcycle", "bicycle"}
REGION_LABEL_HINTS = (
    "road", "sidewalk", "building", "house", "grass", "field", "earth",
    "water", "river", "sea", "bridge", "runway", "path", "vegetation",
)
THING_LABEL_HINTS = (
    "person", "car", "van", "bus", "truck", "bicycle", "minibike",
    "motorbike", "boat", "ship", "plane", "airplane", "traffic light",
    "sign", "pole", "animal", "bench", "box", "tent", "barrel", "bag",
    "bottle", "trash can", "tank", "sculpture", "building", "house",
    "skyscraper", "tower", "bridge", "tree",
)
MODEL_REVISIONS = {
    "oneformer": "shi-labs/oneformer_ade20k_swin_large@4a5bac8e64f82681a12db2e151a4c2f4ce6092b2",
    "grounding_dino": "IDEA-Research/grounding-dino-base@12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "sam2": "facebook/sam2.1-hiera-base-plus@b7320756a13354e7530a63935656d35b2f91a290",
    "dinov2": "facebook/dinov2-base@f9e44c814b77203eaa57a6bdbbd535f21ede1415",
}


def _to_device(value: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: item.to(device) if hasattr(item, "to") else item for key, item in value.items()}


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.dot(first, second) / denominator) if denominator > 0 else -1.0


def _write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)


def _thing_is_eligible(label: str, area_ratio: float) -> bool:
    if not any(hint in label for hint in THING_LABEL_HINTS):
        return False
    maximum = 0.15 if "tree" in label else 0.65
    return 0.00001 <= area_ratio <= maximum


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    union = int(np.logical_or(first, second).sum())
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def _flood_contact_metrics(
    entity_mask_path: str,
    water_mask_path: str,
    *,
    maximum_side: int = 512,
    dilation_ratio: float = 0.01,
) -> dict[str, float | int]:
    """Measure auditable 2D adjacency without claiming water depth or damage."""
    entity_image = Image.open(entity_mask_path).convert("L")
    water_image = Image.open(water_mask_path).convert("L")
    if entity_image.size != water_image.size:
        raise ValueError("entity and water masks must share the same source image size")
    scale = min(1.0, maximum_side / float(max(entity_image.size)))
    size = tuple(max(1, int(round(value * scale))) for value in entity_image.size)
    entity = np.asarray(entity_image.resize(size, Image.Resampling.NEAREST)) > 0
    water = np.asarray(water_image.resize(size, Image.Resampling.NEAREST)) > 0
    iterations = max(1, int(round(min(entity.shape) * dilation_ratio)))
    neighborhood = np.logical_and(binary_dilation(entity, iterations=iterations), ~entity)
    neighborhood_pixels = int(neighborhood.sum())
    contact_pixels = int(np.logical_and(neighborhood, water).sum())
    return {
        "water_area_ratio": float(water.mean()),
        "contact_ratio": float(contact_pixels / neighborhood_pixels) if neighborhood_pixels else 0.0,
        "contact_pixels": contact_pixels,
        "neighborhood_pixels": neighborhood_pixels,
        "analysis_width": int(entity.shape[1]),
        "analysis_height": int(entity.shape[0]),
        "dilation_iterations": iterations,
    }


def _json_content(value: str) -> dict[str, Any]:
    text = value.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("VLM response must be one JSON object")
    return parsed


class VisualRuntime:
    def __init__(
        self,
        oneformer_path: Path,
        grounding_path: Path,
        sam_checkpoint: Path,
        dinov2_path: Path,
        device: str,
        vlm_url: str,
        vlm_model: str,
        sam_video_max_objects: int,
        sam_video_min_similarity: float,
        video_tracking_mode: str,
    ) -> None:
        self.device = torch.device(device)
        self.vlm_url = vlm_url.rstrip("/")
        self.vlm_model = vlm_model
        self.sam_video_max_objects = sam_video_max_objects
        self.sam_video_min_similarity = sam_video_min_similarity
        self.video_tracking_mode = video_tracking_mode
        oneformer_path = oneformer_path.resolve()
        image_processor_config = json.loads(
            (oneformer_path / "preprocessor_config.json").read_text(encoding="utf-8")
        )
        image_processor_config["repo_path"] = str(oneformer_path)
        image_processor_config.pop("_max_size", None)
        image_processor_config.pop("reduce_labels", None)
        self.oneformer_processor = OneFormerProcessor(
            image_processor=OneFormerImageProcessor(**image_processor_config),
            tokenizer=AutoTokenizer.from_pretrained(
                str(oneformer_path), local_files_only=True
            ),
        )
        self.oneformer = OneFormerForUniversalSegmentation.from_pretrained(
            str(oneformer_path), local_files_only=True
        ).to(self.device).eval()
        self.grounding_processor = AutoProcessor.from_pretrained(
            str(grounding_path.resolve()), local_files_only=True
        )
        self.grounding = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(grounding_path.resolve()), local_files_only=True
        ).to(self.device).eval()
        self.dinov2_processor = AutoImageProcessor.from_pretrained(
            str(dinov2_path.resolve()), local_files_only=True
        )
        self.dinov2 = AutoModel.from_pretrained(
            str(dinov2_path.resolve()), local_files_only=True
        ).to(self.device).eval()
        sam = build_sam2(
            "configs/sam2.1/sam2.1_hiera_b+.yaml",
            str(sam_checkpoint.resolve()),
            device=str(self.device),
        )
        self.sam = SAM2ImagePredictor(sam)
        self.sam_video = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_b+.yaml",
            str(sam_checkpoint.resolve()),
            device=str(self.device),
        )
        self.lock = threading.Lock()

    @staticmethod
    def _vlm_image(image: Image.Image) -> str:
        value = image.copy()
        value.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        value.convert("RGB").save(buffer, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    def _vlm_scene(self, images: list[Image.Image]) -> dict[str, Any]:
        prompt = (
            "Describe this low-altitude scene using only visible evidence. Select at most "
            "12 object classes from the supplied ontology. Do not infer motion from static "
            "frames. Write the caption and all labels in English. Return strict JSON with "
            "keys caption and candidate_classes. ONTOLOGY="
            + json.dumps(ONTOLOGY)
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image in images[:4]:
            content.append({"type": "image_url", "image_url": {"url": self._vlm_image(image)}})
        body = {
            "model": self.vlm_model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            self.vlm_url + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            raise RuntimeError(f"required VLM service is unavailable: {exc}") from exc
        parsed = _json_content(str(result["choices"][0]["message"]["content"]))
        proposed = [str(item).lower().strip() for item in parsed.get("candidate_classes") or []]
        candidates = [item for item in ONTOLOGY if item in proposed]
        if not candidates:
            candidates = list(ONTOLOGY[:12])
        return {"caption": str(parsed.get("caption", "")).strip(), "candidate_classes": candidates[:12]}

    def _semantic_map(self, image: Image.Image) -> np.ndarray:
        inputs = self.oneformer_processor(
            images=image, task_inputs=["semantic"], return_tensors="pt"
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.oneformer(**_to_device(inputs, self.device))
        result = self.oneformer_processor.post_process_semantic_segmentation(
            outputs, target_sizes=[(image.height, image.width)]
        )[0]
        return result.detach().cpu().numpy().astype(np.int32)

    def _boxes(self, image: Image.Image, candidates: list[str]) -> list[dict[str, Any]]:
        text = ". ".join(candidates) + "."
        inputs = self.grounding_processor(images=image, text=text, return_tensors="pt")
        device_inputs = _to_device(inputs, self.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.grounding(**device_inputs)
        result = self.grounding_processor.post_process_grounded_object_detection(
            outputs,
            input_ids=device_inputs["input_ids"],
            threshold=0.30,
            text_threshold=0.25,
            target_sizes=[(image.height, image.width)],
        )[0]
        labels = result.get("text_labels", result.get("labels", []))
        rows = []
        for box, score, label in zip(result["boxes"], result["scores"], labels):
            values = box.detach().cpu().float().tolist()
            if values[2] - values[0] < 4 or values[3] - values[1] < 4:
                continue
            rows.append({
                "bbox": values,
                "proposal_phrase": str(label),
                "proposal_score": float(score.detach().cpu()),
            })
        return sorted(rows, key=lambda row: row["proposal_score"], reverse=True)[:24]

    def _sam_masks(self, image: Image.Image, boxes: list[dict[str, Any]]) -> list[tuple[np.ndarray, float]]:
        if not boxes:
            return []
        self.sam.set_image(np.asarray(image.convert("RGB")))
        array = np.asarray([item["bbox"] for item in boxes], dtype=np.float32)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            masks, scores, _ = self.sam.predict(box=array, multimask_output=False)
        masks = np.asarray(masks)
        scores = np.asarray(scores)
        if masks.ndim == 4:
            masks = masks[:, 0]
        if scores.ndim == 2:
            scores = scores[:, 0]
        return [(mask.astype(bool), float(score)) for mask, score in zip(masks, scores)]

    def _embedding(self, image: Image.Image, bbox: list[float]) -> np.ndarray:
        left, top, right, bottom = bbox
        crop = image.crop((max(0, left), max(0, top), min(image.width, right), min(image.height, bottom)))
        inputs = self.dinov2_processor(images=crop, return_tensors="pt")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.dinov2(**_to_device(inputs, self.device))
        value = outputs.last_hidden_state[:, 0].detach().float().cpu().numpy()[0]
        return value / max(float(np.linalg.norm(value)), 1e-12)

    def _formal_label(self, semantic: np.ndarray, mask: np.ndarray) -> str:
        labels = semantic[mask]
        if len(labels) == 0:
            return "unknown"
        identifier = Counter(labels.astype(int).tolist()).most_common(1)[0][0]
        return str(self.oneformer.config.id2label.get(identifier, f"ade20k-{identifier}")).lower()

    def _surface_label(self, semantic: np.ndarray, bbox: list[float]) -> str:
        x = int(round((bbox[0] + bbox[2]) / 2))
        y = int(round(bbox[3] + max(2.0, (bbox[3] - bbox[1]) * 0.05)))
        x = min(max(x, 0), semantic.shape[1] - 1)
        y = min(max(y, 0), semantic.shape[0] - 1)
        identifier = int(semantic[y, x])
        return str(self.oneformer.config.id2label.get(identifier, f"ade20k-{identifier}")).lower()

    @staticmethod
    def _associate(detections: list[dict[str, Any]], threshold: float = 0.78) -> list[list[dict[str, Any]]]:
        tracks: list[list[dict[str, Any]]] = []
        for detection in sorted(detections, key=lambda item: (item["view_index"], -item["proposal_score"])):
            best_track = None
            best_score = threshold
            for track in tracks:
                if track[0]["formal_label"] != detection["formal_label"]:
                    continue
                if any(item["view_id"] == detection["view_id"] for item in track):
                    continue
                score = max(_cosine(item["embedding"], detection["embedding"]) for item in track)
                if score >= best_score:
                    best_score, best_track = score, track
            if best_track is None:
                tracks.append([detection])
            else:
                detection["association_similarity"] = best_score
                best_track.append(detection)
        return tracks

    @staticmethod
    def _bbox_from_mask(mask: np.ndarray) -> list[float]:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            raise ValueError("cannot compute a bbox from an empty mask")
        return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]

    @staticmethod
    def _tracks_overlap(
        first: list[dict[str, Any]], second: list[dict[str, Any]], threshold: float = 0.50
    ) -> bool:
        second_by_view = {item["view_id"]: item for item in second}
        return any(
            item["view_id"] in second_by_view
            and _mask_iou(item["mask_array"], second_by_view[item["view_id"]]["mask_array"])
            >= threshold
            for item in first
        )

    def _video_tracks(
        self,
        paths: list[Path],
        images: list[Image.Image],
        semantics: list[np.ndarray],
        detections: list[dict[str, Any]],
        output_dir: Path,
        scene: dict[str, Any],
    ) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
        """Propagate anchor masks and independently gate every propagated view."""

        counts = Counter(item["view_index"] for item in detections)
        if not counts:
            return [], {"enabled": True, "reason": "no anchor detections"}
        anchor_index = min(
            (index for index, count in counts.items() if count == max(counts.values())),
            default=0,
        )
        seeds = sorted(
            (item for item in detections if item["view_index"] == anchor_index),
            key=lambda item: item["proposal_score"],
            reverse=True,
        )[: self.sam_video_max_objects]
        if not seeds:
            return [], {"enabled": True, "reason": "no eligible anchor seeds"}

        selected_frames = list(
            (scene.get("video_frame_manifest") or {}).get("frames") or []
        )
        selected_indices = [int(item["source_frame_index"]) for item in selected_frames]
        source_video = Path(str(scene.get("video") or ""))
        use_dense_video = self.video_tracking_mode == "dense" and (
            source_video.is_file()
            and len(selected_indices) == len(paths)
            and len(set(selected_indices)) == len(paths)
        )
        if use_dense_video:
            frame_dir = output_dir / "sam2_video_dense_frames"
            frame_dir.mkdir(parents=True, exist_ok=True)
            if not any(frame_dir.glob("*.jpg")):
                subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                        "-i", str(source_video.resolve()), "-vsync", "0", "-q:v", "2",
                        "-start_number", "0", "-y", str(frame_dir / "%06d.jpg"),
                    ],
                    check=True,
                    timeout=900,
                )
            tracking_indices = selected_indices
            tracking_mode = "dense-original-video"
        else:
            frame_dir = output_dir / "sam2_video_sparse_frames"
            frame_dir.mkdir(parents=True, exist_ok=True)
            for index, source in enumerate(paths):
                destination = frame_dir / f"{index:06d}.jpg"
                if not destination.exists():
                    shutil.copy2(source, destination)
            tracking_indices = list(range(len(paths)))
            tracking_mode = "sparse-selected-frames"

        anchor_frame_index = tracking_indices[anchor_index]
        source_to_view = {
            source_index: view_index
            for view_index, source_index in enumerate(tracking_indices)
        }
        audit: dict[str, Any] = {
            "enabled": True,
            "method": "sam2-video+oneformer+dinov2-gated-v1",
            "tracking_mode": tracking_mode,
            "anchor_view_index": anchor_index,
            "anchor_source_frame_index": anchor_frame_index,
            "selected_source_frame_indices": tracking_indices,
            "seed_count": len(seeds),
            "min_dinov2_similarity": self.sam_video_min_similarity,
            "rejections": Counter(),
        }

        state = self.sam_video.init_state(
            video_path=str(frame_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
        )
        try:
            seed_by_id = {}
            for object_id, seed in enumerate(seeds, start=1):
                seed_by_id[object_id] = seed
                self.sam_video.add_new_mask(
                    inference_state=state,
                    frame_idx=anchor_frame_index,
                    obj_id=object_id,
                    mask=seed["mask_array"],
                )

            propagated: dict[tuple[int, int], np.ndarray] = {}
            total_frames = int(state["num_frames"])
            audit["tracking_frame_count"] = total_frames
            directions = [(False, total_frames - anchor_frame_index)]
            if anchor_frame_index > 0:
                directions.append((True, anchor_frame_index + 1))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for reverse, maximum in directions:
                    for frame_index, object_ids, mask_logits in self.sam_video.propagate_in_video(
                        state,
                        start_frame_idx=anchor_frame_index,
                        max_frame_num_to_track=maximum,
                        reverse=reverse,
                    ):
                        if int(frame_index) not in source_to_view:
                            continue
                        for row_index, object_id in enumerate(object_ids):
                            mask = mask_logits[row_index]
                            while mask.ndim > 2:
                                mask = mask[0]
                            view_index = source_to_view[int(frame_index)]
                            propagated[(int(object_id), view_index)] = (
                                mask > 0.0
                            ).detach().cpu().numpy().astype(bool)
            audit["propagated_selected_mask_count"] = len(propagated)

            tracks = []
            for object_id, seed in seed_by_id.items():
                track = []
                for view_index, (path, image, semantic) in enumerate(
                    zip(paths, images, semantics)
                ):
                    mask = propagated.get((object_id, view_index))
                    if mask is None:
                        audit["rejections"]["missing_mask"] += 1
                        continue
                    if int(mask.sum()) < 32:
                        audit["rejections"]["mask_too_small"] += 1
                        continue
                    formal_label = self._formal_label(semantic, mask)
                    area_ratio = float(mask.mean())
                    if formal_label != seed["formal_label"]:
                        audit["rejections"]["oneformer_label_changed"] += 1
                        continue
                    if not _thing_is_eligible(formal_label, area_ratio):
                        audit["rejections"]["ineligible_area_or_thing"] += 1
                        continue
                    bbox = self._bbox_from_mask(mask)
                    embedding = self._embedding(image, bbox)
                    similarity = _cosine(seed["embedding"], embedding)
                    if similarity < self.sam_video_min_similarity:
                        audit["rejections"]["dinov2_similarity"] += 1
                        continue
                    view_id = f"view-{view_index:03d}"
                    mask_path = (
                        output_dir / "masks" /
                        f"{view_id}-video-track-{object_id:03d}.png"
                    )
                    _write_mask(mask_path, mask)
                    track.append({
                        "view_index": view_index,
                        "view_id": view_id,
                        "image": str(path),
                        "bbox": bbox,
                        "mask_path": str(mask_path.resolve()),
                        "mask_score": similarity,
                        "confidence": min(float(seed["proposal_score"]), similarity),
                        "proposal_phrase": seed["proposal_phrase"],
                        "proposal_score": seed["proposal_score"],
                        "formal_label": formal_label,
                        "category_source": (
                            "sam2-video-propagation+oneformer-majority-vote"
                        ),
                        "surface_label": self._surface_label(semantic, bbox),
                        "embedding": embedding,
                        "mask_array": mask,
                        "association_similarity": similarity,
                        "association_method": (
                            "sam2-video+oneformer+dinov2-gated-v1"
                        ),
                        "anchor_view_id": f"view-{anchor_index:03d}",
                    })
                if len({item["view_id"] for item in track}) >= 2:
                    tracks.append(track)
                else:
                    audit["rejections"]["track_has_fewer_than_two_views"] += 1
            audit["accepted_track_count"] = len(tracks)
            audit["accepted_evidence_count"] = sum(len(track) for track in tracks)
            audit["rejections"] = dict(sorted(audit["rejections"].items()))
            return tracks, audit
        finally:
            self.sam_video.reset_state(state)

    def annotate(self, payload: dict[str, Any], output_dir: Path) -> dict[str, Any]:
        scene = payload["scene"]
        paths = [Path(item).resolve() for item in scene.get("images") or []]
        images = [Image.open(path).convert("RGB") for path in paths]
        with self.lock:
            vlm = self._vlm_scene(images)
            detections: list[dict[str, Any]] = []
            semantics: list[np.ndarray] = []
            region_evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for view_index, (path, image) in enumerate(zip(paths, images)):
                view_id = f"view-{view_index:03d}"
                semantic = self._semantic_map(image)
                semantics.append(semantic)
                for identifier in np.unique(semantic):
                    label = str(self.oneformer.config.id2label.get(int(identifier), "")).lower()
                    if not any(hint in label for hint in REGION_LABEL_HINTS):
                        continue
                    mask = semantic == int(identifier)
                    if int(mask.sum()) < max(64, int(mask.size * 0.002)):
                        continue
                    mask_path = output_dir / "masks" / f"{view_id}-region-{int(identifier):03d}.png"
                    _write_mask(mask_path, mask)
                    region_evidence[label].append({
                        "view_id": view_id,
                        "image": str(path),
                        "mask_path": str(mask_path.resolve()),
                        "mask_score": 1.0,
                        "confidence": 1.0,
                        "category_source": "oneformer-ade20k",
                    })
                boxes = self._boxes(image, vlm["candidate_classes"])
                masks = self._sam_masks(image, boxes)
                for local_index, (proposal, (mask, mask_score)) in enumerate(zip(boxes, masks)):
                    if int(mask.sum()) < 32:
                        continue
                    formal_label = self._formal_label(semantic, mask)
                    area_ratio = float(mask.mean())
                    if not _thing_is_eligible(formal_label, area_ratio):
                        continue
                    if any(
                        item["view_id"] == view_id
                        and item["formal_label"] == formal_label
                        and _mask_iou(item["mask_array"], mask) >= 0.70
                        for item in detections
                    ):
                        continue
                    mask_path = output_dir / "masks" / f"{view_id}-instance-{local_index:03d}.png"
                    _write_mask(mask_path, mask)
                    detections.append({
                        "view_index": view_index,
                        "view_id": view_id,
                        "image": str(path),
                        "bbox": proposal["bbox"],
                        "mask_path": str(mask_path.resolve()),
                        "mask_score": mask_score,
                        "confidence": min(mask_score, proposal["proposal_score"]),
                        "proposal_phrase": proposal["proposal_phrase"],
                        "proposal_score": proposal["proposal_score"],
                        "formal_label": formal_label,
                        "category_source": "oneformer-majority-vote-in-sam2-mask",
                        "surface_label": self._surface_label(semantic, proposal["bbox"]),
                        "embedding": self._embedding(image, proposal["bbox"]),
                        "mask_array": mask,
                    })

            tracks = self._associate(detections)
            video_tracking = {"enabled": False, "reason": "not a video input"}
            if scene.get("media_type") == "video":
                video_tracks, video_tracking = self._video_tracks(
                    paths, images, semantics, detections, output_dir, scene
                )
                tracks = video_tracks + [
                    track for track in tracks
                    if not any(self._tracks_overlap(track, video) for video in video_tracks)
                ]
        entities = []
        for index, track in enumerate(tracks):
            entity_id = f"entity-{index + 1:03d}"
            evidence = []
            for item in track:
                evidence.append({key: value for key, value in item.items() if key not in {
                    "embedding", "mask_array", "view_index", "formal_label",
                }})
            entities.append({
                "entity_id": entity_id,
                "label": track[0]["formal_label"],
                "attributes": {},
                "image_evidence": evidence,
                "association": {
                    "method": str(track[0].get(
                        "association_method", "dinov2-cosine-gated-v1"
                    )),
                    "min_similarity": min(
                        [float(item.get("association_similarity", 1.0)) for item in track]
                    ),
                    "support_views": sorted({item["view_id"] for item in track}),
                },
            })

        regions = []
        for index, (label, evidence) in enumerate(sorted(region_evidence.items())):
            region_id = f"region-{index + 1:03d}"
            member_ids = []
            region_views = {item["view_id"] for item in evidence}
            for entity in entities:
                if any(
                    item["view_id"] in region_views and label in str(item.get("surface_label", ""))
                    for item in entity["image_evidence"]
                ):
                    member_ids.append(entity["entity_id"])
            regions.append({
                "region_id": region_id,
                "label": label,
                "entity_ids": member_ids,
                "image_evidence": evidence,
            })
        region_by_label = {item["label"]: item for item in regions}

        events = []
        for entity in entities:
            for evidence in entity["image_evidence"]:
                surface = str(evidence.get("surface_label", ""))
                label = entity["label"]
                event_type = severity = rule_id = None
                if "person" in label and "road" in surface:
                    event_type, severity, rule_id = "pedestrian_unsafe_position", "high", "person-on-road-v1"
                elif "person" in label and "sidewalk" in surface:
                    event_type, severity, rule_id = "pedestrian_safe_position", "low", "person-on-sidewalk-v1"
                elif any(name in label for name in VEHICLE_LABELS) and "sidewalk" in surface:
                    event_type, severity, rule_id = "vehicle_rule_violation", "high", "vehicle-on-sidewalk-v1"
                elif any(name in label for name in VEHICLE_LABELS) and "road" in surface:
                    event_type, severity, rule_id = "normal_traffic", "low", "vehicle-on-road-v1"
                region = next((item for key, item in region_by_label.items() if key in surface), None)
                if event_type and region:
                    events.append({
                        "event_id": f"event-{len(events) + 1:03d}",
                        "type": event_type,
                        "participants": [entity["entity_id"]],
                        "region_id": region["region_id"],
                        "evidence": [f"{entity['entity_id']} support surface is {region['region_id']} ({surface})"],
                        "severity": severity,
                        "status": "programmatically_audited_static_state",
                        "gold_audit": {
                            "passed": True,
                            "rule_id": rule_id,
                            "inputs": [entity["entity_id"], region["region_id"], evidence["mask_path"]],
                            "meaning": "Recomputable from the frozen 2D mask, semantic region, and its 3D lift.",
                        },
                    })
                    break
        water_regions = [
            region for region in regions
            if any(name in region["label"] for name in ("water", "river", "sea"))
        ]
        flood_participant_hints = tuple(VEHICLE_LABELS | {"building", "house"})
        for entity in entities:
            if not any(hint in entity["label"] for hint in flood_participant_hints):
                continue
            accepted = False
            for evidence in entity["image_evidence"]:
                for region in water_regions:
                    water_evidence = next(
                        (
                            item for item in region["image_evidence"]
                            if item["view_id"] == evidence["view_id"]
                        ),
                        None,
                    )
                    if water_evidence is None:
                        continue
                    metrics = _flood_contact_metrics(
                        evidence["mask_path"], water_evidence["mask_path"]
                    )
                    thresholds = {"min_water_area_ratio": 0.03, "min_contact_ratio": 0.05}
                    if (
                        metrics["water_area_ratio"] < thresholds["min_water_area_ratio"]
                        or metrics["contact_ratio"] < thresholds["min_contact_ratio"]
                    ):
                        continue
                    severity = "high" if metrics["water_area_ratio"] >= 0.20 else "medium"
                    events.append({
                        "event_id": f"event-{len(events) + 1:03d}",
                        "type": "flood_affected_infrastructure",
                        "participants": [entity["entity_id"]],
                        "region_id": region["region_id"],
                        "evidence": [
                            f"{entity['entity_id']} mask is adjacent to lifted water region "
                            f"{region['region_id']} (contact_ratio={metrics['contact_ratio']:.4f})"
                        ],
                        "severity": severity,
                        "status": "programmatically_audited_static_state",
                        "gold_audit": {
                            "passed": True,
                            "rule_id": "flood-mask-adjacency-v1",
                            "inputs": [
                                entity["entity_id"], region["region_id"],
                                evidence["mask_path"], water_evidence["mask_path"],
                            ],
                            "facts": metrics,
                            "thresholds": thresholds,
                            "meaning": (
                                "Recomputable from the same-frame instance mask, water semantic "
                                "mask, and their 3D lifts; it does not estimate water depth or loss."
                            ),
                        },
                    })
                    accepted = True
                    break
                if accepted:
                    break
        return {
            "scene_id": scene["scene_id"],
            "views": [{"view_id": f"view-{i:03d}", "image": str(path)} for i, path in enumerate(paths)],
            "caption": vlm["caption"],
            "vlm_proposals": vlm["candidate_classes"],
            "entities": entities,
            "regions": regions,
            "event_candidates": events,
            "video_tracking": video_tracking,
            "model_provenance": MODEL_REVISIONS,
            "provider": "selfbench-visual-experts-v2",
        }


class Handler(BaseHTTPRequestHandler):
    runtime: VisualRuntime

    def _json(self, status: int, value: dict[str, Any]) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._json(200, {"ok": True, "models": MODEL_REVISIONS}) if self.path == "/health" else self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/invoke":
            self._json(404, {"error": "not found"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(size).decode("utf-8"))
            if request.get("task") != "annotate_scene":
                raise ValueError("visual service only supports annotate_scene")
            result = self.runtime.annotate(request["payload"], Path(request["output_dir"]))
        except Exception as exc:
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._json(200, result)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oneformer", type=Path, required=True)
    parser.add_argument("--grounding-dino", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--dinov2", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vlm-model", default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument("--sam-video-max-objects", type=int, default=12)
    parser.add_argument("--sam-video-min-similarity", type=float, default=0.70)
    parser.add_argument(
        "--video-tracking-mode",
        choices=("sparse", "dense"),
        default="sparse",
        help="Track only selected benchmark frames by default; dense mode is opt-in.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    Handler.runtime = VisualRuntime(
        args.oneformer, args.grounding_dino, args.sam_checkpoint,
        args.dinov2, args.device, args.vlm_url, args.vlm_model,
        args.sam_video_max_objects, args.sam_video_min_similarity,
        args.video_tracking_mode,
    )
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
