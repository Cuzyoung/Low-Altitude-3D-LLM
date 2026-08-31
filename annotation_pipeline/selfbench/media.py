"""Dependency-free, deterministic video probing and frame extraction."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from selfbench.io import write_json


class MediaError(RuntimeError):
    pass


def _executable(name: str) -> str:
    value = shutil.which(name)
    if value is None:
        raise MediaError(f"required executable not found: {name}")
    return value


def _ratio(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    numerator, separator, denominator = value.partition("/")
    if not separator:
        return float(value)
    return float(numerator) / max(float(denominator), 1e-12)


def probe_video(path: Path, timeout_seconds: int = 120) -> dict[str, Any]:
    command = [
        _executable("ffprobe"),
        "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=nb_read_frames,nb_frames,avg_frame_rate,duration,width,height",
        "-of", "json",
        str(path),
    ]
    completed = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=timeout_seconds
    )
    if completed.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {completed.stderr.strip()}")
    payload = json.loads(completed.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise MediaError(f"no video stream found: {path}")
    stream = streams[0]
    frame_count = 0
    for key in ("nb_read_frames", "nb_frames"):
        value = stream.get(key)
        if value not in (None, "N/A"):
            frame_count = int(value)
            if frame_count > 0:
                break
    if frame_count <= 0:
        frame_count = round(
            float(stream.get("duration") or 0.0) * _ratio(stream.get("avg_frame_rate"))
        )
    if frame_count <= 0:
        raise MediaError(f"could not determine frame count: {path}")
    return {
        "frame_count": frame_count,
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": _ratio(stream.get("avg_frame_rate")),
        "duration_seconds": float(stream.get("duration") or 0.0),
    }


def uniform_frame_indices(total_frames: int, requested_frames: int) -> list[int]:
    if total_frames < 1 or requested_frames < 1:
        raise ValueError("frame counts must be positive")
    count = min(total_frames, requested_frames)
    if count == 1:
        return [total_frames // 2]
    return [round(index * (total_frames - 1) / (count - 1)) for index in range(count)]


def extract_video_frames(
    video: Path,
    output_dir: Path,
    requested_indices: tuple[int, ...],
    default_frame_count: int,
    timeout_seconds: int,
) -> tuple[list[str], dict[str, Any]]:
    if not video.is_file():
        raise FileNotFoundError(video)
    probe = probe_video(video, min(timeout_seconds, 120))
    total = int(probe["frame_count"])
    indices = sorted(requested_indices) if requested_indices else uniform_frame_indices(
        total, default_frame_count
    )
    invalid = [value for value in indices if value >= total]
    if invalid:
        raise MediaError(
            f"requested frame indices exceed video length {total}: {invalid[:5]}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("frame-*.jpg"):
        stale.unlink()
    selector = "+".join(f"eq(n\\,{value})" for value in indices)
    temporary_pattern = output_dir / "frame-selected-%06d.jpg"
    command = [
        _executable("ffmpeg"),
        "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(video),
        "-vf", f"select={selector}",
        "-vsync", "0",
        "-q:v", "2",
        str(temporary_pattern),
    ]
    completed = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=timeout_seconds
    )
    if completed.returncode != 0:
        raise MediaError(f"ffmpeg failed for {video}: {completed.stderr.strip()}")
    temporary_frames = sorted(output_dir.glob("frame-selected-*.jpg"))
    if len(temporary_frames) != len(indices):
        raise MediaError(
            f"expected {len(indices)} extracted frames, found {len(temporary_frames)}"
        )
    frames = []
    records = []
    for frame, source_index in zip(temporary_frames, indices):
        destination = output_dir / f"frame-{source_index:08d}.jpg"
        frame.replace(destination)
        frames.append(str(destination.resolve()))
        records.append({"source_frame_index": source_index, "image": str(destination.resolve())})
    manifest = {
        "source_video": str(video.resolve()),
        "probe": probe,
        "sampling": "explicit" if requested_indices else "uniform",
        "frames": records,
    }
    write_json(output_dir / "frames.json", manifest)
    return frames, manifest
