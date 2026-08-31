"""Configuration loading with strict, dependency-free defaults."""

from __future__ import annotations

import copy
import json
import string
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "version": 1,
    "seed": 20260830,
    "providers": {
        "visual": {"backend": "demo"},
        "reconstruction": {"backend": "demo"},
        "fusion": {"backend": "demo"},
        "llm": {"backend": "demo"},
    },
    "inputs": {
        "single_image_min_support_views": 1,
        "multi_image_min_support_views": 2,
        "video_min_support_views": 1,
        "video_frame_count": 8,
        "video_timeout_seconds": 900,
    },
    "thresholds": {
        "min_support_views": 2,
        "min_projection_precision": 0.80,
        "min_mask_coverage": 0.50,
        "max_repeat_center_drift": 0.03,
        "min_extent_ratio": 0.80,
        "max_extent_ratio": 1.25,
        "sample_sizes": [16000, 32000, 64000],
    },
    "qa": {
        "rewrite_with_llm": False,
        "llm_answer_check": False,
        "max_per_type_per_scene": 0,
        "language": "en",
    },
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return copy.deepcopy(DEFAULT_CONFIG)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Config root must be a JSON object")
    config = _merge(DEFAULT_CONFIG, value)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Reject invalid provider and gate settings before any scene starts."""

    if int(config.get("version", 0)) != 1:
        raise ValueError("Only config version 1 is supported")
    providers = config.get("providers")
    if not isinstance(providers, dict):
        raise ValueError("providers must be a JSON object")
    for name in DEFAULT_CONFIG["providers"]:
        provider = providers.get(name)
        if not isinstance(provider, dict):
            raise ValueError(f"providers.{name} must be a JSON object")
        backend = provider.get("backend", "demo")
        if backend not in {"demo", "command", "http"}:
            raise ValueError(f"providers.{name}.backend must be demo, command, or http")
        if backend == "command":
            command = provider.get("command")
            if not isinstance(command, (str, list)) or not command:
                raise ValueError(f"providers.{name}.command must be a non-empty string/list")
            parts = [command] if isinstance(command, str) else command
            fields: set[str] = set()
            for part in parts:
                for _, field, _, _ in string.Formatter().parse(str(part)):
                    if field:
                        fields.add(field)
            unknown = fields - {"task", "request", "output"}
            if unknown:
                raise ValueError(
                    f"providers.{name}.command has unknown placeholders: {sorted(unknown)}"
                )
            missing = {"request", "output"} - fields
            if missing:
                raise ValueError(
                    f"providers.{name}.command missing placeholders: {sorted(missing)}"
                )
            timeout = provider.get("timeout_seconds", 7200)
            if isinstance(timeout, bool) or int(timeout) <= 0:
                raise ValueError(f"providers.{name}.timeout_seconds must be positive")
            if not isinstance(provider.get("env", {}), dict):
                raise ValueError(f"providers.{name}.env must be a JSON object")
        if backend == "http":
            url = str(provider.get("url", ""))
            if not url.startswith(("http://", "https://")):
                raise ValueError(f"providers.{name}.url must be an HTTP(S) URL")
            timeout = provider.get("timeout_seconds", 7200)
            if isinstance(timeout, bool) or int(timeout) <= 0:
                raise ValueError(f"providers.{name}.timeout_seconds must be positive")
            if not isinstance(provider.get("headers", {}), dict):
                raise ValueError(f"providers.{name}.headers must be a JSON object")

    inputs = config.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("inputs must be a JSON object")
    for key in (
        "single_image_min_support_views",
        "multi_image_min_support_views",
        "video_min_support_views",
        "video_frame_count",
        "video_timeout_seconds",
    ):
        value = inputs.get(key)
        if isinstance(value, bool) or int(value) < 1:
            raise ValueError(f"inputs.{key} must be a positive integer")
    if int(inputs["video_frame_count"]) < int(inputs["video_min_support_views"]):
        raise ValueError(
            "inputs.video_frame_count must cover inputs.video_min_support_views"
        )

    thresholds = config.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("thresholds must be a JSON object")
    unit_interval = (
        "min_projection_precision",
        "min_mask_coverage",
        "max_repeat_center_drift",
        "min_extent_ratio",
        "max_extent_ratio",
    )
    for key in unit_interval:
        value = float(thresholds[key])
        if not 0.0 <= value <= 1.25:
            raise ValueError(f"thresholds.{key} is outside the supported range")
    if int(thresholds["min_support_views"]) < 1:
        raise ValueError("thresholds.min_support_views must be at least 1")
    samples = thresholds.get("sample_sizes")
    if not isinstance(samples, list) or not samples or any(int(value) <= 0 for value in samples):
        raise ValueError("thresholds.sample_sizes must contain positive integers")
    if float(thresholds["min_extent_ratio"]) > float(thresholds["max_extent_ratio"]):
        raise ValueError("minimum extent ratio cannot exceed maximum extent ratio")

    qa = config.get("qa")
    if not isinstance(qa, dict):
        raise ValueError("qa must be a JSON object")
    for key in ("rewrite_with_llm", "llm_answer_check"):
        if not isinstance(qa.get(key), bool):
            raise ValueError(f"qa.{key} must be true or false")
    maximum = qa.get("max_per_type_per_scene")
    if isinstance(maximum, bool) or int(maximum) < 0:
        raise ValueError("qa.max_per_type_per_scene must be zero or positive")
    if str(qa.get("language", "")).strip().lower() != "en":
        raise ValueError("qa.language must be en; SelfBench annotations are English-only")
