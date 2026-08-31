#!/usr/bin/env python3
"""Copy this file and replace the task handlers with real model calls."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable


def annotate_scene(request: dict[str, Any]) -> dict[str, Any]:
    """Run detector/segmenter/VLM and return visual metadata."""
    raise NotImplementedError("connect the visual model in annotate_scene()")


def reconstruct_scene(request: dict[str, Any]) -> dict[str, Any]:
    """Run MapAnything and return map references, cameras, and repeat metrics."""
    raise NotImplementedError("connect MapAnything in reconstruct_scene()")


def fuse_cross_modal(request: dict[str, Any]) -> dict[str, Any]:
    """Lift masks, associate instances, back-project, and return the scene graph."""
    raise NotImplementedError("connect cross-modal fusion in fuse_cross_modal()")


def summarize_scene(request: dict[str, Any]) -> dict[str, Any]:
    """Generate grounded language metadata from the verified scene graph."""
    raise NotImplementedError("connect an LLM/VLM in summarize_scene()")


def rewrite_qa(request: dict[str, Any]) -> dict[str, Any]:
    """Optionally rewrite question wording without changing semantics/options."""
    raise NotImplementedError("connect an LLM in rewrite_qa()")


def answer_check(request: dict[str, Any]) -> dict[str, Any]:
    """Independently predict answer letters for automatic consistency checks."""
    raise NotImplementedError("connect an LLM in answer_check()")


HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "annotate_scene": annotate_scene,
    "reconstruct_scene": reconstruct_scene,
    "fuse_cross_modal": fuse_cross_modal,
    "summarize_scene": summarize_scene,
    "rewrite_qa": rewrite_qa,
    "answer_check": answer_check,
}


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(HANDLERS), required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    response = HANDLERS[args.task](request)
    if not isinstance(response, dict):
        raise TypeError(f"{args.task} must return a JSON object")
    write_json_atomic(args.output, response)


if __name__ == "__main__":
    main()
