"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from selfbench.config import DEFAULT_CONFIG
from selfbench.doctor import inspect
from selfbench.indexer import build_manifest
from selfbench.models import STAGES
from selfbench.runner import aggregate_run, run_manifest, status


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="selfbench",
        description="Automated 2D/3D cross-modal QA construction pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index = subparsers.add_parser("index", help="Index unlabeled image folders")
    index.add_argument("--input-root", type=_path, required=True)
    index.add_argument("--output", type=_path, required=True)
    index.add_argument("--layout", choices=("subdirs", "flat"), default="subdirs")
    index.add_argument("--images-per-scene", type=int, default=2)
    index.add_argument("--source", default="unlabeled-images")

    run = subparsers.add_parser("run", help="Run all or a range of stages")
    run.add_argument("--manifest", type=_path, required=True)
    run.add_argument("--output", type=_path, required=True)
    run.add_argument("--config", type=_path)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--no-resume", action="store_true")
    run.add_argument("--scene-id", action="append")
    run.add_argument("--from-stage", choices=STAGES)
    run.add_argument("--to-stage", choices=STAGES)

    stage = subparsers.add_parser("stage", help="Run one stage for selected scenes")
    stage.add_argument("--manifest", type=_path, required=True)
    stage.add_argument("--output", type=_path, required=True)
    stage.add_argument("--config", type=_path)
    stage.add_argument("--workers", type=int, default=1)
    stage.add_argument("--scene-id", action="append", required=True)
    stage.add_argument("--name", choices=STAGES, required=True)

    status_parser = subparsers.add_parser("status", help="Show per-scene progress")
    status_parser.add_argument("--output", type=_path, required=True)

    export = subparsers.add_parser("export", help="Rebuild the run-level dataset")
    export.add_argument("--output", type=_path, required=True)

    doctor = subparsers.add_parser("doctor", help="Validate config, adapters, and manifest")
    doctor.add_argument("--config", type=_path)
    doctor.add_argument("--manifest", type=_path)

    subparsers.add_parser("print-config", help="Print the built-in default config")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "index":
        rows = build_manifest(
            args.input_root, args.output, args.layout, args.images_per_scene, args.source
        )
        print(json.dumps({"scene_count": len(rows), "manifest": str(args.output)}, ensure_ascii=False))
        return
    if args.command == "run":
        summary = run_manifest(
            args.manifest,
            args.output,
            args.config,
            args.workers,
            not args.no_resume,
            set(args.scene_id or []) or None,
            args.from_stage,
            args.to_stage,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if args.command == "stage":
        summary = run_manifest(
            args.manifest,
            args.output,
            args.config,
            args.workers,
            False,
            set(args.scene_id),
            args.name,
            args.name,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if args.command == "status":
        print(json.dumps(status(args.output), ensure_ascii=False, indent=2))
        return
    if args.command == "export":
        print(json.dumps(aggregate_run(args.output), ensure_ascii=False, indent=2))
        return
    if args.command == "doctor":
        report = inspect(args.config, args.manifest)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(2)
        return
    if args.command == "print-config":
        print(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2))
        return
    raise AssertionError(args.command)
