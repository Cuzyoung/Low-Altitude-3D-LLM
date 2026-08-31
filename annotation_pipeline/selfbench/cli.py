"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from selfbench.assets import import_initial_assets
from selfbench.fetch import fetch_manifest_assets
from selfbench.config import DEFAULT_CONFIG
from selfbench.converters import convert_questions
from selfbench.doctor import inspect
from selfbench.indexer import build_manifest
from selfbench.models import STAGES
from selfbench.quality_audit import build_quality_audit
from selfbench.refill import build_refill_manifest
from selfbench.runner import rebuild_run_summary, run_manifest, status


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
    index.add_argument("--layout", choices=("subdirs", "flat", "videos"), default="subdirs")
    index.add_argument("--images-per-scene", type=int, default=2)
    index.add_argument("--source", default="unlabeled-images")

    assets = subparsers.add_parser(
        "import-assets", help="Convert frozen initial assets into a pipeline manifest"
    )
    assets.add_argument("--input", type=_path, required=True)
    assets.add_argument("--output", type=_path, required=True)
    assets.add_argument("--scene-count", type=int)
    assets.add_argument("--seed", type=int, default=20260831)

    fetch = subparsers.add_parser(
        "fetch-assets", help="Download only media and point clouds referenced by a manifest"
    )
    fetch.add_argument("--manifest", type=_path, required=True)
    fetch.add_argument("--output-root", type=_path, required=True)
    fetch.add_argument("--output-manifest", type=_path, required=True)
    fetch.add_argument(
        "--blob-manager", type=_path, default=Path("/home/aiscuser/tools/blob_manager.py")
    )
    fetch.add_argument("--timeout-seconds", type=int, default=7200)

    refill = subparsers.add_parser(
        "refill", help="Assign missing original slots to unused reserve scenes"
    )
    refill.add_argument("--target-manifest", type=_path, required=True)
    refill.add_argument("--reserve-manifest", type=_path, required=True)
    refill.add_argument("--run", type=_path, required=True)
    refill.add_argument("--output", type=_path, required=True)
    refill.add_argument("--seed", type=int, default=20260831)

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
    export.add_argument("--target-manifest", type=_path)

    convert = subparsers.add_parser(
        "convert-3d", help="Convert canonical queries to model-specific 3D inputs"
    )
    convert.add_argument("--questions", type=_path, required=True)
    convert.add_argument("--output", type=_path, required=True)
    convert.add_argument("--limit", type=int)
    convert.add_argument("--qa-id", action="append")

    audit = subparsers.add_parser(
        "audit-quality", help="Summarize evidence quality and domain calibration signals"
    )
    audit.add_argument("--run", type=_path, required=True)
    audit.add_argument("--output", type=_path, required=True)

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
    if args.command == "import-assets":
        if args.scene_count is not None and args.scene_count < 1:
            raise SystemExit("--scene-count must be positive")
        report = import_initial_assets(
            args.input, args.output, scene_count=args.scene_count, seed=args.seed
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.command == "fetch-assets":
        report = fetch_manifest_assets(
            args.manifest,
            args.output_root,
            args.output_manifest,
            args.blob_manager,
            timeout_seconds=args.timeout_seconds,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.command == "refill":
        report = build_refill_manifest(
            args.target_manifest,
            args.reserve_manifest,
            args.run,
            args.output,
            seed=args.seed,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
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
        print(json.dumps(
            rebuild_run_summary(args.output, args.target_manifest), ensure_ascii=False, indent=2
        ))
        return
    if args.command == "convert-3d":
        report = convert_questions(
            args.questions,
            args.output,
            limit=args.limit,
            qa_ids=set(args.qa_id or []) or None,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.command == "audit-quality":
        report = build_quality_audit(args.run, args.output)
        print(json.dumps({
            "schema_version": report["schema_version"],
            "scope": report["scope"],
            "output": str(args.output),
        }, ensure_ascii=False, indent=2))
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
