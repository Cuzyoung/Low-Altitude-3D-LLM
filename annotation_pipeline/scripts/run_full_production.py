#!/usr/bin/env python3
"""Validate or execute the bounded 1.5K SelfBench production plan."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(ROOT))

from selfbench.full_production import run_full_production, validate_production_plan  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-index", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--reserve-manifest", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "production.json")
    parser.add_argument(
        "--blob-manager", type=Path, default=Path("/home/aiscuser/tools/blob_manager.py")
    )
    parser.add_argument("--batch-id", action="append")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=3300)
    parser.add_argument("--max-refill-rounds", type=int, default=10)
    parser.add_argument(
        "--batches-per-window",
        type=int,
        default=20,
        help="Keep one model bundle resident for this many 10-scene batches",
    )
    parser.add_argument("--source-cache-root", type=Path)
    parser.add_argument("--bulk-download-workers", type=int, default=2)
    parser.add_argument("--keep-staging", action="store_true")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Download assets and launch bounded GPU windows; default is read-only plan validation",
    )
    args = parser.parse_args()
    paths = [args.batch_index, args.target_manifest, args.reserve_manifest, args.config]
    paths = [path.expanduser().resolve() for path in paths]
    if not args.execute:
        report = validate_production_plan(paths[0], paths[1], paths[2])
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(2)
        return
    if args.staging_root is None or args.output is None:
        parser.error("--execute requires --staging-root and --output")
    report = run_full_production(
        paths[0],
        paths[1],
        paths[2],
        args.staging_root.expanduser().resolve(),
        args.output.expanduser().resolve(),
        paths[3],
        args.blob_manager.expanduser().resolve(),
        selected_batch_ids=set(args.batch_id or []) or None,
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
        max_refill_rounds=args.max_refill_rounds,
        keep_staging=args.keep_staging,
        batches_per_window=args.batches_per_window,
        source_cache_root=(
            args.source_cache_root.expanduser().resolve()
            if args.source_cache_root else None
        ),
        bulk_download_workers=args.bulk_download_workers,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
