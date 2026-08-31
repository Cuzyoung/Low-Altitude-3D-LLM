#!/usr/bin/env python3
"""Bulk-download the complete five-dataset source cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(ROOT))

from selfbench.bulk_cache import mirror_dataset_roots  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument(
        "--blob-manager", type=Path, default=Path("/home/aiscuser/tools/blob_manager.py")
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=int, default=86400)
    args = parser.parse_args()
    report = mirror_dataset_roots(
        args.cache_root.expanduser().resolve(),
        args.blob_manager.expanduser().resolve(),
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
