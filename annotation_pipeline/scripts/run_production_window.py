#!/usr/bin/env python3
"""Start fixed-revision model services, run SelfBench, and stop every service."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(ROOT))

from selfbench.production_epoch import run_production_epoch  # noqa: E402


QWEN_REVISION = "59d61f3ce65a6d9863b86d2e96597125219dc754"
MAP_REVISION = "a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _health(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def _wait_health(url: str, process: subprocess.Popen[bytes], timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"service exited before health check: {url}; exit={process.returncode}")
        if _health(url):
            return
        time.sleep(2)
    raise TimeoutError(f"service did not become healthy in {timeout}s: {url}")


def _stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _start(command: list[str], gpu_ids: str, log_path: Path) -> tuple[subprocess.Popen[bytes], Any]:
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": gpu_ids,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    handle = log_path.open("ab", buffering=0)
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=handle,
        stderr=subprocess.STDOUT,
    )
    return process, handle


def main() -> int:
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument("--epoch-spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "production.json")
    parser.add_argument("--scene-id", action="append")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--startup-timeout", type=int, default=1200)
    parser.add_argument("--llm-gpus", default="0,1,2,3")
    parser.add_argument("--visual-gpu", default="4")
    parser.add_argument("--map-gpu", default="5")
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    service_dir = output / "services"
    service_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "started_at": _now(),
        "allocations": {
            "qwen": args.llm_gpus,
            "visual_experts": args.visual_gpu,
            "mapanything": args.map_gpu,
            "spare": "6,7",
        },
        "models": {
            "qwen": f"Qwen/Qwen3.5-35B-A3B@{QWEN_REVISION}",
            "mapanything": f"facebook/map-anything@{MAP_REVISION}",
        },
        "status": "starting",
    }
    _atomic_json(service_dir / "services.json", report)
    services: list[tuple[str, subprocess.Popen[bytes], Any]] = []
    exit_code = 1
    try:
        qwen_command = [
            str(ROOT / ".venvs" / "vllm-prod" / "bin" / "vllm"),
            "serve", str(ROOT / "model_cache" / "qwen3.5-35b-a3b-59d61f3"),
            "--served-model-name", "Qwen/Qwen3.5-35B-A3B",
            "--host", "127.0.0.1", "--port", "8000",
            "--tensor-parallel-size", str(len(args.llm_gpus.split(","))),
            "--gpu-memory-utilization", "0.88",
            "--max-model-len", "32768",
            "--reasoning-parser", "qwen3",
        ]
        qwen, qwen_log = _start(qwen_command, args.llm_gpus, service_dir / "vllm.log")
        services.append(("vllm", qwen, qwen_log))

        visual_command = [
            str(ROOT / ".venvs" / "visual-prod" / "bin" / "python"),
            str(ROOT / "adapters" / "visual_service.py"),
            "--oneformer", str(ROOT / "model_cache" / "oneformer-ade20k-swin-l-4a5bac8"),
            "--grounding-dino", str(ROOT / "model_cache" / "grounding-dino-base-12bdfa3"),
            "--sam-checkpoint", str(ROOT / "model_cache" / "sam2.1-hiera-base-plus-b732075" / "sam2.1_hiera_base_plus.pt"),
            "--dinov2", str(ROOT / "model_cache" / "dinov2-base-f9e44c8"),
            "--video-tracking-mode", "sparse",
            "--device", "cuda:0", "--port", "8010",
        ]
        visual, visual_log = _start(visual_command, args.visual_gpu, service_dir / "visual.log")
        services.append(("visual", visual, visual_log))

        map_command = [
            str(ROOT / ".venvs" / "mapanything-prod" / "bin" / "python"),
            str(ROOT / "adapters" / "mapanything_service.py"),
            "--model", str(ROOT / "model_cache" / "map-anything-a1d87e9"),
            "--device", "cuda:0", "--port", "8011",
        ]
        map_process, map_log = _start(map_command, args.map_gpu, service_dir / "mapanything.log")
        services.append(("mapanything", map_process, map_log))

        _wait_health("http://127.0.0.1:8000/health", qwen, args.startup_timeout)
        _wait_health("http://127.0.0.1:8010/health", visual, args.startup_timeout)
        _wait_health("http://127.0.0.1:8011/health", map_process, args.startup_timeout)
        report["status"] = "running_pipeline"
        report["healthy_at"] = _now()
        _atomic_json(service_dir / "services.json", report)

        if args.epoch_spec is not None:
            try:
                epoch = run_production_epoch(
                    args.epoch_spec.resolve(), output, args.config.resolve(), args.workers
                )
                report["epoch"] = epoch
                exit_code = 0
            except Exception as exc:
                report["pipeline_error"] = f"{type(exc).__name__}: {exc}"
                exit_code = 1
        else:
            command = [
                sys.executable, "-m", "selfbench", "run",
                "--manifest", str(args.manifest.resolve()),
                "--output", str(output),
                "--config", str(args.config.resolve()),
                "--workers", str(args.workers),
            ]
            for scene_id in args.scene_id or []:
                command.extend(["--scene-id", scene_id])
            exit_code = subprocess.run(command, cwd=ROOT, check=False).returncode
        report["status"] = "completed" if exit_code == 0 else "pipeline_failed"
        report["pipeline_exit_code"] = exit_code
    except Exception as exc:
        report["status"] = "service_failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        exit_code = 1
    finally:
        for name, process, handle in reversed(services):
            _stop(process)
            handle.close()
            report.setdefault("service_exit_codes", {})[name] = process.returncode
        report["finished_at"] = _now()
        report["all_services_stopped"] = all(process.poll() is not None for _, process, _ in services)
        _atomic_json(service_dir / "services.json", report)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
