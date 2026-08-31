#!/usr/bin/env python3
"""Run one bounded GPU workload and always restore the server keepalive.

The wrapper refuses to evict any GPU process except the exact /blob/thinking.py
keepalive.  The workload is placed in its own process group so vLLM workers are
terminated together on success, failure, timeout, SIGINT, or SIGTERM.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


KEEPALIVE = Path("/blob/thinking.py")
KEEPALIVE_PYTHON = Path("/opt/conda/envs/ptca/bin/python3.10")
WATCHDOG_PAUSE = Path("/home/aiscuser/tools/.gpu_keepalive/inference-window.pid")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _gpu_pids() -> list[int]:
    result = subprocess.run(
        [
            "nvidia-smi", "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return sorted({int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()})


def _command(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode(errors="replace") for part in raw.split(b"\0") if part]


def _is_keepalive(pid: int) -> bool:
    command = _command(pid)
    return bool(command) and Path(command[0]).name.startswith("python") and any(
        Path(part).resolve() == KEEPALIVE for part in command[1:] if part.startswith("/")
    )


def _wait_until(predicate: Any, timeout: float, interval: float = 0.5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _terminate_pid(pid: int, timeout: float = 20.0) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    if not _wait_until(lambda: not Path(f"/proc/{pid}").exists(), timeout):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _wait_until(lambda: not Path(f"/proc/{pid}").exists(), 5.0)


def _terminate_group(pid: int, timeout: float = 30.0) -> None:
    def group_exists() -> bool:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return False
        return True

    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    if not _wait_until(lambda: not group_exists(), timeout):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _wait_until(lambda: not group_exists(), 10.0)


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _restore_keepalive(report: dict[str, Any]) -> None:
    _wait_until(lambda: not _gpu_pids(), 60.0, 1.0)
    remaining = _gpu_pids()
    if remaining:
        report["keepalive_restored"] = False
        report["gpu_pids_before_restore"] = remaining
        report["cleanup_error"] = "GPU model processes still own memory; keepalive was not stacked on top"
        WATCHDOG_PAUSE.unlink(missing_ok=True)
        return
    process = subprocess.Popen(
        [str(KEEPALIVE_PYTHON), str(KEEPALIVE)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    restored = _wait_until(lambda: process.pid in _gpu_pids(), 120.0, 2.0)
    report["keepalive_pid"] = process.pid
    report["keepalive_restored"] = restored
    report["gpu_pids_after_restore"] = _gpu_pids()
    if not restored:
        report["cleanup_error"] = "keepalive did not acquire GPU memory within 120 seconds"
    WATCHDOG_PAUSE.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpus", required=True, help="Recorded CUDA_VISIBLE_DEVICES allocation")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=3300)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("a workload command is required after --")
    if args.timeout_seconds < 1 or args.timeout_seconds >= 3600:
        parser.error("--timeout-seconds must be between 1 and 3599")

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = run_dir / "gpu-window.json"
    report: dict[str, Any] = {
        "started_at": _now(),
        "gpus": args.gpus,
        "model_revision": args.model_revision,
        "command": command,
        "timeout_seconds": args.timeout_seconds,
        "status": "preflight",
    }
    initial_pids = _gpu_pids()
    foreign = [pid for pid in initial_pids if not _is_keepalive(pid)]
    if foreign:
        report.update({"status": "refused", "foreign_gpu_pids": foreign, "finished_at": _now()})
        _write_report(report_path, report)
        raise SystemExit(f"refusing to evict non-keepalive GPU PID(s): {foreign}")
    keepalive_pids = [pid for pid in initial_pids if _is_keepalive(pid)]
    report["stopped_keepalive_pids"] = keepalive_pids
    WATCHDOG_PAUSE.parent.mkdir(parents=True, exist_ok=True)
    WATCHDOG_PAUSE.write_text(str(os.getpid()) + "\n", encoding="ascii")
    report["watchdog_pause_file"] = str(WATCHDOG_PAUSE)
    for pid in keepalive_pids:
        _terminate_pid(pid)
    if not _wait_until(lambda: not _gpu_pids(), 60.0, 1.0):
        report.update({"status": "failed_preflight", "finished_at": _now()})
        _write_report(report_path, report)
        _restore_keepalive(report)
        _write_report(report_path, report)
        raise SystemExit("GPU memory did not clear after stopping keepalive")

    log_handle = (run_dir / "workload.log").open("ab", buffering=0)
    workload: subprocess.Popen[bytes] | None = None
    interrupted_signal: int | None = None

    def forward(signum: int, _frame: Any) -> None:
        nonlocal interrupted_signal
        interrupted_signal = signum
        if workload is not None and workload.poll() is None:
            try:
                os.killpg(workload.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)}
    exit_code = 1
    try:
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = args.gpus
        report["status"] = "running"
        _write_report(report_path, report)
        workload = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
        try:
            exit_code = workload.wait(timeout=args.timeout_seconds)
            report["status"] = "completed" if exit_code == 0 else "failed"
        except subprocess.TimeoutExpired:
            report["status"] = "timed_out"
            _terminate_group(workload.pid)
            exit_code = 124
        if interrupted_signal is not None:
            report["status"] = "interrupted"
            exit_code = 128 + interrupted_signal
    finally:
        if workload is not None:
            _terminate_group(workload.pid)
        log_handle.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        report["exit_code"] = exit_code
        report["finished_at"] = _now()
        report["gpu_pids_after_workload"] = _gpu_pids()
        _restore_keepalive(report)
        if not report.get("keepalive_restored") and exit_code == 0:
            exit_code = 125
            report["exit_code"] = exit_code
            report["status"] = "cleanup_failed"
        _write_report(report_path, report)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
