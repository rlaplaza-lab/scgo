#!/usr/bin/env python3
"""Shared runtime helpers for Kaggle and Modal GPU CI runners."""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

# Unit tests that simulate GPU OOM / NEB degradation tag their message with this
# token so they never trip the unexpected-OOM CI guard.
SYNTHETIC_FAILURE_TOKEN = "scgo-simulated-failure"
TIMEOUT_RESERVE_SECONDS = 120
SIGTERM_GRACE_SECONDS = 15
SMOKE_TIMEOUT_SECONDS = 3600
FULL_TIMEOUT_SECONDS = 10800

# Source paths excluded from both Kaggle tarballs and Modal repo mounts.
# Entries starting with "**/" match anywhere; others are repo-root paths.
BUNDLE_EXCLUDE_PATTERNS: tuple[str, ...] = (
    ".git",
    "dist",
    "*_searches",
    "*_ts_results",
    "benchmark/results",
    "examples/results",
    "**/__pycache__",
    "**/*.pyc",
    ".pytest_cache",
    ".kaggle",
    "**/kaggle.json",
    ".env",
)

_MAX_OOM_LINES = 20


def modal_ignore_patterns() -> list[str]:
    """Return Modal ``add_local_dir(ignore=...)`` globs derived from ``BUNDLE_EXCLUDE_PATTERNS``."""
    out: list[str] = []
    for pat in BUNDLE_EXCLUDE_PATTERNS:
        out.append(pat)
        if not pat.startswith("**/") and pat != ".env":
            out.append(f"{pat}/**")
    return out


def tar_exclude_args() -> list[str]:
    """Return GNU ``tar --exclude=...`` arguments derived from ``BUNDLE_EXCLUDE_PATTERNS``."""
    args: list[str] = []
    for pat in BUNDLE_EXCLUDE_PATTERNS:
        if pat == ".git" or pat.startswith("**/"):
            args.append(f"--exclude={pat}")
        else:
            args.append(f"--exclude=./{pat}")
    return args


def resolve_gpu_marker_and_timeout(
    suite: str, mode: str, input_marker: str = ""
) -> tuple[str, int]:
    """Return ``(pytest_marker, timeout_seconds)`` for a GPU CI suite/mode.

    Always excludes ``not benchmark``.
    """
    cleaned = input_marker.strip()
    if cleaned:
        marker = f"({cleaned}) and requires_{suite} and not benchmark"
    elif mode == "smoke":
        marker = f"gpu_smoke and requires_{suite} and not benchmark"
    else:
        marker = f"requires_cuda and requires_{suite} and not benchmark"
    timeout_s = (
        SMOKE_TIMEOUT_SECONDS
        if mode == "smoke" and not cleaned
        else FULL_TIMEOUT_SECONDS
    )
    return marker, timeout_s


def log(message: str) -> None:
    """Print *message* immediately with line flush."""
    print(message, flush=True)


def compute_deadline(started_at: float, timeout_seconds: int | None) -> float | None:
    """Return monotonic deadline leaving reserve time for log flush and teardown."""
    if timeout_seconds is None or timeout_seconds <= 0:
        return None
    return started_at + max(60, timeout_seconds - TIMEOUT_RESERVE_SECONDS)


def numpy_requirement(pyproject_path: Path) -> str:
    """Return the ``numpy`` version specifier from *pyproject_path*."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    for dep in data["project"]["dependencies"]:
        if dep.startswith("numpy"):
            return str(dep)
    raise RuntimeError(f"numpy requirement missing from {pyproject_path}")


def assert_numpy_version(workdir: Path = Path(".")) -> None:
    """Verify installed NumPy satisfies ``pyproject.toml`` in *workdir*."""
    import numpy as np
    from packaging.requirements import Requirement
    from packaging.version import Version

    spec = numpy_requirement(workdir / "pyproject.toml")
    req = Requirement(spec)
    if not req.specifier.contains(Version(np.__version__), prereleases=True):
        raise RuntimeError(f"NumPy {np.__version__} does not satisfy {spec!r}")
    log(f"NumPy {np.__version__} satisfies {spec!r}")


def assert_cuda_usable() -> None:
    """Verify CUDA is available, compute capability >= sm_70, and tensor alloc works."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    name = torch.cuda.get_device_name()
    cap = torch.cuda.get_device_capability()
    log(f"GPU: {name}, capability sm_{cap[0]}{cap[1]}")
    if cap[0] < 7:
        raise RuntimeError(
            f"GPU {name} (sm_{cap[0]}{cap[1]}) is incompatible with the "
            "installed PyTorch CUDA build; use sm_70+ (e.g. NvidiaTeslaT4 or H100)"
        )
    torch.ones(1, device="cuda")
    log("CUDA smoke test passed")


def _signal_process_group(
    proc: subprocess.Popen[str], pgid: int | None, sig: signal.Signals
) -> None:
    """Send *sig* to *pgid* if known, falling back to signaling *proc* directly."""
    if pgid is not None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, sig)
    elif sig == signal.SIGKILL:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
    else:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.terminate()


def terminate_process_group(
    proc: subprocess.Popen[str],
    *,
    grace_seconds: float = SIGTERM_GRACE_SECONDS,
) -> None:
    """Terminate *proc* and any child processes it spawned (SIGTERM then SIGKILL)."""
    if proc.poll() is not None:
        return
    try:
        pgid: int | None = os.getpgid(proc.pid)
    except OSError:
        pgid = None
    _signal_process_group(proc, pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    _signal_process_group(proc, pgid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)


def is_unexpected_oom_line(line: str) -> bool:
    """True when *line* reports a genuine (non-simulated) GPU degradation.

    Mirrors the canonical OOM rule in ``scgo.utils.cuda.is_cuda_oom_error``.
    Generic torch-sim memory-estimation probe chatter is deliberately excluded.
    """
    lowered = line.lower()
    if SYNTHETIC_FAILURE_TOKEN in lowered:
        return False
    if "out of memory" in lowered or "outofmemory" in lowered:
        return True
    if re.search(r"\bmax_metric\b", lowered):
        return True
    if "hit cuda oom" in lowered or "retry still oom" in lowered:
        return True
    if "parallel neb band unusable" in lowered:
        return any(
            marker in lowered
            for marker in (
                "out of memory",
                "outofmemory",
                "batched force evaluation",
                "neb not processed",
            )
        )
    return False


def run_pytest_streaming(
    cmd: list[str],
    env: dict[str, str],
    *,
    deadline: float | None = None,
    runner_label: str = "GPU",
    grace_seconds: float = SIGTERM_GRACE_SECONDS,
) -> tuple[int, list[str]]:
    """Run *cmd* in its own process group, tee output, and enforce *deadline*."""
    oom_lines: list[str] = []
    timed_out = threading.Event()
    interrupted_sig: int | None = None
    timer: threading.Timer | None = None

    with subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    ) as proc:
        try:
            pgid: int | None = os.getpgid(proc.pid)
        except OSError:
            pgid = None

        prev_handlers: dict[signal.Signals, Any] = {}

        def _on_signal(signum: int, _frame: Any) -> None:
            nonlocal interrupted_sig
            interrupted_sig = signum
            # Async-signal-safe: avoid print/wait inside the signal handler.
            _signal_process_group(proc, pgid, signal.SIGTERM)

        def _on_timeout() -> None:
            timed_out.set()
            terminate_process_group(proc, grace_seconds=grace_seconds)

        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)

        if deadline is not None:
            delay = max(0.0, deadline - time.monotonic())
            timer = threading.Timer(delay, _on_timeout)
            timer.daemon = True
            timer.start()

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                if len(oom_lines) < _MAX_OOM_LINES and is_unexpected_oom_line(line):
                    oom_lines.append(line.rstrip())
                if timed_out.is_set() or interrupted_sig is not None:
                    break
            returncode = proc.wait()
        finally:
            if timer is not None:
                timer.cancel()
            terminate_process_group(proc, grace_seconds=grace_seconds)
            for restore_sig, handler in prev_handlers.items():
                signal.signal(restore_sig, handler)

    if interrupted_sig is not None:
        log(f"SCGO {runner_label} runner interrupted by signal {interrupted_sig}.")
        return 128 + interrupted_sig, oom_lines
    if timed_out.is_set():
        log(f"SCGO {runner_label} runner reached internal timeout deadline.")
        return 124, oom_lines
    return int(returncode), oom_lines


def run_pytest_suite(
    python_cmd: list[str],
    marker: str,
    *,
    deadline: float | None,
    runner_label: str,
) -> int:
    """Run the GPU pytest suite with shared env vars, timeout, and OOM guard."""
    env = os.environ.copy()
    env["SCGO_BATCH_TEST_SAMPLES"] = "15"
    env.setdefault("SCGO_CI_NO_MLIP_SKIPS", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")
    # Reduce allocator fragmentation on GPU for large short-lived fused NEB batches.
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # e3nn (pulled by scgo[mace]) unpickles constants.pt via torch.load; PyTorch
    # >=2.6 defaults weights_only=True and rejects it. Harmless on UPET/UMA.
    env.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "0")

    pytest_timeout = "1800" if "gpu_smoke" in marker else "3600"
    pytest_cmd = [
        *python_cmd,
        "-m",
        "pytest",
        "tests/",
        "-m",
        marker,
        "-v",
        "--tb=short",
        f"--timeout={pytest_timeout}",
        "--capture=tee-sys",
        "--log-cli-level=INFO",
        "--log-cli-format=%(asctime)s %(levelname)s %(name)s: %(message)s",
        "-rA",
        "--durations=25",
    ]
    log("+ " + " ".join(pytest_cmd))
    returncode, oom_lines = run_pytest_streaming(
        pytest_cmd, env, deadline=deadline, runner_label=runner_label
    )
    if oom_lines:
        log("")
        log(
            "SCGO GPU CI: NEB bands were dropped due to GPU memory pressure. "
            "Green tests are not enough here: this means the transition-state "
            "stage silently degraded. Failing the job."
        )
        for line in oom_lines:
            log(f"  OOM> {line}")
        return int(returncode or 1)
    return int(returncode)


def _cli() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "tar-excludes":
        for arg in tar_exclude_args():
            print(arg)
        return 0
    if len(sys.argv) in (4, 5) and sys.argv[1] == "resolve-marker":
        suite, mode = sys.argv[2], sys.argv[3]
        input_marker = sys.argv[4] if len(sys.argv) == 5 else ""
        marker, timeout_s = resolve_gpu_marker_and_timeout(suite, mode, input_marker)
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if gh_out:
            with Path(gh_out).open("a", encoding="utf-8") as handle:
                handle.write(f"marker={marker}\n")
                handle.write(f"timeout_seconds={timeout_s}\n")
        log(
            f"Resolved suite={suite} mode={mode} marker={marker} "
            f"timeout_seconds={timeout_s}"
        )
        return 0
    print(
        f"Usage: {sys.argv[0]} tar-excludes | resolve-marker <suite> <mode> [marker]",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
