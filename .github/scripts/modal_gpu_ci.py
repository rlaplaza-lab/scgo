#!/usr/bin/env python3
"""Modal H100 entry point for SCGO GPU CI (invoked by modal-gpu.yml).

Builds a cached image with CUDA torch + MLIP deps from ``pyproject.toml``,
mounts the checked-out repo at runtime, and delegates NumPy/CUDA checks,
process-group timeout/signal enforcement, and OOM guards to ``gpu_ci_common``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import modal

REPO_REMOTE = "/root/scgo"
_DEFAULT_TIMEOUT_SECONDS = 10800
IGNORE = [
    ".git",
    ".git/**",
    "dist",
    "dist/**",
    "*_searches",
    "*_searches/**",
    "*_ts_results",
    "*_ts_results/**",
    "benchmark/results",
    "benchmark/results/**",
    "examples/results",
    "examples/results/**",
    "**/__pycache__",
    "**/*.pyc",
    ".pytest_cache",
    ".pytest_cache/**",
    ".kaggle",
    ".kaggle/**",
    "**/kaggle.json",
    ".env",
]


def _parse_early_mlip_extra() -> str:
    """Read ``--mlip-extra`` before Modal builds the image for this process."""
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--mlip-extra" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--mlip-extra="):
            return arg.split("=", 1)[1]
    return os.environ.get("SCGO_MLIP_EXTRA", "mace")


MLIP_EXTRA = _parse_early_mlip_extra()
if MLIP_EXTRA not in ("mace", "upet", "uma"):
    raise SystemExit(
        f"Unsupported MLIP_EXTRA={MLIP_EXTRA!r}; expected 'mace', 'upet', or 'uma'."
    )


def _build_image(mlip_extra: str) -> modal.Image:
    """Layer CUDA torch, then MLIP deps from pyproject; mount the repo at runtime.

    Install scripts are copied as files (not inlined) because Modal's
    ``run_commands`` Dockerfile generator cannot parse multiline shell with
    ``for``/``break`` or heredocs.
    """
    return (
        modal.Image.debian_slim(python_version="3.12")
        .add_local_file(
            ".github/scripts/modal_install_torch.sh",
            "/build/modal_install_torch.sh",
            copy=True,
        )
        .run_commands("bash /build/modal_install_torch.sh")
        .add_local_file("pyproject.toml", "/build/pyproject.toml", copy=True)
        .add_local_file(
            ".github/scripts/modal_install_deps.py",
            "/build/modal_install_deps.py",
            copy=True,
        )
        .run_commands(f"python /build/modal_install_deps.py {mlip_extra}")
        .add_local_dir(
            ".",
            remote_path=REPO_REMOTE,
            copy=False,
            ignore=IGNORE,
        )
    )


app = modal.App(f"scgo-gpu-ci-{MLIP_EXTRA}")
image = _build_image(MLIP_EXTRA)


def _run_suite(
    mlip_extra: str,
    marker: str,
    *,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
) -> int:
    started_at = time.monotonic()
    workdir = Path(REPO_REMOTE)
    if not (workdir / "pyproject.toml").is_file():
        raise FileNotFoundError(
            f"Repo mount missing at {workdir}; expected pyproject.toml from "
            "add_local_dir in the Modal image."
        )
    os.chdir(workdir)
    scripts_dir = str(workdir / ".github" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import gpu_ci_common

    deadline = gpu_ci_common.compute_deadline(started_at, timeout_seconds)
    subprocess.run(
        [
            "pip",
            "install",
            "--no-cache-dir",
            "-e",
            f".[{mlip_extra},dev]",
            "--no-deps",
        ],
        check=True,
    )
    gpu_ci_common.assert_numpy_version(workdir)
    gpu_ci_common.assert_cuda_usable()
    return gpu_ci_common.run_pytest_suite(
        [sys.executable], marker, deadline=deadline, runner_label="Modal"
    )


@app.function(image=image, gpu="H100", timeout=4 * 60 * 60)
def run_gpu_tests(
    mlip_extra: str,
    marker: str,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
) -> int:
    """Install the editable package and run the GPU pytest suite on an H100."""
    try:
        return _run_suite(mlip_extra, marker, timeout_seconds=timeout_seconds)
    except Exception:
        print("SCGO Modal runner failed:", flush=True)
        print(traceback.format_exc(), flush=True)
        return 1


@app.local_entrypoint()
def main(
    mlip_extra: str = MLIP_EXTRA,
    marker: str = "",
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
) -> None:
    """Launch the remote H100 suite; exit with the remote pytest return code."""
    if mlip_extra != MLIP_EXTRA:
        raise SystemExit(
            f"--mlip-extra={mlip_extra!r} does not match image built for "
            f"{MLIP_EXTRA!r}; pass the same value Modal saw at import time."
        )
    if not marker.strip():
        raise SystemExit("--marker is required (pytest -m expression)")

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if mlip_extra == "uma" and not hf_token:
        raise SystemExit(
            "HF_TOKEN environment variable is required for --mlip-extra=uma "
            "(fairchem gated HuggingFace weights)."
        )

    runner = run_gpu_tests
    if hf_token:
        # Inject HF_TOKEN strictly at container runtime, never into cached image layers.
        runner = run_gpu_tests.with_options(
            secrets=[modal.Secret.from_dict({"HF_TOKEN": hf_token})]
        )

    code = runner.remote(mlip_extra, marker, timeout_seconds)
    if code != 0:
        raise SystemExit(code)
