#!/usr/bin/env python3
"""Kaggle kernel entry point for SCGO GPU CI (rendered by kaggle-gpu.yml)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

PYTEST_MARKER = "__PYTEST_MARKER__"
MLIP_EXTRA = "__MLIP_EXTRA__"
RUN_STAMP = "__RUN_STAMP__"
TIMEOUT_SECONDS = "__TIMEOUT_SECONDS__"
CONDA_ENV = "scgo-gpu"
# Use /tmp so pytest/pip artifacts are not saved as Kaggle kernel output.
WORKDIR = Path("/tmp/scgo")
VENV_DIR = Path("/tmp/scgo-venv")
# Kaggle mounts datasets at /kaggle/input/<slug> or /kaggle/input/datasets/<owner>/<slug>.
DATASET_OWNER = "rlaplaza"
DATASET_SLUG = "scgocisrc"
DATASET_INPUT = Path("/kaggle/input") / DATASET_SLUG
SOURCE_ARCHIVE = "scgo-src.tar.gz"
STAMP_FILENAME = ".ci_bundle_stamp.json"
PYTORCH_CUDA_INDEXES = (
    "https://download.pytorch.org/whl/cu126",
    "https://download.pytorch.org/whl/cu130",
    "https://download.pytorch.org/whl/cu128",
)
PYPI_INDEX = "https://pypi.org/simple"


def log(message: str) -> None:
    print(message, flush=True)


def run(
    cmd: list[str], *, cwd: str | Path | None = None, env: dict[str, str] | None = None
) -> None:
    log("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cwd, env=env)


def _resolve_timeout_seconds() -> int | None:
    raw = str(TIMEOUT_SECONDS).strip()
    if not raw or raw.startswith("__"):
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _log_kaggle_inputs() -> None:
    inputs_root = Path("/kaggle/input")
    if not inputs_root.is_dir():
        log("No /kaggle/input directory mounted")
        return
    log("Kaggle input mounts:")
    for path in sorted(inputs_root.rglob("*")):
        if path.is_file():
            log(f"  {path} ({path.stat().st_size} bytes)")


def _conda_exe() -> str | None:
    """Return a usable conda executable, or ``None`` when conda is unavailable."""
    for candidate in (
        os.environ.get("CONDA_EXE", ""),
        "/opt/conda/bin/conda",
        shutil.which("conda") or "",
    ):
        if not candidate:
            continue
        if candidate == "conda":
            resolved = shutil.which(candidate)
            if resolved:
                return resolved
        elif os.path.isfile(candidate):
            return candidate
    return None


def _conda_python(conda: str) -> list[str]:
    conda_env = os.environ.copy()
    conda_env["CONDA_PLUGINS_AUTO_ACCEPT_TOS"] = "yes"
    for channel in (
        "https://repo.anaconda.com/pkgs/main",
        "https://repo.anaconda.com/pkgs/r",
    ):
        subprocess.run(
            [conda, "tos", "accept", "--override-channels", "--channel", channel],
            env=conda_env,
            check=False,
        )
    run([conda, "create", "-y", "-n", CONDA_ENV, "python=3.12"], env=conda_env)
    return [conda, "run", "--no-capture-output", "-n", CONDA_ENV, "python"]


def _venv_python() -> list[str] | None:
    """Create an isolated venv under /tmp so preinstalled Kaggle packages cannot conflict."""
    if VENV_DIR.exists():
        shutil.rmtree(VENV_DIR)
    proc = subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)])
    venv_py = VENV_DIR / "bin" / "python"
    if proc.returncode == 0 and venv_py.is_file():
        log(f"Using isolated venv interpreter {venv_py}")
        return [str(venv_py)]
    return None


def _resolve_python() -> list[str]:
    """Prefer a fresh conda env, then an isolated venv, then system Python."""
    conda = _conda_exe()
    if conda is not None:
        return _conda_python(conda)
    venv_py = _venv_python()
    if venv_py is not None:
        return venv_py
    log(f"conda and venv unavailable; using system interpreter {sys.executable}")
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchvision", "torchaudio"],
        check=False,
    )
    return [sys.executable]


def _extract_dataset_archive(archive: Path) -> None:
    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    WORKDIR.mkdir(parents=True, exist_ok=True)
    log(f"Extracting bundled source from {archive}")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=WORKDIR, filter="data")


def _effective_run_stamp() -> str:
    placeholder = "__RUN" + "_STAMP__"
    cleaned = RUN_STAMP.strip()
    if not cleaned or cleaned == placeholder:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", cleaned):
        raise ValueError(f"Invalid RUN_STAMP identifier: {cleaned!r}")
    return cleaned


def _candidate_dataset_dirs() -> list[Path]:
    """Return candidate directories where Kaggle may mount the CI source dataset."""
    candidates: list[Path] = [
        DATASET_INPUT,
        Path("/kaggle/input/datasets") / DATASET_OWNER / DATASET_SLUG,
    ]
    root = Path("/kaggle/input")
    if root.is_dir():
        for match in sorted(root.rglob(DATASET_SLUG)):
            if match.is_dir() and match not in candidates:
                candidates.append(match)
    return [cand for cand in candidates if cand.is_dir()]


def _resolve_dataset_dir() -> Path | None:
    """Locate an unpacked CI source dataset tree containing ``pyproject.toml``."""
    for cand in _candidate_dataset_dirs():
        if (cand / "pyproject.toml").is_file():
            return cand
        for sub in sorted(cand.iterdir()):
            if sub.is_dir() and (sub / "pyproject.toml").is_file():
                return sub
    return None


def _find_dataset_archive() -> Path | None:
    """Locate ``scgo-src.tar.gz`` whether or not Kaggle unpacked top-level files."""
    for cand in _candidate_dataset_dirs():
        direct = cand / SOURCE_ARCHIVE
        if direct.is_file():
            return direct
        matches = sorted(cand.rglob(SOURCE_ARCHIVE))
        if matches:
            return matches[0]
    root = Path("/kaggle/input")
    if root.is_dir():
        matches = sorted(root.rglob(SOURCE_ARCHIVE))
        if matches:
            return matches[0]
    return None


def _copy_dataset_tree(dataset_dir: Path) -> None:
    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    log(f"Copying bundled source tree from {dataset_dir}")
    shutil.copytree(
        dataset_dir,
        WORKDIR,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        dirs_exist_ok=True,
    )


def _fetch_repo_from_dataset() -> bool:
    archive = _find_dataset_archive()
    if archive is not None:
        _extract_dataset_archive(archive)
        return True
    dataset_dir = _resolve_dataset_dir()
    if dataset_dir is not None:
        _copy_dataset_tree(dataset_dir)
        return True
    return False


def _verify_bundle_stamp() -> None:
    expected = _effective_run_stamp()
    if not expected:
        return
    stamp_path = WORKDIR / STAMP_FILENAME
    if not stamp_path.is_file():
        raise RuntimeError(
            f"CI bundle missing {STAMP_FILENAME} (expected stamp {expected!r}). "
            "Kaggle may have mounted an older dataset version."
        )
    data = json.loads(stamp_path.read_text(encoding="utf-8"))
    actual = str(data.get("run_stamp", "")).strip()
    if actual != expected:
        raise RuntimeError(
            f"Stale Kaggle dataset bundle: expected stamp {expected!r}, got {actual!r}."
        )
    log(f"Verified CI bundle stamp: {actual}")


def _fetch_repo() -> None:
    if not _fetch_repo_from_dataset():
        raise FileNotFoundError(
            "Kaggle dataset bundle 'rlaplaza/scgocisrc' not found in the kernel "
            "input; the kaggle-gpu.yml workflow publishes and polls it to "
            "'complete' before launching the kernel."
        )
    log("Using CI source bundle from Kaggle dataset input")
    _verify_bundle_stamp()


def _install_torch_stack(pip: list[str]) -> None:
    """Install CUDA torch matching modal_install_torch.sh (cu126 -> cu130 -> cu128)."""
    specs = ("torch>=2.12.0,<2.13", "torch>=2.8.0,<2.16")
    last_cmd: list[str] = []
    for spec in specs:
        for index in PYTORCH_CUDA_INDEXES:
            cmd = [
                *pip,
                "install",
                "--no-cache-dir",
                spec,
                "--index-url",
                index,
                "--extra-index-url",
                PYPI_INDEX,
            ]
            last_cmd = cmd
            log("+ " + " ".join(cmd))
            completed = subprocess.run(cmd)
            if completed.returncode == 0:
                log(f"Installed {spec} from {index}")
                return
            log(
                f"Torch install ({spec}) failed from {index} "
                f"(exit {completed.returncode}); trying next option"
            )
    raise subprocess.CalledProcessError(1, last_cmd)


def main() -> int:
    started_at = time.monotonic()
    timeout_s = _resolve_timeout_seconds()
    run_stamp = _effective_run_stamp()
    if run_stamp:
        log(f"KAGGLE_CI_RUN_STAMP={run_stamp}")
    exit_code = 1
    try:
        if MLIP_EXTRA not in ("mace", "upet"):
            raise ValueError(
                f"Unsupported MLIP_EXTRA={MLIP_EXTRA!r}; expected 'mace' or 'upet' "
                "(UMA is not run on Kaggle — HuggingFace auth for fairchem weights)."
            )
        _log_kaggle_inputs()
        _fetch_repo()
        os.chdir(WORKDIR)
        sys.path.insert(0, str(WORKDIR / ".github" / "scripts"))
        import gpu_ci_common
        import modal_install_deps

        deadline = gpu_ci_common.compute_deadline(started_at, timeout_s)
        py = _resolve_python()
        pip = [*py, "-m", "pip"]
        run([*pip, "install", "--upgrade", "pip"])
        run(
            [
                *pip,
                "install",
                "--no-cache-dir",
                gpu_ci_common.numpy_requirement(WORKDIR / "pyproject.toml"),
            ]
        )
        _install_torch_stack(pip)
        log(f"Installing scgo[{MLIP_EXTRA},dev] for GPU suite")
        install_deps = modal_install_deps.collect_install_deps(
            WORKDIR / "pyproject.toml", MLIP_EXTRA
        )
        run(
            [
                *pip,
                "install",
                "--no-cache-dir",
                "-e",
                f".[{MLIP_EXTRA},dev]",
                "--no-deps",
            ]
        )
        run([*pip, "install", "--no-cache-dir", *install_deps])
        run(
            [
                *py,
                "-c",
                (
                    "import sys; sys.path.insert(0, '.github/scripts'); "
                    "import gpu_ci_common as c; "
                    "c.assert_numpy_version(); c.assert_cuda_usable()"
                ),
            ]
        )
        exit_code = gpu_ci_common.run_pytest_suite(
            py, PYTEST_MARKER, deadline=deadline, runner_label="Kaggle"
        )
        return exit_code
    except Exception:
        log("SCGO Kaggle runner failed:")
        log(traceback.format_exc())
        exit_code = 1
        return 1
    finally:
        log(f"KAGGLE_CI_EXIT_CODE={exit_code}")


if __name__ == "__main__":
    sys.exit(main())
