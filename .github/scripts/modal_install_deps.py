#!/usr/bin/env python3
"""Install CUDA torch and filtered SCGO + MLIP + dev deps.

Copied into the Modal Docker build layer (``--torch-only`` then ``<extra>``)
and imported at runtime by Kaggle GPU CI so both runners share one CUDA-torch
and dependency-filtering implementation without invalidating Modal's cached
image layers when runtime pytest helpers change.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

_SKIP_PACKAGES = frozenset({"ruff", "pre-commit", "mypy", "vulture", "torch"})

PYTORCH_CUDA_INDEXES: tuple[str, ...] = (
    "https://download.pytorch.org/whl/cu126",
    "https://download.pytorch.org/whl/cu130",
    "https://download.pytorch.org/whl/cu128",
)
PYPI_INDEX = "https://pypi.org/simple"
DEFAULT_TORCH_SPECS: tuple[str, ...] = (
    "torch>=2.12.0,<2.13",
    "torch>=2.8.0,<2.16",
)


def _requirement_name(dep: str) -> str:
    return re.split(r"[<>=!~;\s\[]", dep.strip(), maxsplit=1)[0].lower()


def filter_install_deps(deps: list[str]) -> list[str]:
    """Strip lint tools and pre-installed ``torch`` while keeping ``torch-sim-atomistic``."""
    return [dep for dep in deps if _requirement_name(dep) not in _SKIP_PACKAGES]


def collect_install_deps(pyproject_path: Path, mlip_extra: str) -> list[str]:
    """Read *pyproject_path* and return filtered base + *mlip_extra* + dev deps."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    deps = list(data["project"]["dependencies"])
    deps.extend(data["project"]["optional-dependencies"][mlip_extra])
    deps.extend(data["project"]["optional-dependencies"]["dev"])
    return filter_install_deps(deps)


def install_torch_cuda(
    pip_cmd: list[str] | None = None,
    *,
    specs: tuple[str, ...] | None = None,
    pypi_index: str | None = None,
) -> None:
    """Install CUDA torch trying cu126 -> cu130 -> cu128 with fallback spec."""
    pip = ["pip"] if pip_cmd is None else list(pip_cmd)
    if specs is None:
        primary = os.environ.get("TORCH_SPEC", DEFAULT_TORCH_SPECS[0])
        fallback = os.environ.get("FALLBACK_TORCH_SPEC", DEFAULT_TORCH_SPECS[1])
        specs = (primary, fallback)
    extra_idx = (
        os.environ.get("PYPI_INDEX", PYPI_INDEX) if pypi_index is None else pypi_index
    )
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
                extra_idx,
            ]
            last_cmd = cmd
            print("+ " + " ".join(cmd), flush=True)
            completed = subprocess.run(cmd)
            if completed.returncode == 0:
                print(f"Installed {spec} from {index}", flush=True)
                return
            print(
                f"Torch install ({spec}) failed from {index} "
                f"(exit {completed.returncode}); trying next option",
                flush=True,
            )
    raise subprocess.CalledProcessError(1, last_cmd)


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("--torch-only", "mace", "upet", "uma"):
        print(f"Usage: {sys.argv[0]} --torch-only|mace|upet|uma", file=sys.stderr)
        return 2
    if sys.argv[1] == "--torch-only":
        install_torch_cuda()
        return 0
    install_deps = collect_install_deps(Path("/build/pyproject.toml"), sys.argv[1])
    subprocess.run(["pip", "install", "--no-cache-dir", *install_deps], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
