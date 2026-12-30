#!/usr/bin/env python3
"""Collect and install SCGO + MLIP + dev deps (torch pre-installed).

Copied into the Modal Docker build layer and imported at runtime by Kaggle GPU CI
so both runners share a single dependency-filtering implementation without
invalidating Modal's cached image layers when runtime pytest helpers change.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

_SKIP_PACKAGES = frozenset({"ruff", "pre-commit", "mypy", "vulture", "torch"})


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


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("mace", "upet", "uma"):
        print(f"Usage: {sys.argv[0]} mace|upet|uma", file=sys.stderr)
        return 2
    install_deps = collect_install_deps(Path("/build/pyproject.toml"), sys.argv[1])
    subprocess.run(["pip", "install", "--no-cache-dir", *install_deps], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
