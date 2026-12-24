#!/usr/bin/env python3
"""Install SCGO + MLIP + dev deps into a Modal image (torch already installed)."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path


def _requirement_name(dep: str) -> str:
    return re.split(r"[<>=!~;\s\[]", dep.strip(), maxsplit=1)[0].lower()


def _filter_install_deps(deps: list[str]) -> list[str]:
    """Filter lint tooling and pre-installed torch while keeping packages like torch-sim-atomistic."""
    skip_prefixes = ("ruff", "pre-commit", "mypy", "vulture")
    return [
        dep
        for dep in deps
        if not dep.startswith(skip_prefixes) and _requirement_name(dep) != "torch"
    ]


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("mace", "upet", "uma"):
        print(
            f"Usage: {sys.argv[0]} mace|upet|uma",
            file=sys.stderr,
        )
        return 2
    mlip_extra = sys.argv[1]
    data = tomllib.loads(Path("/build/pyproject.toml").read_text(encoding="utf-8"))
    deps = list(data["project"]["dependencies"])
    deps.extend(data["project"]["optional-dependencies"][mlip_extra])
    deps.extend(data["project"]["optional-dependencies"]["dev"])
    install_deps = _filter_install_deps(deps)
    subprocess.run(
        ["pip", "install", "--no-cache-dir", *install_deps],
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
