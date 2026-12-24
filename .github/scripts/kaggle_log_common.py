#!/usr/bin/env python3
"""Shared helpers for redacting and parsing Kaggle kernel logs.

Both kaggle_run_kernel.py and dump_kaggle_kernel_log.py consume kernel logs
that may contain secrets (Kaggle API tokens, KGAT_* auth strings); keep the
redaction/parsing logic here so the two call sites stay in sync.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

_REDACT_PATTERNS = (
    re.compile(r"KGAT_[A-Za-z0-9_-]+"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"(?i)(api[_-]?token|access[_-]?token|kaggle[_-]?key)\s*[:=]\s*\S+"),
)


def redact_text(text: str) -> str:
    redacted = text
    for pattern in _REDACT_PATTERNS:
        redacted = pattern.sub("***", redacted)
    return redacted


def run_redacted_cmd(
    cmd: list[str], *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if completed.stdout:
        print(
            redact_text(completed.stdout),
            end="" if completed.stdout.endswith("\n") else "\n",
        )
    if completed.stderr:
        print(
            redact_text(completed.stderr),
            end="" if completed.stderr.endswith("\n") else "\n",
            file=sys.stderr,
        )
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode, cmd, output=completed.stdout, stderr=completed.stderr
        )
    return completed


def parse_kaggle_log(text: str) -> str:
    text = text.strip()
    if not text:
        return text

    entries: list[dict] = []
    try:
        payload = json.loads(text)
        if isinstance(payload, list):
            entries = [item for item in payload if isinstance(item, dict)]
        elif isinstance(payload, dict):
            entries = [payload]
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(text):
            while idx < len(text) and text[idx] in ", \n\r\t":
                idx += 1
            if idx >= len(text):
                break
            try:
                obj, end = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                return text
            if isinstance(obj, dict):
                entries.append(obj)
            idx = end

    if not entries:
        return text

    chunks: list[str] = []
    for entry in entries:
        data = entry.get("data")
        if isinstance(data, str):
            chunks.append(data)
    return "".join(chunks) if chunks else text


def download_kernel_logs(
    slug: str,
    output_dir: Path,
    *,
    clean: bool = False,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
) -> list[tuple[Path, str]]:
    """Download Kaggle kernel logs, returning ``(path, redacted_parsed_text)`` pairs."""
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "kernels", "output", slug, "-p", str(output_dir)]
    if runner is not None:
        runner(cmd)
    else:
        run_redacted_cmd(cmd, check=False)
    log_files = sorted(output_dir.glob("*.log"))
    if not log_files:
        log_files = sorted(output_dir.rglob("*.log"))
    return [
        (
            log_path,
            redact_text(
                parse_kaggle_log(log_path.read_text(encoding="utf-8", errors="replace"))
            ),
        )
        for log_path in log_files
    ]


def download_kernel_log(
    slug: str,
    output_dir: Path,
    *,
    clean: bool = True,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
) -> tuple[Path | None, str]:
    """Download a Kaggle kernel log, returning ``(log_path, redacted_parsed_text)``."""
    logs = download_kernel_logs(slug, output_dir, clean=clean, runner=runner)
    return logs[0] if logs else (None, "")
