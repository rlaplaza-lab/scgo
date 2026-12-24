#!/usr/bin/env python3
"""Download and print a Kaggle kernel log (NDJSON or plain text)."""

from __future__ import annotations

import sys
from pathlib import Path

from kaggle_log_common import download_kernel_logs


def main() -> int:
    if len(sys.argv) != 3:
        print(
            f"usage: {sys.argv[0]} <kernel-slug-or-owner/slug> <output-dir>",
            file=sys.stderr,
        )
        return 2

    kernel = sys.argv[1]
    output_dir = Path(sys.argv[2])
    logs = download_kernel_logs(kernel, output_dir, clean=False)
    if not logs:
        print(f"No .log files under {output_dir}", file=sys.stderr)
        return 1

    for log_path, redacted_log in logs:
        print(f"::group::Kaggle kernel log ({log_path.name})")
        print(redacted_log)
        print("::endgroup::")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
