#!/usr/bin/env python3
"""Push a Kaggle GPU kernel, wait for completion, and verify run-specific logs."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from kaggle_log_common import (
    download_kernel_log as _download_kernel_log,
)
from kaggle_log_common import (
    redact_text,
    run_redacted_cmd,
)


def run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run_redacted_cmd(cmd, check=check)


_TRANSIENT_HTTP_RE = re.compile(
    r"\b(?:http\s*(?:error\s*)?(?:429|500|502|503|504)|"
    r"(?:429|500|502|503|504)\s+(?:too many requests|internal server error|"
    r"bad gateway|service unavailable|gateway timeout|client error|server error)|"
    r"too many requests|bad gateway|service unavailable|gateway timeout|"
    r"internal server error)\b",
    re.IGNORECASE,
)


def _is_push_session_limit_error(output: str) -> bool:
    return "maximum batch gpu session count" in output.lower()


def _is_push_transient_http_error(output: str) -> bool:
    return bool(_TRANSIENT_HTTP_RE.search(output))


def _is_push_failure(returncode: int, output: str) -> bool:
    lowered = output.lower()
    if returncode != 0:
        return True
    if "kernel push error" in lowered or "error:" in lowered:
        return True
    return "successfully pushed" not in lowered


def push_kernel_with_retries(
    staging_dir: Path,
    *,
    timeout_seconds: int,
    push_retries: int = 30,
    push_retry_seconds: int = 30,
) -> None:
    """Push staged Kaggle kernel, failing on CLI push errors that exit 0."""
    push_cmd = ["kaggle", "kernels", "push", "-p", str(staging_dir)]
    if timeout_seconds > 0:
        push_cmd.extend(["--timeout", str(timeout_seconds)])

    max_attempts = max(1, int(push_retries))
    for attempt in range(1, max_attempts + 1):
        completed = run_cmd(push_cmd, check=False)
        combined = f"{completed.stdout or ''}\n{completed.stderr or ''}".strip()
        if not _is_push_failure(completed.returncode, combined):
            return
        if _is_push_session_limit_error(combined) and attempt < max_attempts:
            print(
                f"Kaggle GPU session limit reached (attempt {attempt}/{max_attempts}); "
                f"retrying in {push_retry_seconds}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(push_retry_seconds)
            continue
        if _is_push_transient_http_error(combined) and attempt < max_attempts:
            max_backoff = min(300, max(60, push_retry_seconds * 4))
            delay = min(
                max_backoff,
                max(1, push_retry_seconds) * (2 ** min(attempt - 1, 4)),
            )
            print(
                f"Transient Kaggle HTTP error on push (attempt {attempt}/"
                f"{max_attempts}); retrying in {delay}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            continue
        raise RuntimeError(
            f"kaggle kernels push failed (exit {completed.returncode}): "
            f"{redact_text(combined)}"
        )


def write_kernel_metadata(
    *,
    staging_dir: Path,
    slug: str,
    title: str,
    code_file: Path,
    dataset_sources: list[str],
    timeout_seconds: int,
    machine_shape: str,
    push_retries: int = 30,
    push_retry_seconds: int = 30,
) -> None:
    run_cmd(["kaggle", "kernels", "init", "-p", str(staging_dir)])
    metadata_path = staging_dir / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    owner = str(metadata.get("id", slug)).split("/")[0]
    metadata["id"] = f"{owner}/{slug}"
    metadata["title"] = title
    metadata["code_file"] = str(code_file.resolve())
    metadata["language"] = "python"
    metadata["kernel_type"] = "script"
    metadata["is_private"] = True
    metadata["enable_gpu"] = True
    metadata["enable_tpu"] = False
    metadata["enable_internet"] = True
    metadata["dataset_sources"] = dataset_sources
    if machine_shape:
        metadata["machine_shape"] = machine_shape
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    push_kernel_with_retries(
        staging_dir,
        timeout_seconds=timeout_seconds,
        push_retries=push_retries,
        push_retry_seconds=push_retry_seconds,
    )


def download_kernel_log(slug: str, output_dir: Path) -> tuple[Path | None, str]:
    return _download_kernel_log(
        slug, output_dir, clean=True, runner=lambda cmd: run_cmd(cmd, check=False)
    )


def _sleep_before_poll(fetch_seconds: int, deadline: float | None) -> None:
    if deadline is None:
        time.sleep(fetch_seconds)
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return
    time.sleep(min(fetch_seconds, remaining))


def wait_for_kernel(
    slug: str,
    *,
    fetch_seconds: int,
    log_dir: Path,
    expected_nonce: str = "",
    stale_complete_grace_seconds: int = 90,
    timeout_seconds: int = 10800,
    max_poll_errors: int = 10,
) -> tuple[str, Path | None, str]:
    """Poll Kaggle status until terminal and return ``(status, log_path, parsed_log)``."""
    saw_active = False
    pushed_at = time.monotonic()
    deadline = pushed_at + max(1, int(timeout_seconds)) if timeout_seconds > 0 else None
    max_errors = max(1, int(max_poll_errors))
    consecutive_poll_errors = 0
    post_active_log_retries = 0
    max_post_active_log_retries = 3

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            print(
                f"Timed out waiting for Kaggle kernel {slug} after {timeout_seconds}s.",
                file=sys.stderr,
                flush=True,
            )
            return "timeout", None, ""

        completed = run_cmd(["kaggle", "kernels", "status", slug], check=False)
        if completed.returncode != 0:
            consecutive_poll_errors += 1
            err_detail = redact_text(
                (completed.stderr or completed.stdout or "").strip()
            )
            print(
                f"Transient kaggle status error ({consecutive_poll_errors}/"
                f"{max_errors}, exit {completed.returncode}): {err_detail}",
                file=sys.stderr,
                flush=True,
            )
            if consecutive_poll_errors >= max_errors:
                return "poll_error", None, ""
            _sleep_before_poll(fetch_seconds, deadline)
            continue

        consecutive_poll_errors = 0
        status = (completed.stdout or "").strip()
        print(status, flush=True)
        lowered = status.lower()
        if "queued" in lowered or "running" in lowered:
            saw_active = True
        terminal_state: str | None = None
        if "error" in lowered:
            terminal_state = "error"
        elif "cancel" in lowered:
            terminal_state = "cancel"
        elif "complete" in lowered:
            terminal_state = "complete"
        if terminal_state is not None:
            log_path, parsed = download_kernel_log(slug, log_dir)
            if (
                expected_nonce
                and f"SCGO_KAGGLE_RUN_NONCE={expected_nonce}" not in parsed
            ):
                elapsed = time.monotonic() - pushed_at
                if not saw_active and elapsed < stale_complete_grace_seconds:
                    print(
                        f"Kernel {slug} still shows prior run {terminal_state.upper()} "
                        f"({elapsed:.0f}s after push); waiting for new run to "
                        "transition...",
                        flush=True,
                    )
                    _sleep_before_poll(fetch_seconds, deadline)
                    continue
                if saw_active and post_active_log_retries < max_post_active_log_retries:
                    post_active_log_retries += 1
                    print(
                        f"Kernel {slug} reached {terminal_state.upper()} after running "
                        f"but log artifact lacks nonce (retry {post_active_log_retries}/"
                        f"{max_post_active_log_retries}); waiting for log flush...",
                        flush=True,
                    )
                    _sleep_before_poll(fetch_seconds, deadline)
                    continue
                return "stale_nonce", log_path, parsed
            return terminal_state, log_path, parsed
        _sleep_before_poll(fetch_seconds, deadline)


def verify_completed_log(parsed_log: str, *, expected_nonce: str) -> tuple[bool, str]:
    """Verify run nonce and zero exit code markers in a completed kernel log."""
    if expected_nonce:
        nonce_token = f"SCGO_KAGGLE_RUN_NONCE={expected_nonce}"
        if nonce_token not in parsed_log:
            return (
                False,
                f"Kaggle kernel log missing expected run nonce {nonce_token!r} "
                "(stale or wrong kernel run).",
            )
    if "SCGO_KAGGLE_RUNNER_EXIT=0" not in parsed_log:
        return (
            False,
            "Kaggle kernel log missing 'SCGO_KAGGLE_RUNNER_EXIT=0' marker.",
        )
    return True, ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slug", default="scgogpuci")
    parser.add_argument(
        "--slug-suffix",
        default="",
        help="Appended to --slug and --title (e.g. 'mace' -> scgogpuci-mace)",
    )
    parser.add_argument("--title", default="ScgoGpuCI")
    parser.add_argument("--code-file", default=".github/scripts/kaggle_gpu_runner.py")
    parser.add_argument("--dataset", action="append", default=["rlaplaza/scgocisrc"])
    parser.add_argument("--fetch-seconds", type=int, default=15)
    parser.add_argument("--timeout-seconds", type=int, default=10800)
    parser.add_argument("--log-dir", default="/tmp/kaggle-kernel-log")
    parser.add_argument(
        "--expected-nonce",
        default="",
        help="Run-specific nonce that must appear in the completed kernel log",
    )
    parser.add_argument("--push-retries", type=int, default=30)
    parser.add_argument("--push-retry-seconds", type=int, default=30)
    parser.add_argument(
        "--machine-shape",
        default="NvidiaTeslaT4",
        help="Kaggle GPU type (T4 required; P100 sm_60 is incompatible with cu126 torch)",
    )
    args = parser.parse_args()

    suffix = str(args.slug_suffix or "").strip().strip("-")
    slug = f"{args.slug}-{suffix}" if suffix else args.slug
    title = f"{args.title}-{suffix}" if suffix else args.title
    expected_nonce = str(args.expected_nonce or "").strip()

    code_file = Path(args.code_file)
    if not code_file.is_file():
        raise SystemExit(f"Kernel code file not found: {code_file}")

    staging = Path("/tmp/kaggle-kernel-push")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    staged_code = staging / code_file.name
    staged_code.write_text(code_file.read_text(encoding="utf-8"), encoding="utf-8")

    write_kernel_metadata(
        staging_dir=staging,
        slug=slug,
        title=title,
        code_file=staged_code,
        dataset_sources=args.dataset,
        timeout_seconds=args.timeout_seconds,
        machine_shape=args.machine_shape,
        push_retries=args.push_retries,
        push_retry_seconds=args.push_retry_seconds,
    )

    final_status, log_path, parsed_log = wait_for_kernel(
        slug,
        fetch_seconds=args.fetch_seconds,
        log_dir=Path(args.log_dir),
        expected_nonce=expected_nonce,
        timeout_seconds=args.timeout_seconds,
    )
    if log_path is not None:
        print(f"::group::Kaggle kernel log ({log_path.name})")
        print(redact_text(parsed_log))
        print("::endgroup::")
    else:
        print("No Kaggle kernel .log file found", file=sys.stderr)

    if final_status != "complete":
        print(
            f"Kaggle kernel {slug} ended with status={final_status!r}",
            file=sys.stderr,
        )
        return 1

    ok, reason = verify_completed_log(parsed_log, expected_nonce=expected_nonce)
    if not ok:
        print(reason, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
