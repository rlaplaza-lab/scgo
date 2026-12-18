#!/usr/bin/env python3
"""Push a Kaggle GPU kernel, wait for completion, and verify run-specific logs."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from kaggle_log_common import parse_kaggle_log, redact_text


def run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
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


def _is_push_session_limit_error(output: str) -> bool:
    return "maximum batch gpu session count" in output.lower()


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
    push_retries: int = 8,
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
    push_retries: int = 8,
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


def download_kernel_log(slug: str, output_dir: Path) -> Path | None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(["kaggle", "kernels", "output", slug, "-p", str(output_dir)], check=False)
    log_files = sorted(output_dir.glob("*.log"))
    if not log_files:
        log_files = sorted(output_dir.rglob("*.log"))
    return log_files[0] if log_files else None


def wait_for_kernel(
    slug: str,
    *,
    fetch_seconds: int,
    log_dir: Path,
    expected_nonce: str = "",
    stale_complete_grace_seconds: int = 90,
) -> tuple[str, Path | None, str]:
    """Poll Kaggle status until terminal and return ``(status, log_path, parsed_log)``."""
    saw_active = False
    pushed_at = time.monotonic()
    while True:
        completed = run_cmd(["kaggle", "kernels", "status", slug], check=False)
        status = (completed.stdout or completed.stderr or "").strip()
        print(status, flush=True)
        lowered = status.lower()
        if "queued" in lowered or "running" in lowered:
            saw_active = True
        if "error" in lowered:
            log_path = download_kernel_log(slug, log_dir)
            parsed = (
                parse_kaggle_log(log_path.read_text(encoding="utf-8", errors="replace"))
                if log_path is not None
                else ""
            )
            return "error", log_path, parsed
        if "cancel" in lowered:
            log_path = download_kernel_log(slug, log_dir)
            parsed = (
                parse_kaggle_log(log_path.read_text(encoding="utf-8", errors="replace"))
                if log_path is not None
                else ""
            )
            return "cancel", log_path, parsed
        if "complete" in lowered:
            log_path = download_kernel_log(slug, log_dir)
            parsed = (
                parse_kaggle_log(log_path.read_text(encoding="utf-8", errors="replace"))
                if log_path is not None
                else ""
            )
            if (
                expected_nonce
                and f"SCGO_KAGGLE_RUN_NONCE={expected_nonce}" not in parsed
            ):
                elapsed = time.monotonic() - pushed_at
                if not saw_active and elapsed < stale_complete_grace_seconds:
                    print(
                        f"Kernel {slug} still shows prior run COMPLETE ({elapsed:.0f}s "
                        "after push); waiting for new run to transition...",
                        flush=True,
                    )
                    time.sleep(fetch_seconds)
                    continue
                return "stale_nonce", log_path, parsed
            return "complete", log_path, parsed
        time.sleep(fetch_seconds)


def verify_completed_log(parsed_log: str, *, expected_nonce: str) -> tuple[bool, str]:
    """Verify run nonce and zero exit code markers in a completed kernel log."""
    if not expected_nonce:
        return True, ""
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
    parser.add_argument("--push-retries", type=int, default=8)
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
