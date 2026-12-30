#!/usr/bin/env python3
"""Push a Kaggle GPU kernel, wait for completion, and report parsed logs."""

from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_REDACT_PATTERNS = (
    re.compile(r"KGAT_[A-Za-z0-9_-]+"),
    re.compile(r"hf_[A-Za-z0-9_-]+"),
    re.compile(r'(?i)"key"\s*:\s*"[^"]+"'),
    re.compile(
        r"(?i)(api[_-]?token|access[_-]?token|kaggle[_-]?key|hf[_-]?token|"
        r"hugging[_-]?face(?:[_-]?hub)?[_-]?token)\s*[:=]\s*\S+"
    ),
)

_TRANSIENT_HTTP_RE = re.compile(
    r"\b(?:http\s*(?:error\s*)?(?:429|500|502|503|504)|"
    r"(?:429|500|502|503|504)\s+(?:too many requests|internal server error|"
    r"bad gateway|service unavailable|gateway timeout|client error|server error)|"
    r"too many requests|bad gateway|service unavailable|gateway timeout|"
    r"internal server error)\b",
    re.IGNORECASE,
)

_ACTIVE_STATUS_MARKERS = ("queued", "running", "pending")
_STATUS_TOKEN_RE = re.compile(
    r"""(?:kernelworkerstatus\.|has\s+status\s*["']?|status\s*[:=]\s*["']?)([a-z0-9_.-]+)""",
    re.IGNORECASE,
)
_STALE_COMPLETE_SECONDS = 300
_MAX_CONSECUTIVE_POLL_FAILURES = 10
_DEFAULT_FETCH_SECONDS = 15
_DEFAULT_WAIT_TIMEOUT_SECONDS = 10800


def redact_text(text: str) -> str:
    redacted = text
    for pattern in _REDACT_PATTERNS:
        redacted = pattern.sub("***", redacted)
    return redacted


def is_transient_http_error(text: str) -> bool:
    """True when CLI output looks like a transient Kaggle HTTP 429/5xx error."""
    return bool(_TRANSIENT_HTTP_RE.search(text))


def parse_kaggle_log(text: str) -> str:
    text = text.strip()
    if not text:
        return text

    entries: list[dict[str, Any]] = []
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
            while idx < len(text) and text[idx] in "[, \n\r\t]":
                idx += 1
            if idx >= len(text):
                break
            try:
                obj, end = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                next_obj = text.find("{", idx + 1)
                if next_obj < 0:
                    break
                idx = next_obj
                continue
            if isinstance(obj, dict):
                entries.append(obj)
            idx = end

    if not entries:
        return text

    chunks = [data for entry in entries if isinstance(data := entry.get("data"), str)]
    return "".join(chunks) if chunks else text


def run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run *cmd*, print redacted stdout/stderr, and optionally raise on failure."""
    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    for text, stream in (
        (completed.stdout, sys.stdout),
        (completed.stderr, sys.stderr),
    ):
        if text:
            print(
                redact_text(text),
                end="" if text.endswith("\n") else "\n",
                file=stream,
                flush=True,
            )
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode,
            cmd,
            output=redact_text(completed.stdout or ""),
            stderr=redact_text(completed.stderr or ""),
        )
    return completed


def log_accelerator_quota() -> None:
    """Best-effort print of Kaggle GPU/TPU weekly quota (``kaggle quota``)."""
    completed = run_cmd(["kaggle", "quota"], check=False)
    if completed.returncode != 0:
        print(
            "Warning: unable to query Kaggle accelerator quota",
            file=sys.stderr,
            flush=True,
        )


def _is_gpu_session_limit(text: str) -> bool:
    lowered = text.lower()
    return "maximum batch gpu session" in lowered or "gpu session count" in lowered


def _is_push_failure(returncode: int, output: str) -> bool:
    """True when ``kaggle kernels push`` failed (including exit-0 CLI errors)."""
    if returncode != 0:
        return True
    lowered = output.lower()
    if "kernel push error" in lowered or "error:" in lowered:
        return True
    return "successfully pushed" not in lowered


def write_kernel_metadata(
    *,
    staging_dir: Path,
    owner: str,
    slug: str,
    title: str,
    code_file: Path,
    dataset_sources: list[str],
    machine_shape: str,
) -> str:
    """Initialize and write ``kernel-metadata.json``; return resolved ``owner/slug``."""
    run_cmd(["kaggle", "kernels", "init", "-p", str(staging_dir)])
    metadata_path = staging_dir / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if "/" in slug:
        resolved_id = slug
    else:
        raw_id = str(metadata.get("id", ""))
        inferred = raw_id.split("/", 1)[0].strip() if "/" in raw_id else ""
        resolved_owner = owner.strip() or (
            inferred
            if inferred and "INSERT_" not in inferred and "YOUR_" not in inferred
            else ""
        )
        if not resolved_owner:
            raise SystemExit(
                f"Cannot infer Kaggle kernel owner from initialized metadata "
                f"id={raw_id!r}; pass --owner or an explicit 'owner/slug' via --slug."
            )
        resolved_id = f"{resolved_owner}/{slug}"
    metadata.update(
        {
            "id": resolved_id,
            "title": title,
            "code_file": str(code_file.resolve()),
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": dataset_sources,
        }
    )
    if machine_shape:
        metadata["machine_shape"] = machine_shape
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return resolved_id


def push_kernel(
    staging_dir: Path,
    *,
    timeout_seconds: int,
    push_retries: int = 25,
    push_retry_seconds: int = 120,
) -> None:
    """Push a staged Kaggle kernel with retries on GPU session limits and HTTP 429/5xx."""
    push_cmd = ["kaggle", "kernels", "push", "-p", str(staging_dir)]
    if timeout_seconds > 0:
        push_cmd.extend(["--timeout", str(timeout_seconds)])

    attempts = max(int(push_retries), 1)
    retry_wait = max(int(push_retry_seconds), 1)
    for attempt in range(1, attempts + 1):
        completed = run_cmd(push_cmd, check=False)
        combined = f"{completed.stdout or ''}\n{completed.stderr or ''}"
        hit_limit = _is_gpu_session_limit(combined)
        if not hit_limit and not _is_push_failure(completed.returncode, combined):
            return
        if hit_limit and attempt < attempts:
            print(
                f"GPU session limit hit (attempt {attempt}/{attempts}); "
                f"retrying in {retry_wait}s",
                flush=True,
            )
            time.sleep(retry_wait)
            continue
        if hit_limit:
            raise SystemExit(
                f"Kaggle GPU session limit still hit after {attempts} attempts"
            )
        if is_transient_http_error(combined) and attempt < attempts:
            max_backoff = min(300, max(60, retry_wait * 4))
            delay = min(max_backoff, retry_wait * (2 ** min(attempt - 1, 4)))
            print(
                f"Transient Kaggle HTTP error on push (attempt {attempt}/{attempts}); "
                f"retrying in {delay}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            continue
        raise subprocess.CalledProcessError(
            completed.returncode or 1,
            push_cmd,
            output=redact_text(completed.stdout or ""),
            stderr=redact_text(completed.stderr or ""),
        )


def _extract_status_text(status: str) -> str:
    lowered = status.lower()
    match = _STATUS_TOKEN_RE.search(lowered)
    return match.group(1) if match is not None else lowered


def _classify_terminal_status(state_text: str) -> str | None:
    if "error" in state_text or "fail" in state_text:
        return "error"
    if "cancel" in state_text:
        return "cancel"
    if "complete" in state_text:
        return "complete"
    return None


def advance_kernel_wait(
    status: str,
    *,
    saw_active: bool,
    stale_elapsed: int,
    fetch_seconds: int,
    stale_complete_seconds: int = _STALE_COMPLETE_SECONDS,
) -> tuple[str | None, bool, int]:
    """Advance one status poll and return ``(terminal, saw_active, stale_elapsed)``."""
    state_text = _extract_status_text(status)
    if any(marker in state_text for marker in _ACTIVE_STATUS_MARKERS):
        return None, True, 0
    terminal = _classify_terminal_status(state_text)
    if terminal is None:
        return None, saw_active, stale_elapsed
    if saw_active:
        return terminal, True, 0
    stale_elapsed += max(fetch_seconds, 1)
    if stale_elapsed >= stale_complete_seconds:
        return "stale", False, stale_elapsed
    return None, False, stale_elapsed


def download_kernel_logs(
    slug: str, output_dir: Path
) -> tuple[list[tuple[Path, str]], str]:
    """Download kernel outputs into *output_dir* and return ``([(path, parsed)], joined)``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.rglob("*.log"):
        old.unlink(missing_ok=True)
    run_cmd(["kaggle", "kernels", "output", slug, "-p", str(output_dir)], check=False)
    logs: list[tuple[Path, str]] = []
    for log_path in sorted(output_dir.rglob("*.log")):
        parsed = parse_kaggle_log(
            log_path.read_text(encoding="utf-8", errors="replace")
        )
        logs.append((log_path, parsed))
    return logs, "\n".join(parsed for _, parsed in logs)


def dump_kernel_logs(logs: list[tuple[Path, str]]) -> None:
    """Print redacted kernel logs inside GitHub Actions collapsible groups."""
    for log_path, parsed in logs:
        print(f"::group::Kaggle kernel log ({log_path.name})")
        print(redact_text(parsed))
        print("::endgroup::")


def _sleep_until(seconds: float, deadline: float | None) -> None:
    if deadline is None:
        time.sleep(seconds)
        return
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(min(seconds, remaining))


def wait_for_kernel(
    slug: str,
    *,
    fetch_seconds: int,
    log_dir: Path,
    expected_stamp: str = "",
    stamp_prefix: str = "KAGGLE_CI",
    timeout_seconds: int = _DEFAULT_WAIT_TIMEOUT_SECONDS,
    max_poll_failures: int = _MAX_CONSECUTIVE_POLL_FAILURES,
    stale_complete_seconds: int = _STALE_COMPLETE_SECONDS,
    max_post_active_log_retries: int = 3,
) -> tuple[str, bool, list[tuple[Path, str]], str]:
    """Poll Kaggle until terminal and return ``(status, saw_active, logs, parsed)``."""
    saw_active = False
    stale_elapsed = 0
    poll_failures = 0
    last_status = ""
    sleep_s = max(int(fetch_seconds), 1)
    deadline = (
        time.monotonic() + float(timeout_seconds) if timeout_seconds > 0 else None
    )
    prefix = stamp_prefix.strip()
    stamp_marker = f"{prefix}_RUN_STAMP={expected_stamp}" if expected_stamp else ""
    exit_marker = f"{prefix}_EXIT_CODE=0" if expected_stamp else ""

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            note = f" (last status: {last_status})" if last_status else ""
            print(
                f"Kaggle kernel wait timed out after {timeout_seconds}s{note}.",
                file=sys.stderr,
                flush=True,
            )
            return "timeout", saw_active, [], ""

        completed = run_cmd(["kaggle", "kernels", "status", slug], check=False)
        status = (completed.stdout or "").strip() or (completed.stderr or "").strip()
        if completed.returncode != 0 or is_transient_http_error(status):
            poll_failures += 1
            print(
                f"Transient status poll failure ({poll_failures}/{max_poll_failures}, "
                f"rc={completed.returncode})",
                file=sys.stderr,
                flush=True,
            )
            if poll_failures >= max_poll_failures:
                return "error", saw_active, [], ""
            _sleep_until(float(sleep_s), deadline)
            continue

        poll_failures = 0
        if status:
            last_status = status

        terminal_now = _classify_terminal_status(_extract_status_text(status))
        if not saw_active and terminal_now is not None and stamp_marker:
            # Fast-finishing or fast-failing fresh kernel: accept immediately if
            # the log already carries our run stamp instead of waiting as stale.
            logs, parsed = download_kernel_logs(slug, log_dir)
            if stamp_marker in parsed:
                return terminal_now, True, logs, parsed

        decision, saw_active, stale_elapsed = advance_kernel_wait(
            status,
            saw_active=saw_active,
            stale_elapsed=stale_elapsed,
            fetch_seconds=sleep_s,
            stale_complete_seconds=stale_complete_seconds,
        )
        if decision == "stale":
            print(
                "Kernel never left previous terminal status after push; "
                "refusing the previous log.",
                file=sys.stderr,
                flush=True,
            )
            return "stale", False, [], ""
        if decision is not None:
            logs, parsed = download_kernel_logs(slug, log_dir)
            if decision == "complete" and stamp_marker:
                for retry in range(1, max_post_active_log_retries + 1):
                    if stamp_marker in parsed and exit_marker in parsed:
                        break
                    print(
                        f"Kernel reached COMPLETE but log artifact is not yet flushed "
                        f"(retry {retry}/{max_post_active_log_retries}); waiting...",
                        flush=True,
                    )
                    _sleep_until(float(min(sleep_s, 10)), deadline)
                    logs, parsed = download_kernel_logs(slug, log_dir)
            return decision, True, logs, parsed
        if not saw_active and stale_elapsed > 0:
            print(
                "Kernel status is still terminal from a previous run; "
                "waiting for the new push to start.",
                flush=True,
            )
        _sleep_until(float(sleep_s), deadline)


class _SignalCancelError(BaseException):
    """Raised internally when SIGINT/SIGTERM interrupts kernel waiting."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"interrupted by signal {signum}")
        self.signum = signum


def cancel_kaggle_kernel(slug: str, *, reason: str) -> bool:
    """Release a queued or running batch GPU slot by deleting the ephemeral CI kernel."""
    print(
        f"Cancelling/deleting Kaggle kernel {slug!r} ({reason})...",
        file=sys.stderr,
        flush=True,
    )
    try:
        completed = run_cmd(["kaggle", "kernels", "delete", slug, "--yes"], check=False)
    except OSError as exc:
        print(
            f"Failed to invoke kaggle kernels delete for {slug!r}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return False
    if completed.returncode != 0:
        print(
            f"Warning: kaggle kernels delete {slug!r} exited with code "
            f"{completed.returncode}",
            file=sys.stderr,
            flush=True,
        )
        return False
    return True


def _clear_active_kernel_file(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default="")
    parser.add_argument("--slug", required=True)
    parser.add_argument(
        "--slug-suffix",
        default="",
        help="Appended to --slug and --title (optional suite/run label)",
    )
    parser.add_argument("--title", required=True)
    parser.add_argument("--code-file", default=".github/scripts/kaggle_gpu_runner.py")
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--fetch-seconds", type=int, default=_DEFAULT_FETCH_SECONDS)
    parser.add_argument(
        "--timeout-seconds", type=int, default=_DEFAULT_WAIT_TIMEOUT_SECONDS
    )
    parser.add_argument("--push-retries", type=int, default=25)
    parser.add_argument("--push-retry-seconds", type=int, default=120)
    parser.add_argument("--expected-stamp", default="")
    parser.add_argument("--stamp-prefix", default="KAGGLE_CI")
    parser.add_argument("--log-dir", default="/tmp/kaggle-kernel-log")
    parser.add_argument(
        "--machine-shape",
        default="NvidiaTeslaT4",
        help="Kaggle GPU type (T4 required; P100 sm_60 is incompatible with current torch)",
    )
    parser.add_argument(
        "--active-kernel-file",
        default="",
        help="Optional path storing the active Kaggle kernel id for CI fallback cleanup.",
    )
    parser.add_argument(
        "--cleanup-after-run",
        action="store_true",
        help="Delete the ephemeral CI kernel after logs are downloaded.",
    )
    parser.add_argument(
        "--cancel-on-timeout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete the CI kernel on timeout or interruption to release the GPU slot.",
    )
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()

    suffix = str(args.slug_suffix or "").strip().strip("-")
    slug = f"{args.slug}-{suffix}" if suffix else args.slug
    title = f"{args.title}-{suffix}" if suffix else args.title
    active_file = (
        Path(args.active_kernel_file) if str(args.active_kernel_file).strip() else None
    )

    code_file = Path(args.code_file)
    if not code_file.is_file():
        raise SystemExit(f"Kernel code file not found: {code_file}")

    log_accelerator_quota()

    datasets = list(dict.fromkeys(args.dataset))
    with tempfile.TemporaryDirectory(prefix="kaggle-kernel-push-") as staging_tmp:
        staging = Path(staging_tmp)
        staged_code = staging / code_file.name
        staged_code.write_text(code_file.read_text(encoding="utf-8"), encoding="utf-8")

        resolved_id = write_kernel_metadata(
            staging_dir=staging,
            owner=args.owner,
            slug=slug,
            title=title,
            code_file=staged_code,
            dataset_sources=datasets,
            machine_shape=args.machine_shape,
        )
        push_kernel(
            staging,
            timeout_seconds=args.timeout_seconds,
            push_retries=args.push_retries,
            push_retry_seconds=args.push_retry_seconds,
        )

    if active_file is not None:
        active_file.parent.mkdir(parents=True, exist_ok=True)
        active_file.write_text(f"{resolved_id}\n", encoding="utf-8")

    prev_handlers: dict[signal.Signals, Any] = {}

    def _on_signal(signum: int, _frame: Any) -> None:
        raise _SignalCancelError(signum)

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)

    final_status = "error"
    saw_active = False
    logs: list[tuple[Path, str]] = []
    parsed_log = ""
    interrupted_sig: int | None = None
    log_dir = Path(args.log_dir)
    try:
        final_status, saw_active, logs, parsed_log = wait_for_kernel(
            resolved_id,
            fetch_seconds=args.fetch_seconds,
            log_dir=log_dir,
            expected_stamp=args.expected_stamp,
            stamp_prefix=args.stamp_prefix,
            timeout_seconds=args.timeout_seconds,
        )
    except _SignalCancelError as exc:
        interrupted_sig = exc.signum
        final_status = "signal"
    finally:
        for restore_sig, handler in prev_handlers.items():
            signal.signal(restore_sig, handler)

    if interrupted_sig is not None:
        if args.cancel_on_timeout and cancel_kaggle_kernel(
            resolved_id, reason=f"signal {interrupted_sig}"
        ):
            _clear_active_kernel_file(active_file)
        return 128 + interrupted_sig

    if final_status != "stale" and saw_active:
        if not logs:
            logs, parsed_log = download_kernel_logs(resolved_id, log_dir)
        if logs:
            dump_kernel_logs(logs)
        else:
            print("No Kaggle kernel .log file found", file=sys.stderr)

    should_cancel = args.cancel_on_timeout and (
        final_status == "timeout" or (final_status == "error" and saw_active)
    )
    if should_cancel:
        if cancel_kaggle_kernel(resolved_id, reason=final_status):
            _clear_active_kernel_file(active_file)
    elif args.cleanup_after_run and final_status != "stale":
        if cancel_kaggle_kernel(resolved_id, reason=f"post-{final_status} cleanup"):
            _clear_active_kernel_file(active_file)
    else:
        _clear_active_kernel_file(active_file)

    if final_status != "complete" or not logs:
        return 1
    if args.expected_stamp:
        prefix = str(args.stamp_prefix).strip()
        for marker in (
            f"{prefix}_RUN_STAMP={args.expected_stamp}",
            f"{prefix}_EXIT_CODE=0",
        ):
            if marker not in parsed_log:
                print(
                    f"Kaggle kernel log missing {marker!r}",
                    file=sys.stderr,
                )
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
