"""Unit tests for Kaggle and Modal CI helper scripts in ``.github/scripts``."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / ".github" / "scripts"


def _load_script_module(name: str, filename: str) -> ModuleType:
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kaggle_push_detects_exit_zero_cli_error_and_retries_session_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``push_kernel_with_retries`` catches exit-0 ``Kernel push error`` stdout and retries GPU limit."""
    krk: Any = _load_script_module("kaggle_run_kernel_test", "kaggle_run_kernel.py")

    assert krk._is_push_failure(0, "Kernel push error: invalid slug") is True
    assert krk._is_push_failure(0, "Error: unauthorized") is True
    assert krk._is_push_failure(0, "Unexpected blank output") is True
    assert (
        krk._is_push_failure(0, "Kernel version 7 successfully pushed. Please check")
        is False
    )

    responses = iter(
        [
            subprocess.CompletedProcess(
                ["kaggle"],
                0,
                stdout="Kernel push error: Maximum batch GPU session count of 2 reached\n",
                stderr="",
            ),
            subprocess.CompletedProcess(
                ["kaggle"],
                0,
                stdout="Kernel version 8 successfully pushed.\n",
                stderr="",
            ),
        ]
    )
    sleeps: list[int] = []
    monkeypatch.setattr(krk, "run_cmd", lambda *_a, **_kw: next(responses))
    monkeypatch.setattr(krk.time, "sleep", lambda s: sleeps.append(int(s)))

    krk.push_kernel_with_retries(
        tmp_path,
        timeout_seconds=60,
        push_retries=3,
        push_retry_seconds=5,
    )
    assert sleeps == [5]


def test_kaggle_push_raises_immediately_on_permanent_exit_zero_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-session-limit exit-0 push errors fail immediately without sleeping."""
    krk: Any = _load_script_module("kaggle_run_kernel_perm", "kaggle_run_kernel.py")

    monkeypatch.setattr(
        krk,
        "run_cmd",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            ["kaggle"],
            0,
            stdout="Kernel push error: Dataset rlaplaza/missing not found (KGAT_secret123)\n",
            stderr="",
        ),
    )
    monkeypatch.setattr(
        krk.time,
        "sleep",
        lambda _s: (_ for _ in ()).throw(AssertionError("must not sleep")),
    )

    with pytest.raises(RuntimeError, match="kaggle kernels push failed") as exc_info:
        krk.push_kernel_with_retries(
            tmp_path,
            timeout_seconds=60,
            push_retries=4,
            push_retry_seconds=10,
        )
    assert "KGAT_secret123" not in str(exc_info.value)
    assert "***" in str(exc_info.value)


def test_kaggle_log_redacts_tokens_and_verifies_nonce_and_exit_code() -> None:
    """``redact_text``, ``parse_kaggle_log``, and ``verify_completed_log`` enforce nonce + exit=0."""
    klc: Any = _load_script_module("kaggle_log_common_test", "kaggle_log_common.py")
    krk: Any = _load_script_module("kaggle_run_kernel_verify", "kaggle_run_kernel.py")

    raw_secret = (
        "token KGAT_abcDEF_123 and hf_0123456789abcdef012345 and kaggle_key=mysecret"
    )
    redacted = klc.redact_text(raw_secret)
    assert "KGAT_" not in redacted
    assert "hf_012345" not in redacted
    assert "mysecret" not in redacted

    stream = (
        '[{"data": "SCGO_KAGGLE_RUN_NONCE=run-99-1\\n"}, '
        '{"data": "SCGO_KAGGLE_RUNNER_EXIT=0\\n"}]'
    )
    parsed = klc.parse_kaggle_log(stream)
    ok, reason = krk.verify_completed_log(parsed, expected_nonce="run-99-1")
    assert ok is True and reason == ""

    ok_wrong, reason_wrong = krk.verify_completed_log(parsed, expected_nonce="run-99-2")
    assert ok_wrong is False
    assert "missing expected run nonce" in reason_wrong

    bad_exit = klc.parse_kaggle_log('[{"data": "SCGO_KAGGLE_RUN_NONCE=run-99-1\\n"}]')
    ok_exit, reason_exit = krk.verify_completed_log(bad_exit, expected_nonce="run-99-1")
    assert ok_exit is False
    assert "SCGO_KAGGLE_RUNNER_EXIT=0" in reason_exit


def test_kaggle_runner_template_validates_nonce_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runner template validates rendered ``EXPECTED_RUN_NONCE`` against strict regex."""
    runner_mod: Any = _load_script_module(
        "kaggle_gpu_runner_template_test", "kaggle_gpu_runner.template.py"
    )
    # Unrendered placeholder returns ""
    assert runner_mod._effective_expected_nonce() == ""

    monkeypatch.setattr(runner_mod, "EXPECTED_RUN_NONCE", "12345-1-7c2ae5f")
    assert runner_mod._effective_expected_nonce() == "12345-1-7c2ae5f"

    monkeypatch.setattr(runner_mod, "EXPECTED_RUN_NONCE", "bad nonce; rm -rf /")
    with pytest.raises(ValueError, match="Invalid EXPECTED_RUN_NONCE"):
        runner_mod._effective_expected_nonce()


def test_python_312_313_314_packaging_and_workflow_contract() -> None:
    """``pyproject.toml``, ``ci.yml``, and ``publish-pypi.yml`` cover Python 3.12, 3.13, and 3.14."""
    repo_root = Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads(
        (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    )
    project = pyproject["project"]

    assert project["requires-python"] == ">=3.12"
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert pyproject["tool"]["setuptools"]["packages"]["find"]["include"] == ["scgo*"]

    classifiers = set(project["classifiers"])
    for py_ver in ("3.12", "3.13", "3.14"):
        assert f"Programming Language :: Python :: {py_ver}" in classifiers
    assert not any(c.startswith("License ::") for c in classifiers)

    ci_yml = (repo_root / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    publish_yml = (repo_root / ".github" / "workflows" / "publish-pypi.yml").read_text(
        encoding="utf-8"
    )
    for py_ver in ("3.12", "3.13", "3.14"):
        assert f'"{py_ver}"' in ci_yml
        assert f'"{py_ver}"' in publish_yml
