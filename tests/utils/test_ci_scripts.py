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


@pytest.fixture(autouse=True)
def _scripts_on_sys_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(_SCRIPTS_DIR))


def _load_script_module(name: str, filename: str) -> ModuleType:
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

    # Empty expected_nonce still requires SCGO_KAGGLE_RUNNER_EXIT=0.
    ok_empty_missing, reason_empty_missing = krk.verify_completed_log(
        "some output without exit marker\n", expected_nonce=""
    )
    assert ok_empty_missing is False
    assert "SCGO_KAGGLE_RUNNER_EXIT=0" in reason_empty_missing

    ok_empty_pass, reason_empty_pass = krk.verify_completed_log(
        "tests passed\nSCGO_KAGGLE_RUNNER_EXIT=0\n", expected_nonce=""
    )
    assert ok_empty_pass is True and reason_empty_pass == ""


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
    assert (repo_root / "benchmark" / "__init__.py").is_file()


def test_kaggle_workflow_serializes_gpu_suites_and_waits_past_stale_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``kaggle-gpu.yml`` sets ``max-parallel: 1`` and ``wait_for_kernel`` ignores stale ERROR."""
    repo_root = Path(__file__).resolve().parents[2]
    kaggle_yml = (repo_root / ".github" / "workflows" / "kaggle-gpu.yml").read_text(
        encoding="utf-8"
    )
    assert "max-parallel: 1" in kaggle_yml

    krk: Any = _load_script_module("kaggle_run_kernel_wait", "kaggle_run_kernel.py")
    stale_log = tmp_path / "stale.log"
    stale_log.write_text("SCGO_KAGGLE_RUN_NONCE=old-run\n", encoding="utf-8")
    fresh_log = tmp_path / "fresh.log"
    fresh_log.write_text(
        "SCGO_KAGGLE_RUN_NONCE=new-run\nSCGO_KAGGLE_RUNNER_EXIT=0\n",
        encoding="utf-8",
    )

    statuses = iter(
        [
            subprocess.CompletedProcess(["kaggle"], 0, stdout="ERROR\n", stderr=""),
            subprocess.CompletedProcess(["kaggle"], 0, stdout="RUNNING\n", stderr=""),
            subprocess.CompletedProcess(["kaggle"], 0, stdout="COMPLETE\n", stderr=""),
        ]
    )
    logs = iter(
        [
            (stale_log, stale_log.read_text(encoding="utf-8")),
            (fresh_log, fresh_log.read_text(encoding="utf-8")),
        ]
    )
    sleeps: list[int] = []
    monkeypatch.setattr(krk, "run_cmd", lambda *_a, **_kw: next(statuses))
    monkeypatch.setattr(krk, "download_kernel_log", lambda *_a, **_kw: next(logs))
    monkeypatch.setattr(krk.time, "sleep", lambda s: sleeps.append(int(s)))

    status, log_path, parsed = krk.wait_for_kernel(
        "scgogpuci-mace",
        fetch_seconds=5,
        log_dir=tmp_path / "logs",
        expected_nonce="new-run",
        stale_complete_grace_seconds=90,
    )
    assert status == "complete"
    assert log_path == fresh_log
    assert "SCGO_KAGGLE_RUN_NONCE=new-run" in parsed
    assert sleeps == [5, 5]


def test_kaggle_wait_for_kernel_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``wait_for_kernel`` returns ``'timeout'`` when wall-clock deadline elapses."""
    krk: Any = _load_script_module("kaggle_run_kernel_timeout", "kaggle_run_kernel.py")
    clock = [100.0]

    def _fake_monotonic() -> float:
        return clock[0]

    def _fake_sleep(sec: float) -> None:
        clock[0] += float(sec)

    monkeypatch.setattr(krk.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(krk.time, "sleep", _fake_sleep)
    monkeypatch.setattr(
        krk,
        "run_cmd",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            ["kaggle"], 0, stdout="RUNNING\n", stderr=""
        ),
    )

    status, log_path, parsed = krk.wait_for_kernel(
        "scgogpuci-timeout",
        fetch_seconds=10,
        log_dir=tmp_path / "logs",
        timeout_seconds=15,
    )
    assert status == "timeout"
    assert log_path is None
    assert parsed == ""


def test_kaggle_wait_for_kernel_retries_transient_poll_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient non-zero status polls retry and recover, or fail with ``'poll_error'``."""
    krk: Any = _load_script_module("kaggle_run_kernel_poll_err", "kaggle_run_kernel.py")
    fresh_log = tmp_path / "ok.log"
    fresh_log.write_text(
        "SCGO_KAGGLE_RUN_NONCE=run-ok\nSCGO_KAGGLE_RUNNER_EXIT=0\n",
        encoding="utf-8",
    )

    responses = iter(
        [
            subprocess.CompletedProcess(["kaggle"], 1, stdout="", stderr="502"),
            subprocess.CompletedProcess(["kaggle"], 1, stdout="", stderr="503"),
            subprocess.CompletedProcess(["kaggle"], 0, stdout="COMPLETE\n", stderr=""),
        ]
    )
    sleeps: list[float] = []
    monkeypatch.setattr(krk, "run_cmd", lambda *_a, **_kw: next(responses))
    monkeypatch.setattr(
        krk,
        "download_kernel_log",
        lambda *_a, **_kw: (fresh_log, fresh_log.read_text(encoding="utf-8")),
    )
    monkeypatch.setattr(krk.time, "sleep", lambda s: sleeps.append(float(s)))

    status, log_path, _parsed = krk.wait_for_kernel(
        "scgogpuci-flaky",
        fetch_seconds=5,
        log_dir=tmp_path / "logs",
        expected_nonce="run-ok",
        max_poll_errors=3,
    )
    assert status == "complete"
    assert log_path == fresh_log
    assert len(sleeps) == 2

    monkeypatch.setattr(
        krk,
        "run_cmd",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            ["kaggle"], 1, stdout="", stderr="persistent 500"
        ),
    )
    status_err, log_err, parsed_err = krk.wait_for_kernel(
        "scgogpuci-broken",
        fetch_seconds=5,
        log_dir=tmp_path / "logs2",
        max_poll_errors=2,
    )
    assert status_err == "poll_error"
    assert log_err is None
    assert parsed_err == ""


@pytest.mark.parametrize("terminal_stdout", ["ERROR\n", "CANCEL_ACKNOWLEDGED\n"])
def test_kaggle_wait_for_kernel_stale_error_or_cancel_returns_stale_nonce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_stdout: str
) -> None:
    """Stale ERROR/CANCEL past the grace window returns ``'stale_nonce'``."""
    krk: Any = _load_script_module(
        "kaggle_run_kernel_stale_err", "kaggle_run_kernel.py"
    )
    stale_log = tmp_path / "stale.log"
    stale_log.write_text("SCGO_KAGGLE_RUN_NONCE=old-run\n", encoding="utf-8")

    # First monotonic() records pushed_at=0.0; subsequent calls are past grace window.
    ticks = iter([0.0, 10.0, 120.0])
    monkeypatch.setattr(krk.time, "monotonic", lambda: next(ticks, 120.0))
    monkeypatch.setattr(krk.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        krk,
        "run_cmd",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            ["kaggle"], 0, stdout=terminal_stdout, stderr=""
        ),
    )
    monkeypatch.setattr(
        krk,
        "download_kernel_log",
        lambda *_a, **_kw: (stale_log, stale_log.read_text(encoding="utf-8")),
    )

    status, log_path, _parsed = krk.wait_for_kernel(
        "scgogpuci-stale",
        fetch_seconds=5,
        log_dir=tmp_path / "logs",
        expected_nonce="new-run",
        stale_complete_grace_seconds=90,
        timeout_seconds=600,
    )
    assert status == "stale_nonce"
    assert log_path == stale_log


def _make_fake_modal_module() -> ModuleType:
    """Stub ``modal`` so ``modal_gpu_ci.py`` can be imported without Modal installed."""
    fake_modal = ModuleType("modal")

    class _ChainStub:
        def __getattr__(self, _name: str) -> Any:
            return lambda *_a, **_k: self

    class _AppStub:
        def __init__(self, _name: str) -> None:
            pass

        def __getattr__(self, _name: str) -> Any:
            return lambda *_a, **_k: lambda fn: fn

    fake_modal.__dict__.update({"Image": _ChainStub(), "App": _AppStub})
    return fake_modal


def test_kaggle_and_modal_oom_line_detection_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kaggle and Modal GPU runners share identical ``_is_unexpected_oom_line`` logic."""
    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module())
    kaggle_mod: Any = _load_script_module(
        "kaggle_gpu_runner_oom_parity", "kaggle_gpu_runner.template.py"
    )
    modal_mod: Any = _load_script_module("modal_gpu_ci_oom_parity", "modal_gpu_ci.py")

    cases = [
        ("CUDA out of memory. Tried to allocate 2.00 GiB", True),
        ("torch.cuda.OutOfMemoryError: failed", True),
        ("ValueError: batch metric exceeded max_metric limit", True),
        ("ERROR: _run_with_max_metric_retry succeeded", False),
        ("Hit CUDA OOM during NEB batch", True),
        ("Retry still OOM after halving batch", True),
        ("Parallel NEB band unusable: batched force evaluation failed", True),
        ("Parallel NEB band unusable: neb not processed", True),
        ("Parallel NEB band unusable: non-finite forces encountered", False),
        ("CUDA out of memory (scgo-simulated-failure)", False),
        ("Memory Estimation probe completed cleanly", False),
    ]
    for line, expected in cases:
        k_val = kaggle_mod._is_unexpected_oom_line(line)
        m_val = modal_mod._is_unexpected_oom_line(line)
        assert k_val is expected, f"kaggle mismatch for {line!r}"
        assert m_val is expected, f"modal mismatch for {line!r}"
        assert k_val is m_val


def test_kaggle_and_modal_torch_dep_filtering_parity() -> None:
    """Both CI installers strip all ``torch`` specs while keeping ``torch-sim-atomistic``."""
    kaggle_mod: Any = _load_script_module(
        "kaggle_gpu_runner_deps_parity", "kaggle_gpu_runner.template.py"
    )
    modal_deps: Any = _load_script_module(
        "modal_install_deps_parity", "modal_install_deps.py"
    )

    sample_deps = [
        "ase>=3.30.0",
        "torch>=2.8.0,<2.16",
        "torch==2.12.0",
        "torch~=2.12",
        "torch[cuda]>=2.12.0",
        "TORCH!=2.7.0",
        "torch-sim-atomistic[mace]==0.7.0",
        "mace-torch==0.3.17",
        "ruff==0.14.0",
        "mypy>=1.15",
        "pytest>=7.0.0",
    ]
    expected = [
        "ase>=3.30.0",
        "torch-sim-atomistic[mace]==0.7.0",
        "mace-torch==0.3.17",
        "pytest>=7.0.0",
    ]
    assert kaggle_mod._filter_install_deps(sample_deps) == expected
    assert modal_deps._filter_install_deps(sample_deps) == expected


def test_kaggle_conda_exe_resolves_bare_name_via_which(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_conda_exe`` rejects bare ``CONDA_EXE=conda`` when ``conda`` is not on PATH."""
    kaggle_mod: Any = _load_script_module(
        "kaggle_gpu_runner_conda_test", "kaggle_gpu_runner.template.py"
    )
    monkeypatch.setenv("CONDA_EXE", "conda")
    monkeypatch.setattr(kaggle_mod.os.path, "isfile", lambda _p: False)
    monkeypatch.setattr(kaggle_mod.shutil, "which", lambda _cmd: None)
    assert kaggle_mod._conda_exe() is None

    monkeypatch.setattr(kaggle_mod.shutil, "which", lambda _cmd: "/usr/bin/conda")
    assert kaggle_mod._conda_exe() == "/usr/bin/conda"


def test_kaggle_log_common_download_kernel_log_parses_and_redacts(
    tmp_path: Path,
) -> None:
    """``download_kernel_log`` finds nested ``.log`` files, parses NDJSON, and redacts tokens."""
    klc: Any = _load_script_module("kaggle_log_common_dl", "kaggle_log_common.py")

    def _fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        out_dir = Path(cmd[-1])
        nested = out_dir / "nested"
        nested.mkdir(parents=True, exist_ok=True)
        (nested / "kernel.log").write_text(
            '[{"data": "token=KGAT_secret999\\nSCGO_KAGGLE_RUNNER_EXIT=0\\n"}]',
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    log_path, parsed = klc.download_kernel_log(
        "owner/slug", tmp_path / "logs", runner=_fake_runner
    )
    assert log_path is not None and log_path.name == "kernel.log"
    assert "KGAT_secret999" not in parsed
    assert "***" in parsed
    assert "SCGO_KAGGLE_RUNNER_EXIT=0" in parsed
