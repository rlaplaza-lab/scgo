"""Contract and unit tests for packaging and GPU CI helper scripts."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / ".github" / "scripts"


_LOADED_SCRIPTS: dict[str, Any] = {}


def _load_script_module(name: str, filename: str) -> Any:
    _ = name
    if filename not in _LOADED_SCRIPTS:
        spec = importlib.util.spec_from_file_location(
            f"scgo_ci_script_{Path(filename).stem}", _SCRIPTS_DIR / filename
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _LOADED_SCRIPTS[filename] = mod
    return _LOADED_SCRIPTS[filename]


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


# ---------------------------------------------------------------------------
# Packaging & workflow contracts
# ---------------------------------------------------------------------------


def test_python_312_313_314_packaging_and_workflow_contract() -> None:
    """``pyproject.toml``, workflows, package layout, changelog, and install docs stay aligned."""
    pyproject = tomllib.loads(
        (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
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

    ci_yml = (_REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    publish_yml = (_REPO_ROOT / ".github" / "workflows" / "publish-pypi.yml").read_text(
        encoding="utf-8"
    )
    for py_ver in ("3.12", "3.13", "3.14"):
        assert f'"{py_ver}"' in ci_yml
        assert f'"{py_ver}"' in publish_yml
    assert (".github/scripts" in ci_yml) and (
        ".github/scripts" in pyproject["tool"]["vulture"]["paths"]
    )
    assert (_REPO_ROOT / "benchmark" / "__init__.py").is_file()

    # Every scgo/ directory containing .py files must be an explicit package so
    # setuptools.packages.find never omits a subpackage from built wheels.
    scgo_root = _REPO_ROOT / "scgo"
    dirs_with_py = sorted({p.parent for p in scgo_root.rglob("*.py")})
    missing_init = [d for d in dirs_with_py if not (d / "__init__.py").is_file()]
    assert not missing_init, f"Subpackage dirs missing __init__.py: {missing_init}"

    # Every package-data asset declared in pyproject.toml must exist on disk.
    for pkg_name, patterns in pyproject["tool"]["setuptools"]["package-data"].items():
        pkg_dir = _REPO_ROOT.joinpath(*pkg_name.split("."))
        for pattern in patterns:
            assert list(pkg_dir.glob(pattern)), (
                f"Missing package-data {pkg_name}:{pattern}"
            )

    # Version in scgo/_version.py must have a matching heading in CHANGELOG.md.
    version_text = (_REPO_ROOT / "scgo" / "_version.py").read_text(encoding="utf-8")
    ver_match = re.search(r'^__version__ = "([^"]+)"', version_text, re.M)
    assert ver_match is not None
    version = ver_match.group(1)
    changelog = (_REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(version)}\s*$", changelog, re.M), (
        f"CHANGELOG.md missing heading '## {version}'"
    )

    # docs/source/installation.rst must stay aligned with key pins in pyproject.toml.
    install_rst = (_REPO_ROOT / "docs" / "source" / "installation.rst").read_text(
        encoding="utf-8"
    )
    for dep in project["dependencies"]:
        if dep.startswith("libmolsymm"):
            assert dep in install_rst
    for extra in ("mace", "uma", "upet"):
        for dep in project["optional-dependencies"][extra]:
            spec_only = dep.split(";", 1)[0].strip()
            assert spec_only in install_rst, (
                f"docs/source/installation.rst missing {extra} pin {spec_only!r}"
            )


# ---------------------------------------------------------------------------
# gpu_ci_common.py & modal_install_deps.py & modal_gpu_ci.py
# ---------------------------------------------------------------------------


def test_gpu_ci_common_oom_line_detection() -> None:
    """``is_unexpected_oom_line`` catches genuine GPU degradation and ignores simulated/probe lines."""
    common = _load_script_module("gpu_ci_common_oom", "gpu_ci_common.py")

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
        assert common.is_unexpected_oom_line(line) is expected, f"mismatch for {line!r}"


def test_gpu_ci_common_assert_numpy_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``assert_numpy_version`` accepts in-range & prerelease versions and rejects out-of-range."""
    common = _load_script_module("gpu_ci_common_np", "gpu_ci_common.py")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies = ["numpy>=2.2,<2.5"]\n', encoding="utf-8"
    )

    for ok_ver in ("2.2.0", "2.3.5", "2.4a1", "2.4.0rc1"):
        monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(__version__=ok_ver))
        common.assert_numpy_version(tmp_path)

    for bad_ver in ("2.0.2", "2.1.9", "2.5.0"):
        monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(__version__=bad_ver))
        with pytest.raises(RuntimeError, match="does not satisfy"):
            common.assert_numpy_version(tmp_path)


def test_gpu_ci_common_streaming_enforces_silent_hang_deadline() -> None:
    """A child process that hangs silently without output is terminated at *deadline*."""
    common = _load_script_module("gpu_ci_common_timeout", "gpu_ci_common.py")
    t0 = time.monotonic()
    rc, oom_lines = common.run_pytest_streaming(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        os.environ.copy(),
        deadline=t0 + 0.3,
        runner_label="Test",
        grace_seconds=1.0,
    )
    elapsed = time.monotonic() - t0
    assert rc == 124
    assert oom_lines == []
    assert elapsed < 15.0  # Well below the 30s sleep, resilient under xdist load.


def test_gpu_ci_common_suite_fails_when_oom_detected_on_zero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a return code of 0 fails when genuine OOM lines appear in streamed output."""
    common = _load_script_module("gpu_ci_common_suite_oom", "gpu_ci_common.py")
    monkeypatch.setattr(
        common,
        "run_pytest_streaming",
        lambda *_a, **_kw: (0, ["CUDA out of memory. Tried to allocate 1 GiB"]),
    )
    rc = common.run_pytest_suite(
        [sys.executable],
        "gpu_smoke and requires_mace",
        deadline=None,
        runner_label="Test",
    )
    assert rc == 1


def test_modal_install_deps_filtering_and_modal_module_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``filter_install_deps`` strips lint/torch specs while preserving ``torch-sim-atomistic``."""
    modal_deps = _load_script_module("modal_install_deps_test", "modal_install_deps.py")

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
        "Ruff>=0.1.0",
        "mypy>=1.15",
        "mypy-extensions>=1.0.0",
        "pytest>=7.0.0",
    ]
    assert modal_deps.filter_install_deps(sample_deps) == [
        "ase>=3.30.0",
        "torch-sim-atomistic[mace]==0.7.0",
        "mace-torch==0.3.17",
        "mypy-extensions>=1.0.0",
        "pytest>=7.0.0",
    ]

    collected = modal_deps.collect_install_deps(_REPO_ROOT / "pyproject.toml", "mace")
    assert any(d.startswith("torch-sim-atomistic") for d in collected)
    assert not any(modal_deps._requirement_name(d) == "torch" for d in collected)
    assert not any(modal_deps._requirement_name(d) == "ruff" for d in collected)

    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal_module())
    modal_mod = _load_script_module("modal_gpu_ci_import_test", "modal_gpu_ci.py")
    assert modal_mod.MLIP_EXTRA in ("mace", "upet", "uma")

    # Shared marker/timeout resolver & bundle exclusions in gpu_ci_common.
    common = _load_script_module("gpu_ci_common_cfg", "gpu_ci_common.py")
    assert common.resolve_gpu_marker_and_timeout("mace", "smoke") == (
        "gpu_smoke and requires_mace and not benchmark",
        3600,
    )
    assert common.resolve_gpu_marker_and_timeout("uma", "full") == (
        "requires_cuda and requires_uma and not benchmark",
        10800,
    )
    assert common.resolve_gpu_marker_and_timeout("upet", "smoke", "slow") == (
        "(slow) and requires_upet and not benchmark",
        10800,
    )
    assert "--exclude=.git" in common.tar_exclude_args()
    assert ".git/**" in common.modal_ignore_patterns()
    assert common.modal_ignore_patterns() == modal_mod.IGNORE


# ---------------------------------------------------------------------------
# kaggle_run_kernel.py
# ---------------------------------------------------------------------------


def test_kaggle_run_kernel_redact_and_parse_log() -> None:
    """``redact_text`` masks secrets and ``parse_kaggle_log`` handles JSON/NDJSON/plain text."""
    krk = _load_script_module("kaggle_run_kernel_parse", "kaggle_run_kernel.py")

    secret_text = (
        'KGAT_abc123 hf_xyz789 {"username": "u", "key": "secretkey"} '
        "HF_TOKEN=tok123 KAGGLE_KEY=k456"
    )
    redacted = krk.redact_text(secret_text)
    for leaked in ("KGAT_abc123", "hf_xyz789", "secretkey", "tok123", "k456"):
        assert leaked not in redacted

    assert krk.parse_kaggle_log('[{"data": "a\\n"}, {"data": "b\\n"}]') == "a\nb\n"
    assert krk.parse_kaggle_log('{"data": "single\\n"}') == "single\n"
    # Stray non-JSON lines between NDJSON entries must not truncate trailing records.
    mixed = 'banner line\n{"data": "first\\n"}\nnoise\n{"data": "second\\n"}\n'
    assert krk.parse_kaggle_log(mixed) == "first\nsecond\n"
    assert krk.parse_kaggle_log("plain output line") == "plain output line"


def test_kaggle_run_kernel_write_metadata_and_push_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``write_kernel_metadata`` resolves owner and ``push_kernel`` retries session/HTTP errors."""
    krk = _load_script_module("kaggle_run_kernel_push", "kaggle_run_kernel.py")
    code_file = tmp_path / "runner.py"
    code_file.write_text("print('hi')\n", encoding="utf-8")

    def _fake_init(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[:3] == ["kaggle", "kernels", "init"]
        (tmp_path / "kernel-metadata.json").write_text(
            json.dumps({"id": "INSERT_KERNEL_SLUG_HERE"}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(krk, "run_cmd", _fake_init)
    with pytest.raises(SystemExit, match="Cannot infer Kaggle kernel owner"):
        krk.write_kernel_metadata(
            staging_dir=tmp_path,
            owner="",
            slug="scgogpuci",
            title="ScgoGpuCI",
            code_file=code_file,
            dataset_sources=["rlaplaza/scgocisrc"],
            machine_shape="NvidiaTeslaT4",
        )

    resolved = krk.write_kernel_metadata(
        staging_dir=tmp_path,
        owner="rlaplaza",
        slug="scgogpuci-mace",
        title="ScgoGpuCI-mace",
        code_file=code_file,
        dataset_sources=["rlaplaza/scgocisrc"],
        machine_shape="NvidiaTeslaT4",
    )
    assert resolved == "rlaplaza/scgogpuci-mace"
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "rlaplaza/scgogpuci-mace"
    assert meta["machine_shape"] == "NvidiaTeslaT4"

    # Push retries on both GPU session limit and transient HTTP 502, then succeeds.
    sleeps: list[float] = []
    responses = iter(
        [
            subprocess.CompletedProcess(
                ["kaggle"],
                0,
                stdout="Kernel push error: Maximum batch GPU session count of 2 reached.",
                stderr="",
            ),
            subprocess.CompletedProcess(
                ["kaggle"], 1, stdout="", stderr="502 Bad Gateway"
            ),
            subprocess.CompletedProcess(
                ["kaggle"], 0, stdout="Kernel version 1 successfully pushed.", stderr=""
            ),
        ]
    )
    monkeypatch.setattr(krk, "run_cmd", lambda *_a, **_kw: next(responses))
    monkeypatch.setattr(krk.time, "sleep", lambda s: sleeps.append(float(s)))
    krk.push_kernel(
        tmp_path, timeout_seconds=3600, push_retries=4, push_retry_seconds=10
    )
    assert len(sleeps) == 2

    # Exit-0 error output without "successfully pushed" must fail.
    monkeypatch.setattr(
        krk,
        "run_cmd",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            ["kaggle"], 0, stdout="Kernel push error: invalid dataset", stderr=""
        ),
    )
    with pytest.raises(subprocess.CalledProcessError):
        krk.push_kernel(tmp_path, timeout_seconds=3600, push_retries=1)


def test_kaggle_run_kernel_wait_handles_slug_words_and_exit_zero_http_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exit-0 transient HTTP 500/429 poll outputs retry without aborting a live kernel."""
    krk = _load_script_module("kaggle_run_kernel_wait_http", "kaggle_run_kernel.py")

    # Slug containing "error" must not trigger terminal error while status is RUNNING.
    decision, saw_active, stale = krk.advance_kernel_wait(
        'rlaplaza/scgogpuci-error-fix has status "KernelWorkerStatus.RUNNING"',
        saw_active=False,
        stale_elapsed=0,
        fetch_seconds=5,
    )
    assert (decision, saw_active, stale) == (None, True, 0)

    responses = iter(
        [
            subprocess.CompletedProcess(
                ["kaggle"],
                0,
                stdout='rlaplaza/scgogpuci has status "KernelWorkerStatus.RUNNING"\n',
                stderr="",
            ),
            subprocess.CompletedProcess(
                ["kaggle"], 0, stdout="500 Internal Server Error\n", stderr=""
            ),
            subprocess.CompletedProcess(
                ["kaggle"], 0, stdout="HTTP Error 429: Too Many Requests\n", stderr=""
            ),
            subprocess.CompletedProcess(
                ["kaggle"],
                0,
                stdout='rlaplaza/scgogpuci has status "KernelWorkerStatus.COMPLETE"\n',
                stderr="",
            ),
        ]
    )
    sleeps: list[float] = []
    monkeypatch.setattr(krk, "run_cmd", lambda *_a, **_kw: next(responses))
    monkeypatch.setattr(krk.time, "sleep", lambda s: sleeps.append(float(s)))

    log_file = tmp_path / "kernel.log"
    fresh_text = "KAGGLE_CI_RUN_STAMP=run-1\nKAGGLE_CI_EXIT_CODE=0\n"
    monkeypatch.setattr(
        krk,
        "download_kernel_logs",
        lambda *_a, **_kw: ([(log_file, fresh_text)], fresh_text),
    )

    status, active, logs, parsed = krk.wait_for_kernel(
        "rlaplaza/scgogpuci",
        fetch_seconds=3,
        log_dir=tmp_path,
        expected_stamp="run-1",
        max_poll_failures=4,
    )
    assert status == "complete"
    assert active is True
    assert len(logs) == 1
    assert "KAGGLE_CI_EXIT_CODE=0" in parsed
    assert sleeps == [3.0, 3.0, 3.0]


def test_kaggle_run_kernel_wait_fast_completion_and_stale_and_log_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fast fresh runs accept via stamp; stale runs wait out grace; post-active retries flush."""
    krk = _load_script_module("kaggle_run_kernel_wait_edge", "kaggle_run_kernel.py")
    monkeypatch.setattr(krk.time, "sleep", lambda _s: None)
    log_file = tmp_path / "kernel.log"

    # 1. Fast-finishing fresh kernel (COMPLETE on very first poll, stamp already in log).
    monkeypatch.setattr(
        krk,
        "run_cmd",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            ["kaggle"], 0, stdout='slug has status "COMPLETE"\n', stderr=""
        ),
    )
    fresh = "KAGGLE_CI_RUN_STAMP=fast-1\nKAGGLE_CI_EXIT_CODE=0\n"
    monkeypatch.setattr(
        krk, "download_kernel_logs", lambda *_a, **_kw: ([(log_file, fresh)], fresh)
    )
    status, active, logs, _parsed = krk.wait_for_kernel(
        "rlaplaza/fast",
        fetch_seconds=5,
        log_dir=tmp_path,
        expected_stamp="fast-1",
        stale_complete_seconds=15,
    )
    assert (status, active, len(logs)) == ("complete", True, 1)

    # 2. Stale terminal status whose log has an old stamp returns "stale" with empty logs.
    stale_text = "KAGGLE_CI_RUN_STAMP=old-run\nKAGGLE_CI_EXIT_CODE=0\n"
    monkeypatch.setattr(
        krk,
        "download_kernel_logs",
        lambda *_a, **_kw: ([(log_file, stale_text)], stale_text),
    )
    status, active, logs, parsed = krk.wait_for_kernel(
        "rlaplaza/stale",
        fetch_seconds=5,
        log_dir=tmp_path,
        expected_stamp="new-run",
        stale_complete_seconds=10,
    )
    assert (status, active, logs, parsed) == ("stale", False, [], "")

    # 3. Post-active log flush retry: first download lacks EXIT_CODE, second has it.
    poll_seq = iter(
        [
            subprocess.CompletedProcess(
                ["kaggle"], 0, stdout='slug has status "RUNNING"\n', stderr=""
            ),
            subprocess.CompletedProcess(
                ["kaggle"], 0, stdout='slug has status "COMPLETE"\n', stderr=""
            ),
        ]
    )
    dl_seq = iter(
        [
            (
                [(log_file, "KAGGLE_CI_RUN_STAMP=flush-1\n")],
                "KAGGLE_CI_RUN_STAMP=flush-1\n",
            ),
            (
                [(log_file, "KAGGLE_CI_RUN_STAMP=flush-1\nKAGGLE_CI_EXIT_CODE=0\n")],
                "KAGGLE_CI_RUN_STAMP=flush-1\nKAGGLE_CI_EXIT_CODE=0\n",
            ),
        ]
    )
    monkeypatch.setattr(krk, "run_cmd", lambda *_a, **_kw: next(poll_seq))
    monkeypatch.setattr(krk, "download_kernel_logs", lambda *_a, **_kw: next(dl_seq))
    status, active, logs, parsed = krk.wait_for_kernel(
        "rlaplaza/flush",
        fetch_seconds=5,
        log_dir=tmp_path,
        expected_stamp="flush-1",
    )
    assert status == "complete"
    assert active is True
    assert "KAGGLE_CI_EXIT_CODE=0" in parsed


def test_kaggle_run_kernel_main_cleanup_and_stamp_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``main()`` cleans up ephemeral kernels, clears active file, and enforces stamps."""
    krk = _load_script_module("kaggle_run_kernel_main", "kaggle_run_kernel.py")
    runner_py = tmp_path / "runner.py"
    runner_py.write_text("print('ok')\n", encoding="utf-8")
    active_file = tmp_path / "active.txt"
    log_file = tmp_path / "kernel.log"
    cancelled: list[tuple[str, str]] = []

    monkeypatch.setattr(krk, "log_accelerator_quota", lambda: None)
    monkeypatch.setattr(krk, "write_kernel_metadata", lambda **_kw: "rlaplaza/k-1")
    monkeypatch.setattr(krk, "push_kernel", lambda *_a, **_kw: None)

    def _fake_cancel(slug: str, *, reason: str) -> bool:
        cancelled.append((slug, reason))
        return True

    monkeypatch.setattr(krk, "cancel_kaggle_kernel", _fake_cancel)

    argv = [
        "kaggle_run_kernel.py",
        "--owner",
        "rlaplaza",
        "--slug",
        "scgogpuci",
        "--title",
        "ScgoGpuCI",
        "--code-file",
        str(runner_py),
        "--dataset",
        "rlaplaza/scgocisrc",
        "--expected-stamp",
        "stamp-42",
        "--log-dir",
        str(tmp_path / "logs"),
        "--active-kernel-file",
        str(active_file),
        "--cleanup-after-run",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    # 1. Valid stamp + exit 0 -> returns 0, deletes kernel, clears active_file.
    ok_log = "KAGGLE_CI_RUN_STAMP=stamp-42\nKAGGLE_CI_EXIT_CODE=0\n"
    monkeypatch.setattr(
        krk,
        "wait_for_kernel",
        lambda *_a, **_kw: ("complete", True, [(log_file, ok_log)], ok_log),
    )
    assert krk.main() == 0
    assert cancelled == [("rlaplaza/k-1", "post-complete cleanup")]
    assert not active_file.exists()

    # 2. Missing EXIT_CODE=0 -> returns 1 (still cleans up).
    cancelled.clear()
    bad_log = "KAGGLE_CI_RUN_STAMP=stamp-42\nKAGGLE_CI_EXIT_CODE=1\n"
    monkeypatch.setattr(
        krk,
        "wait_for_kernel",
        lambda *_a, **_kw: ("complete", True, [(log_file, bad_log)], bad_log),
    )
    assert krk.main() == 1
    assert cancelled == [("rlaplaza/k-1", "post-complete cleanup")]
    assert not active_file.exists()


# ---------------------------------------------------------------------------
# kaggle_gpu_runner.template.py & setup_kaggle_auth.py
# ---------------------------------------------------------------------------


def test_kaggle_runner_conda_exe_bundle_stamp_and_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_conda_exe``, ``_verify_bundle_stamp``, and repr-based template rendering work cleanly."""
    kgr = _load_script_module("kaggle_gpu_runner_unit", "kaggle_gpu_runner.template.py")

    with monkeypatch.context() as mp:
        mp.setenv("CONDA_EXE", "conda")
        mp.setattr(kgr.os.path, "isfile", lambda _p: False)
        mp.setattr(kgr.shutil, "which", lambda _cmd: None)
        assert kgr._conda_exe() is None
        mp.setattr(kgr.shutil, "which", lambda _cmd: "/usr/bin/conda")
        assert kgr._conda_exe() == "/usr/bin/conda"

    monkeypatch.setattr(kgr, "WORKDIR", tmp_path)
    monkeypatch.setattr(kgr, "RUN_STAMP", "123-1-abcdef")
    with pytest.raises(RuntimeError, match="missing"):
        kgr._verify_bundle_stamp()

    (tmp_path / kgr.STAMP_FILENAME).write_text(
        json.dumps({"run_stamp": "wrong"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="Stale Kaggle dataset bundle"):
        kgr._verify_bundle_stamp()

    (tmp_path / kgr.STAMP_FILENAME).write_text(
        json.dumps({"run_stamp": "123-1-abcdef"}), encoding="utf-8"
    )
    kgr._verify_bundle_stamp()

    # _resolve_dataset_dir finds both top-level and archive-stem-nested unpacked trees.
    nested_root = tmp_path / "dataset_mount"
    nested_src = nested_root / "scgo-src"
    nested_src.mkdir(parents=True)
    (nested_src / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    monkeypatch.setattr(kgr, "_candidate_dataset_dirs", lambda: [nested_root])
    assert kgr._resolve_dataset_dir() == nested_src
    (nested_root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    assert kgr._resolve_dataset_dir() == nested_root

    # _resolve_python uninstalls conflicting torch extras when falling back to system Python.
    seen_cmds: list[list[str]] = []

    def _record_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    with monkeypatch.context() as mp:
        mp.setattr(kgr, "_conda_exe", lambda: None)
        mp.setattr(kgr.subprocess, "run", _record_run)
        assert kgr._resolve_python() == [sys.executable]
    assert seen_cmds == [
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchvision", "torchaudio"]
    ]

    # Template renders cleanly with repr() even when marker contains quotes.
    template = (_SCRIPTS_DIR / "kaggle_gpu_runner.template.py").read_text(
        encoding="utf-8"
    )
    rendered = (
        template.replace('"__PYTEST_MARKER__"', repr('gpu_smoke and "mace"'))
        .replace('"__MLIP_EXTRA__"', repr("mace"))
        .replace('"__RUN_STAMP__"', repr("123-1-abcdef"))
        .replace('"__TIMEOUT_SECONDS__"', repr("3600"))
    )
    compile(rendered, "kaggle_gpu_runner.py", "exec")


def test_setup_kaggle_auth_parse_and_write_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``setup_kaggle_auth`` parses KGAT/legacy JSON, masks values, and writes mode ``0o600``."""
    auth = _load_script_module("setup_kaggle_auth_unit", "setup_kaggle_auth.py")

    assert auth.parse_secret("KGAT_tok123\n") == ("KGAT_tok123", "", "")
    assert auth.parse_secret('{"token": "KGAT_json9"}') == ("KGAT_json9", "", "")
    assert auth.parse_secret('{"username": "alice", "key": "k99"}') == (
        "",
        "alice",
        "k99",
    )
    with pytest.raises(SystemExit, match="not valid JSON"):
        auth.parse_secret("{bad")
    with pytest.raises(SystemExit, match="missing 'username'"):
        auth.parse_secret('{"key": "k99"}')

    monkeypatch.setattr(auth.Path, "home", classmethod(lambda _cls: tmp_path))
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_secret42")
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    auth.configure_from_env()

    token_file = tmp_path / ".kaggle" / "access_token"
    assert token_file.read_text(encoding="utf-8") == "KGAT_secret42"
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    assert "::add-mask::KGAT_secret42" in capsys.readouterr().out

    # Switching to legacy credentials removes stale access_token and writes kaggle.json.
    monkeypatch.setenv("KAGGLE_API_TOKEN", '{"username": "bob", "key": "legacy7"}')
    auth.configure_from_env()
    assert not token_file.exists()
    legacy_file = tmp_path / ".kaggle" / "kaggle.json"
    assert json.loads(legacy_file.read_text(encoding="utf-8")) == {
        "username": "bob",
        "key": "legacy7",
    }
    assert stat.S_IMODE(legacy_file.stat().st_mode) == 0o600
