"""Tests for MLIP optional-extras detection and package import smoke checks."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
from typing import Any

import pytest

from scgo.exceptions import SCGOConfigurationError
from scgo.utils import mlip_extras

_MODULES = {
    "mace-torch": "mace",
    "fairchem-core": "fairchem.core",
    "upet": "upet",
}


class _FakeDistribution:
    version = "0.0.0"


def _install(monkeypatch: pytest.MonkeyPatch, *distributions: str) -> None:
    """Pretend exactly ``distributions`` are installed (dist + module)."""
    present = set(distributions)
    present_modules = {_MODULES[d] for d in present}

    def fake_distribution(name: str) -> _FakeDistribution:
        if name in present:
            return _FakeDistribution()
        raise importlib.metadata.PackageNotFoundError(name)

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in _MODULES.values():
            return object() if name in present_modules else None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.metadata, "distribution", fake_distribution)
    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)


def test_import_scgo_without_eager_torchsim() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, scgo; "
                "assert 'torch_sim' not in sys.modules; "
                "assert scgo.__version__ and hasattr(scgo, 'run_go')"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed (rc={proc.returncode})\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_no_stack_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch)

    assert mlip_extras.installed_mlip_stacks() == (False, False, False)
    mlip_extras.ensure_single_mlip_stack_installed()


@pytest.mark.parametrize(
    ("dist", "expected"),
    [
        ("mace-torch", (True, False, False)),
        ("fairchem-core", (False, True, False)),
        ("upet", (False, False, True)),
    ],
)
def test_single_stack_resolves(
    monkeypatch: pytest.MonkeyPatch,
    dist: str,
    expected: tuple[bool, bool, bool],
) -> None:
    _install(monkeypatch, dist)

    assert mlip_extras.installed_mlip_stacks() == expected
    # Exactly one stack: no conflict.
    mlip_extras.ensure_single_mlip_stack_installed()


def test_both_mace_and_uma_installed_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, "mace-torch", "fairchem-core")

    assert mlip_extras.installed_mlip_stacks() == (True, True, False)

    with pytest.raises(SCGOConfigurationError, match="Multiple MLIP stacks"):
        mlip_extras.ensure_single_mlip_stack_installed()


def test_mace_and_upet_installed_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, "mace-torch", "upet")

    with pytest.raises(SCGOConfigurationError, match="Multiple MLIP stacks"):
        mlip_extras.ensure_single_mlip_stack_installed()


def test_distribution_present_but_module_missing_is_not_a_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_distribution(name: str) -> _FakeDistribution:
        if name == "mace-torch":
            return _FakeDistribution()
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "distribution", fake_distribution)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None)

    assert mlip_extras.installed_mlip_stacks() == (False, False, False)


def test_unreadable_distribution_metadata_does_not_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_distribution(name: str) -> _FakeDistribution:
        raise OSError(f"broken metadata for {name}")

    monkeypatch.setattr(importlib.metadata, "distribution", broken_distribution)

    assert mlip_extras.installed_mlip_stacks() == (False, False, False)
    mlip_extras.ensure_single_mlip_stack_installed()


def test_suppress_torch_force_no_weights_only_load_env_restores_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")
    monkeypatch.delenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", raising=False)

    with mlip_extras.suppress_torch_force_no_weights_only_load_env():
        assert "TORCH_FORCE_WEIGHTS_ONLY_LOAD" not in os.environ
        assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ

    assert os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] == "1"
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ


def test_suppress_torch_force_no_weights_only_load_env_restores_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "0")
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    with (
        pytest.raises(RuntimeError, match="boom"),
        mlip_extras.suppress_torch_force_no_weights_only_load_env(),
    ):
        assert "TORCH_FORCE_WEIGHTS_ONLY_LOAD" not in os.environ
        raise RuntimeError("boom")

    assert os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] == "0"
    assert os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"


@pytest.mark.parametrize(
    ("calc_attrs", "prefixes", "strip_ver", "expected"),
    [
        ({"model_name": "small", "name": "MACE-small"}, ("MACE-",), False, "small"),
        ({"model_name": "mace_matpes_0"}, ("MACE-",), False, "mace_matpes_0"),
        ({"model_name": "uma-s-1p2"}, ("UMA-",), False, "uma-s-1p2"),
        ({"name": "UMA-uma-s-1p2"}, ("UMA-",), False, "uma-s-1p2"),
        ({"model_name": "pet-mad-s"}, ("UPET-",), True, "pet-mad-s"),
        ({"name": "UPET-pet-mad-s-v1.6.0"}, ("UPET-",), True, "pet-mad-s"),
        ({"name": "UPET-pet-val-v1.6.0"}, ("UPET-",), True, "pet-val"),
        ({"name": 12345}, ("UPET-",), False, None),
    ],
)
def test_infer_model_name_from_calculator(
    calc_attrs: dict[str, Any],
    prefixes: tuple[str, ...],
    strip_ver: bool,
    expected: str | None,
) -> None:
    from types import SimpleNamespace

    assert (
        mlip_extras.infer_model_name_from_calculator(
            SimpleNamespace(**calc_attrs),
            prefixes=prefixes,
            strip_version_suffix=strip_ver,
        )
        == expected
    )


def test_package_version_at_least(monkeypatch: pytest.MonkeyPatch) -> None:
    """package_version_at_least handles >=, <, missing dist, and invalid version strings."""

    def _fake_ver(val: str):
        def _getter(_name: str) -> str:
            return val

        return _getter

    monkeypatch.setattr(importlib.metadata, "version", _fake_ver("0.7.0"))
    assert mlip_extras.package_version_at_least("torch-sim-atomistic", "0.7.0") is True
    assert mlip_extras.package_version_at_least("torch-sim-atomistic", "0.8.0") is False

    monkeypatch.setattr(importlib.metadata, "version", _fake_ver("not-a-version!!!"))
    assert mlip_extras.package_version_at_least("torch-sim-atomistic", "0.7.0") is None

    def _missing(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(_name)

    monkeypatch.setattr(importlib.metadata, "version", _missing)
    assert mlip_extras.package_version_at_least("torch-sim-atomistic", "0.7.0") is None


def test_ensure_torchsim_version_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from scgo.exceptions import SCGOConfigurationError

    monkeypatch.setattr(mlip_extras, "package_version_at_least", lambda _d, _m: False)
    monkeypatch.setattr(mlip_extras.importlib.metadata, "version", lambda _d: "0.6.1")
    fake_real = SimpleNamespace(
        __file__="/fake/torch_sim/__init__.py", __version__="0.6.1"
    )
    monkeypatch.setitem(mlip_extras.sys.modules, "torch_sim", fake_real)
    with pytest.raises(SCGOConfigurationError, match="0.7.0"):
        mlip_extras.ensure_torchsim_version("0.7.0")
    monkeypatch.setattr(mlip_extras, "package_version_at_least", lambda _d, _m: True)
    mlip_extras.ensure_torchsim_version("0.7.0")
