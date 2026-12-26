"""Tests for campaign output path and atomic JSON/XYZ write helpers."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from ase import Atoms
from ase.build import fcc111
from ase.io import read as ase_read

from scgo.exceptions import SCGOValidationError
from scgo.surface.config import SurfaceSystemConfig
from scgo.utils import atomic_json
from scgo.utils.atomic_json import atomic_write_json, atomic_write_xyz
from scgo.utils.output_paths import (
    calculator_slug_from_go_params,
    formula_searches_dir,
    formula_ts_results_dir,
    resolve_campaign_root_from_args,
    resolve_go_searches_dir,
    resolve_run_path_key,
    resolve_ts_campaign_paths,
)


def test_formula_dirs() -> None:
    root = Path("/tmp/campaign")
    assert formula_searches_dir(root, "Pt5") == Path("/tmp/campaign/Pt5_searches")
    assert formula_ts_results_dir(root, "Pt5") == Path("/tmp/campaign/Pt5_ts_results")


@pytest.mark.parametrize(
    ("mode", "expected_campaign", "expected_minima", "expected_ts"),
    [
        pytest.param("default_cwd", ".", "Pt5_searches", "Pt5_ts_results", id="cwd"),
        pytest.param(
            "campaign_root",
            "pt5_mace",
            "pt5_mace/Pt5_searches",
            "pt5_mace/Pt5_ts_results",
            id="campaign_root",
        ),
        pytest.param(
            "output_is_searches",
            "pt5_gas_mace",
            "pt5_gas_mace/Pt5_searches",
            "pt5_gas_mace/Pt5_ts_results",
            id="output_is_searches",
        ),
        pytest.param(
            "explicit_searches_same_root",
            "pt5_gas_mace",
            "pt5_gas_mace/Pt5_searches",
            "pt5_gas_mace/Pt5_ts_results",
            id="explicit_searches",
        ),
        pytest.param(
            "explicit_searches_distinct_target",
            "target_campaign",
            "source_campaign/Pt5_searches",
            "target_campaign/Pt5_ts_results",
            id="distinct_target_and_searches",
        ),
    ],
)
def test_resolve_ts_campaign_paths_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_campaign: str,
    expected_minima: str,
    expected_ts: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    output_dir: Path | None = None
    searches_dir: Path | None = None
    if mode == "campaign_root":
        output_dir = tmp_path / "pt5_mace"
        output_dir.mkdir(parents=True)
    elif mode == "output_is_searches":
        output_dir = tmp_path / "pt5_gas_mace" / "Pt5_searches"
        output_dir.mkdir(parents=True)
    elif mode == "explicit_searches_same_root":
        output_dir = tmp_path / "pt5_gas_mace"
        searches_dir = output_dir / "Pt5_searches"
        searches_dir.mkdir(parents=True)
    elif mode == "explicit_searches_distinct_target":
        output_dir = tmp_path / "target_campaign"
        output_dir.mkdir(parents=True)
        searches_dir = tmp_path / "source_campaign" / "Pt5_searches"
        searches_dir.mkdir(parents=True)

    campaign, minima, ts = resolve_ts_campaign_paths(
        output_dir, "Pt5", searches_dir=searches_dir
    )
    assert campaign == (tmp_path / expected_campaign).resolve()
    assert minima == (tmp_path / expected_minima).resolve()
    assert ts == (tmp_path / expected_ts).resolve()


def test_resolve_go_searches_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    explicit = tmp_path / "custom_searches"
    assert resolve_go_searches_dir(explicit, "Pt5") == explicit.resolve()
    assert resolve_go_searches_dir(None, "Pt5") == (tmp_path / "Pt5_searches").resolve()


# --------------------------------------------------------------------------
# Single campaign-root model
# --------------------------------------------------------------------------


def test_slug_from_go_params() -> None:
    assert calculator_slug_from_go_params({"calculator": "MACE"}) == "mace"
    assert calculator_slug_from_go_params({"calculator": "mace"}) == "mace"
    assert calculator_slug_from_go_params({"calculator": "UMA"}) == "uma"
    assert calculator_slug_from_go_params({"calculator": "Other"}) == "other"
    assert calculator_slug_from_go_params({"calculator": "EMT"}) == "emt"
    assert calculator_slug_from_go_params(None) == "mace"
    assert calculator_slug_from_go_params({}) == "mace"


@pytest.mark.parametrize(
    ("output_dir_rel", "output_root_rel", "output_stem", "calc_slug", "expected_rel"),
    [
        pytest.param(
            "campaign/Pt5_searches", None, None, None, "campaign", id="from_searches"
        ),
        pytest.param(
            "campaign/Pt5_ts_results",
            None,
            None,
            None,
            "campaign",
            id="from_ts_results",
        ),
        pytest.param(
            "benchmark/results", None, None, None, "benchmark/results", id="plain_dir"
        ),
        pytest.param(
            None,
            "results",
            "pt5_gas",
            "mace",
            "results/pt5_gas_mace",
            id="root_and_stem",
        ),
        pytest.param(
            None, "results", None, "uma", "results/Pt5_uma", id="root_default_stem"
        ),
        pytest.param(
            None,
            None,
            "pt5_gas",
            "mace",
            "scgo_runs/pt5_gas_mace",
            id="stem_only_scgo_runs",
        ),
        pytest.param(None, None, None, None, ".", id="no_args_cwd"),
    ],
)
def test_resolve_campaign_root_from_args_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output_dir_rel: str | None,
    output_root_rel: str | None,
    output_stem: str | None,
    calc_slug: str | None,
    expected_rel: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    output_dir = tmp_path / output_dir_rel if output_dir_rel is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    output_root = tmp_path / output_root_rel if output_root_rel is not None else None
    got = resolve_campaign_root_from_args(
        output_dir,
        output_root=output_root,
        output_stem=output_stem,
        path_key="Pt5",
        calc_slug=calc_slug,
    )
    assert got == (tmp_path / expected_rel).resolve()


def test_campaign_root_equivalence(tmp_path: Path) -> None:
    """All six runners resolve the same sibling layout from the same campaign root."""
    root = (tmp_path / "pt5_gas_mace").resolve()
    root.mkdir(parents=True)
    path_key = "Pt5"
    expected_searches = root / f"{path_key}_searches"
    expected_ts = root / f"{path_key}_ts_results"

    run_go_root = resolve_campaign_root_from_args(expected_searches, path_key=path_key)
    run_go_campaign_root = resolve_campaign_root_from_args(root, path_key=path_key)
    run_go_ts_root = resolve_campaign_root_from_args(root, path_key=path_key)
    run_go_ts_default_root = resolve_campaign_root_from_args(
        None,
        output_root=tmp_path,
        output_stem="pt5_gas",
        path_key=path_key,
        calc_slug="mace",
    )
    run_go_ts_campaign_root = resolve_campaign_root_from_args(root, path_key=path_key)
    ts_search_root, ts_search_minima, ts_search_results = resolve_ts_campaign_paths(
        root, path_key
    )
    run_ts_campaign_root = resolve_campaign_root_from_args(root, path_key=path_key)

    roots = [
        run_go_root,
        run_go_campaign_root,
        run_go_ts_root,
        run_go_ts_default_root,
        run_go_ts_campaign_root,
        ts_search_root,
        run_ts_campaign_root,
    ]
    assert all(r == root for r in roots), roots

    for r in roots:
        assert formula_searches_dir(r, path_key) == expected_searches
        assert formula_ts_results_dir(r, path_key) == expected_ts

    assert ts_search_minima == expected_searches
    assert ts_search_results == expected_ts


@pytest.mark.parametrize(
    "bad_segment",
    ["", "   ", ".", "..", "../escape", "a/b", r"a\b", "Pt5\x00evil"],
)
def test_path_traversal_rejected_in_output_paths(
    tmp_path: Path, bad_segment: str
) -> None:
    with pytest.raises(
        SCGOValidationError, match="Invalid formula: must be a safe single basename"
    ):
        formula_searches_dir(tmp_path, bad_segment)
    with pytest.raises(
        SCGOValidationError, match="Invalid formula: must be a safe single basename"
    ):
        formula_ts_results_dir(tmp_path, bad_segment)
    with pytest.raises(
        SCGOValidationError, match="Invalid path_key: must be a safe single basename"
    ):
        resolve_campaign_root_from_args(
            None, output_root=tmp_path, path_key=bad_segment
        )
    with pytest.raises(
        SCGOValidationError,
        match="Invalid output_stem: must be a safe single basename",
    ):
        resolve_campaign_root_from_args(
            None, output_root=tmp_path, output_stem=bad_segment, path_key="Pt5"
        )
    with pytest.raises(
        SCGOValidationError, match="Invalid calc_slug: must be a safe single basename"
    ):
        resolve_campaign_root_from_args(
            None, output_root=tmp_path, path_key="Pt5", calc_slug=bad_segment
        )


def test_resolve_run_path_key_infers_system_type_from_params_and_validates() -> None:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    sc = SurfaceSystemConfig(slab=slab, name="pt111")

    key = resolve_run_path_key(
        ["Au", "Au"],
        params={"system_type": "surface_cluster", "surface_config": sc},
    )
    assert key == "Au2_pt111"

    with pytest.raises(SCGOValidationError, match="without system_type"):
        resolve_run_path_key(["Au", "Au"], surface_config=sc)

    with pytest.raises(SCGOValidationError, match="Unknown system_type"):
        resolve_run_path_key(
            ["Au", "Au"],
            params={"system_type": "not_a_type", "surface_config": sc},
        )


# --------------------------------------------------------------------------
# Atomic JSON and XYZ write helpers
# --------------------------------------------------------------------------


def test_atomic_write_json_respects_umask_and_preserves_existing_mode(
    tmp_path: Path,
) -> None:
    target = tmp_path / "state.json"
    atomic_write_json(str(target), {"a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}

    expected_new_mode = 0o666 & ~atomic_json._process_umask()
    assert stat.S_IMODE(target.stat().st_mode) == expected_new_mode

    os.chmod(target, 0o640)
    atomic_write_json(str(target), {"a": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 2}
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_atomic_write_xyz_fsyncs_and_preserves_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "cluster.xyz"
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])

    fsync_calls = {"count": 0}
    real_fsync = os.fsync

    def _counting_fsync(fd: int) -> None:
        fsync_calls["count"] += 1
        real_fsync(fd)

    monkeypatch.setattr(atomic_json.os, "fsync", _counting_fsync)

    atomic_write_xyz(str(target), atoms)
    assert fsync_calls["count"] >= 1
    loaded = ase_read(str(target))
    assert isinstance(loaded, Atoms)
    assert len(loaded) == 2

    os.chmod(target, 0o644)
    atomic_write_xyz(str(target), atoms)
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_atomic_write_json_closes_fd_if_fdopen_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed_fds: list[int] = []
    real_close = os.close

    def _tracking_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    def _failing_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        raise OSError("simulated fdopen failure")

    monkeypatch.setattr(atomic_json.os, "fdopen", _failing_fdopen)
    monkeypatch.setattr(atomic_json.os, "close", _tracking_close)

    target = tmp_path / "fail.json"
    with pytest.raises(atomic_json.SCGOFileError, match="simulated fdopen failure"):
        atomic_write_json(str(target), {"a": 1})

    assert len(closed_fds) == 1
    assert list(tmp_path.iterdir()) == []
