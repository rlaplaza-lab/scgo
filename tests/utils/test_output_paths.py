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
    resolve_go_campaign_searches_dir,
    resolve_go_searches_dir,
    resolve_go_ts_pipeline_paths,
    resolve_ts_campaign_paths,
)
from scgo.utils.path_keys import resolve_run_path_key


def test_formula_dirs() -> None:
    root = Path("/tmp/campaign")
    assert formula_searches_dir(root, "Pt5") == Path("/tmp/campaign/Pt5_searches")
    assert formula_ts_results_dir(root, "Pt5") == Path("/tmp/campaign/Pt5_ts_results")


def test_resolve_ts_campaign_paths_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    campaign, minima, ts = resolve_ts_campaign_paths(None, "Pt5")
    assert campaign == tmp_path.resolve()
    assert minima == tmp_path / "Pt5_searches"
    assert ts == tmp_path / "Pt5_ts_results"


def test_resolve_ts_campaign_paths_explicit_searches(tmp_path: Path) -> None:
    campaign_root = tmp_path / "pt5_gas_mace"
    searches = campaign_root / "Pt5_searches"
    searches.mkdir(parents=True)
    campaign, minima, ts = resolve_ts_campaign_paths(
        campaign_root,
        "Pt5",
        searches_dir=searches,
    )
    assert campaign == campaign_root.resolve()
    assert minima == searches.resolve()
    assert ts == (campaign_root / "Pt5_ts_results").resolve()


def test_resolve_ts_campaign_paths_output_dir_is_searches(tmp_path: Path) -> None:
    campaign_root = tmp_path / "pt5_gas_mace"
    searches = campaign_root / "Pt5_searches"
    searches.mkdir(parents=True)
    campaign, minima, ts = resolve_ts_campaign_paths(searches, "Pt5")
    assert campaign == campaign_root.resolve()
    assert minima == searches.resolve()
    assert ts == (campaign_root / "Pt5_ts_results").resolve()


def test_resolve_go_searches_dir_explicit(tmp_path: Path) -> None:
    explicit = tmp_path / "custom_searches"
    assert resolve_go_searches_dir(explicit, "Pt5") == explicit.resolve()


def test_resolve_go_searches_dir_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert resolve_go_searches_dir(None, "Pt5") == (tmp_path / "Pt5_searches").resolve()


def test_resolve_go_campaign_searches_dir(tmp_path: Path) -> None:
    parent = tmp_path / "benchmark" / "results"
    parent.mkdir(parents=True)
    got = resolve_go_campaign_searches_dir(parent, "Pt5")
    assert got == parent / "Pt5_searches"


def test_resolve_go_campaign_searches_dir_none() -> None:
    assert resolve_go_campaign_searches_dir(None, "Pt5") is None


def test_resolve_go_ts_pipeline_paths(tmp_path: Path) -> None:
    campaign = tmp_path / "Pt5_campaign"
    searches, ts = resolve_go_ts_pipeline_paths(campaign, "Pt5")
    assert searches == campaign / "Pt5_searches"
    assert ts == campaign / "Pt5_ts_results"


def test_resolve_ts_campaign_paths_from_campaign_root(tmp_path: Path) -> None:
    campaign_root = tmp_path / "pt5_mace_mace_matpes_0"
    campaign_root.mkdir(parents=True)
    campaign, minima, ts = resolve_ts_campaign_paths(campaign_root, "Pt5")
    assert campaign == campaign_root.resolve()
    assert minima == campaign_root / "Pt5_searches"
    assert ts == campaign_root / "Pt5_ts_results"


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


def test_root_from_searches_infers_parent(tmp_path: Path) -> None:
    searches = tmp_path / "campaign" / "Pt5_searches"
    searches.mkdir(parents=True)
    got = resolve_campaign_root_from_args(searches, path_key="Pt5")
    assert got == (tmp_path / "campaign").resolve()


def test_root_from_ts_results_infers_parent(tmp_path: Path) -> None:
    ts_results = tmp_path / "campaign" / "Pt5_ts_results"
    ts_results.mkdir(parents=True)
    got = resolve_campaign_root_from_args(ts_results, path_key="Pt5")
    assert got == (tmp_path / "campaign").resolve()


def test_root_from_plain_output_dir_is_itself(tmp_path: Path) -> None:
    campaign = tmp_path / "benchmark" / "results"
    campaign.mkdir(parents=True)
    assert (
        resolve_campaign_root_from_args(campaign, path_key="Pt5") == campaign.resolve()
    )


def test_root_from_output_root_and_stem(tmp_path: Path) -> None:
    got = resolve_campaign_root_from_args(
        None,
        output_root=tmp_path / "results",
        output_stem="pt5_gas",
        path_key="Pt5",
        calc_slug="mace",
    )
    assert got == (tmp_path / "results" / "pt5_gas_mace").resolve()


def test_root_from_output_root_defaults_stem_to_path_key(tmp_path: Path) -> None:
    got = resolve_campaign_root_from_args(
        None,
        output_root=tmp_path / "results",
        path_key="Pt5",
        calc_slug="uma",
    )
    assert got == (tmp_path / "results" / "Pt5_uma").resolve()


def test_root_from_output_stem_only_uses_scgo_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    got = resolve_campaign_root_from_args(
        None,
        output_stem="pt5_gas",
        path_key="Pt5",
        calc_slug="mace",
    )
    assert got == (tmp_path / "scgo_runs" / "pt5_gas_mace").resolve()


def test_root_without_any_args_is_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert resolve_campaign_root_from_args(None, path_key="Pt5") == tmp_path.resolve()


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


def test_resolve_ts_campaign_paths_honors_output_dir_with_explicit_searches(
    tmp_path: Path,
) -> None:
    """Explicit searches_dir and explicit output_dir must not discard output_dir."""
    source_searches = tmp_path / "source_campaign" / "Pt5_searches"
    source_searches.mkdir(parents=True)
    target_root = tmp_path / "target_campaign"
    target_root.mkdir(parents=True)

    campaign, minima, ts = resolve_ts_campaign_paths(
        target_root,
        "Pt5",
        searches_dir=source_searches,
    )
    assert campaign == target_root.resolve()
    assert minima == source_searches.resolve()
    assert ts == (target_root / "Pt5_ts_results").resolve()


def test_resolve_go_campaign_and_pipeline_normalize_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    got = resolve_go_campaign_searches_dir("rel_parent", "Pt5")
    assert got == (tmp_path / "rel_parent" / "Pt5_searches").resolve()
    assert got is not None and got.is_absolute()

    searches, ts = resolve_go_ts_pipeline_paths("rel_campaign", "Pt5")
    assert searches == (tmp_path / "rel_campaign" / "Pt5_searches").resolve()
    assert ts == (tmp_path / "rel_campaign" / "Pt5_ts_results").resolve()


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

    with pytest.raises(SCGOValidationError, match="Unsupported system_type"):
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
