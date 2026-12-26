"""Tests for ``run_transition_state_search`` preset resolution, pre-screening, and dedupe."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.emt import EMT

from scgo.exceptions import SCGOValidationError
from scgo.surface import make_surface_config
from scgo.surface.config import SurfaceSystemConfig
from scgo.system_types import AdsorbateDefinition, SystemType
from scgo.ts_search import transition_state_run as ts_run_mod
from scgo.ts_search.neb_interpolation import validate_initial_neb_energy_profile
from scgo.ts_search.transition_state import find_transition_state
from scgo.ts_search.transition_state_io import select_structure_pairs
from scgo.ts_search.transition_state_run import _prioritize_adsorbate_pairs_by_idpp
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.helpers import get_cluster_formula
from tests.helpers import capture_logger_records
from tests.ts_search.neb_fixtures import (
    StubNebRelaxer,
    _capture_pairing_minima,
    _gas_neb_cfg,
    _prepared_search_config,
    _run_ts_until_pairing,
)

LOGGER_NAME = "scgo.ts_search.transition_state_run"


# ---------------------------------------------------------------------------
# NEB initial energy-profile gate and system-type pre-screen forwarding
# ---------------------------------------------------------------------------


def test_validate_initial_neb_energy_profile_bare_gas_prominence() -> None:
    with pytest.raises(SCGOValidationError, match="min_saddle_prominence"):
        validate_initial_neb_energy_profile(
            [0.0, 0.05, 0.0],
            reference_reactant_energy=0.0,
            reference_product_energy=0.0,
            min_saddle_prominence=0.10,
            max_spurious_barrier=8.0,
        )


def test_find_transition_state_ase_runs_energy_prescreen(
    tmp_path: Path,
    rng: np.random.Generator,
    h2_reactant: Atoms,
    h2_product: Atoms,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gas TS pre-screen forwards the gas presets rather than function signature defaults."""
    _ = rng, h2_reactant, h2_product
    calls: list[dict[str, Any]] = []

    def _fake_find(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        atoms = args[0]
        return {
            "status": "success",
            "pair_id": "0_1",
            "neb_converged": True,
            "n_images": 3,
            "spring_constant": 0.1,
            "reactant_energy": 0.0,
            "product_energy": 0.0,
            "ts_energy": 0.5,
            "barrier_height": 0.5,
            "error": None,
            "transition_state": atoms.copy(),
            "reactant_structure": atoms.copy(),
            "product_structure": atoms.copy(),
        }

    monkeypatch.setattr(ts_run_mod, "find_transition_state", _fake_find)
    monkeypatch.setattr(ts_run_mod, "select_structure_pairs", lambda *a, **k: [(0, 1)])

    def _load(_dir: Any, _comp: Any, **_k: Any) -> dict[str, list[tuple[float, Atoms]]]:
        a = Atoms(
            "Cu3",
            positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.16, 0.0]],
        )
        a.center(vacuum=5.0)
        a.calc = EMT()
        b = Atoms(
            "Cu3",
            positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [4.5, 1.5, 0.0]],
        )
        b.center(vacuum=5.0)
        b.calc = EMT()
        return {"Cu3": [(0.0, a), (0.5, b)]}

    monkeypatch.setattr(ts_run_mod, "load_minima_by_composition", _load)

    ts_run_mod.run_transition_state_search(
        ["Cu", "Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=str(tmp_path / "gas_prescreen"),
        params={"calculator": "EMT"},
        seed=0,
        verbosity=0,
        dedupe_minima=False,
        neb_prescreen_clash_distance=None,
    )

    assert calls, "find_transition_state was not called for gas_cluster"
    assert calls[0]["neb_cfg"].min_saddle_prominence == 0.05
    assert calls[0]["neb_cfg"].neb_prescreen_clash_distance == 0.4
    assert calls[0]["neb_cfg"].neb_max_spurious_barrier == 8.0

    # Explicit None disables prominence and spurious-barrier gates.
    calls.clear()
    ts_run_mod.run_transition_state_search(
        ["Cu", "Cu", "Cu"],
        system_type="gas_cluster",
        output_dir=str(tmp_path / "gas_prescreen_disabled"),
        params={"calculator": "EMT"},
        seed=0,
        verbosity=0,
        dedupe_minima=False,
        min_saddle_prominence=None,
        neb_max_spurious_barrier=None,
    )
    assert calls
    assert calls[0]["neb_cfg"].min_saddle_prominence is None
    assert calls[0]["neb_cfg"].neb_max_spurious_barrier is None


def test_find_transition_state_ase_rejects_discontinuous_band(
    tmp_path: Path,
    rng: np.random.Generator,
    h2_reactant: Atoms,
    h2_product: Atoms,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _bad_energies(_images: list[Atoms]) -> list[float]:
        return [0.0, 100.0, 0.0]

    monkeypatch.setattr(
        "scgo.ts_search.neb_execution.evaluate_neb_image_energies_ase", _bad_energies
    )

    result = find_transition_state(
        h2_reactant,
        h2_product,
        EMT(),
        str(tmp_path),
        "pair_ase_reject",
        rng=rng,
        n_images=3,
        neb_steps=2,
        use_torchsim=False,
        system_type="gas_cluster",
        verbosity=0,
        neb_max_spurious_barrier=8.0,
        min_saddle_prominence=0.10,
        max_endpoint_mismatch=1.25,
    )

    assert "energy profile" in (result.get("error") or "")


def test_run_transition_state_search_forwards_system_type_prescreen_defaults(
    tmp_path: Path,
    rng: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """System-type NEB pre-screen defaults flow to find_transition_state."""
    _ = rng
    captured: list[dict[str, Any]] = []

    def _fake_find(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        atoms = args[0]
        return {
            "status": "success",
            "pair_id": "0_1",
            "neb_converged": True,
            "n_images": 3,
            "spring_constant": 0.1,
            "reactant_energy": 0.0,
            "product_energy": 0.0,
            "ts_energy": 0.5,
            "barrier_height": 0.5,
            "error": None,
            "transition_state": atoms.copy(),
            "reactant_structure": atoms.copy(),
            "product_structure": atoms.copy(),
        }

    monkeypatch.setattr(ts_run_mod, "find_transition_state", _fake_find)
    monkeypatch.setattr(ts_run_mod, "select_structure_pairs", lambda *a, **k: [(0, 1)])
    monkeypatch.setattr(ts_run_mod, "get_cluster_formula", lambda comp: "H2")

    def _load(_dir: Any, _comp: Any, **_k: Any) -> dict[str, list[tuple[float, Atoms]]]:
        a = Atoms(
            "Cu3",
            positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.16, 0.0]],
        )
        a.center(vacuum=5.0)
        a.calc = EMT()
        b = Atoms(
            "Cu3",
            positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [4.5, 1.5, 0.0]],
        )
        b.center(vacuum=5.0)
        b.calc = EMT()
        return {"H2": [(0.0, a), (0.5, b)]}

    monkeypatch.setattr(ts_run_mod, "load_minima_by_composition", _load)

    def _wrap_prepare(
        atoms_i: Atoms, atoms_j: Atoms, _neb_cfg: Any
    ) -> tuple[Atoms, Atoms]:
        return copy_atoms(atoms_i), copy_atoms(atoms_j)

    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    surf = make_surface_config(slab)

    def _surface_min(x_offset: float) -> Atoms:
        z_top = float(slab.get_positions()[:, 2].max())
        pt = Atoms("Pt", positions=[[x_offset, x_offset, z_top + 2.4]])
        return slab.copy() + pt

    cases: list[tuple[SystemType, Any, Any, float, float, float]] = [
        ("gas_cluster", None, None, 0.4, 0.05, 8.0),
        ("surface_cluster", surf, None, 0.4, 0.05, 12.0),
    ]

    from scgo.ts_search import neb_interpolation as neb_interp_mod

    orig_prepare = neb_interp_mod.prepare_neb_endpoints
    for system_type, surface_config, ads_def, exp_clash, exp_prom, exp_bar in cases:
        captured.clear()
        monkeypatch.setattr(
            neb_interp_mod,
            "prepare_neb_endpoints",
            _wrap_prepare if surface_config is not None else orig_prepare,
        )
        if surface_config is not None:
            monkeypatch.setattr(
                ts_run_mod,
                "load_minima_by_composition",
                lambda _d, _c, **_k: {
                    "H2": [
                        (0.0, _surface_min(0.5)),
                        (0.5, _surface_min(1.0)),
                    ]
                },
            )

        ts_run_mod.run_transition_state_search(
            ["Cu", "Cu", "Cu"] if surface_config is None else ["Pt"],
            system_type=system_type,
            output_dir=str(tmp_path / system_type),
            params={"calculator": "EMT"},
            seed=0,
            verbosity=0,
            dedupe_minima=False,
            neb_prescreen_clash_distance=None,
            surface_config=surface_config,
            adsorbate_definition=ads_def,
        )

        assert captured, f"find_transition_state not called for {system_type}"
        kw = captured[0]
        assert kw["neb_cfg"].neb_prescreen_clash_distance == exp_clash, system_type
        assert kw["neb_cfg"].min_saddle_prominence == exp_prom, system_type
        assert kw["neb_cfg"].neb_max_spurious_barrier == exp_bar, system_type


# ---------------------------------------------------------------------------
# MIC warning and IDPP pre-screen override & hop-bucket plumbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("comparator_use_mic", "expect_warning"),
    [(False, True), (True, False)],
)
def test_comparator_mic_warning_on_surface_ts_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    comparator_use_mic: bool,
    expect_warning: bool,
) -> None:
    """``comparator_use_mic=False`` warns that TS forces MIC for surface types."""
    cfg, _n_fixed, _n_slab = _prepared_search_config()
    cfg_case = replace(cfg, comparator_use_mic=comparator_use_mic)
    _capture_pairing_minima(monkeypatch, {"Pt8OH": []})
    with capture_logger_records(LOGGER_NAME) as records:
        _run_ts_until_pairing(
            composition=["O", "H"],
            system_type="surface_adsorbate",
            surface_config=cfg_case,
            adsorbate_definition=None,
            tmp_path=tmp_path,
        )

    warnings = [
        r.getMessage()
        for r in records
        if r.levelno >= logging.WARNING
        and "comparator_use_mic=False affects GO comparators only" in r.getMessage()
    ]
    assert bool(warnings) is expect_warning


def test_run_ts_surface_adsorbate_without_adsorbate_definition_resolves_geometry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``surface_adsorbate`` without ``adsorbate_definition`` falls back to ``counts``."""
    cfg, _n_fixed, _n_slab = _prepared_search_config()
    z_top = float(cfg.slab.positions[:, 2].max())
    m1 = cfg.slab.copy() + Atoms(
        "OH", positions=[[0.5, 0.5, z_top + 1.9], [0.5, 0.5, z_top + 2.88]]
    )
    m2 = cfg.slab.copy() + Atoms(
        "OH", positions=[[2.5, 2.0, z_top + 1.9], [2.5, 2.0, z_top + 2.88]]
    )
    captured = _capture_pairing_minima(
        monkeypatch, {"HOPt8": [(-10.0, m1), (-9.8, m2)]}
    )
    _run_ts_until_pairing(
        composition=["O", "H"],
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=None,
        tmp_path=tmp_path,
    )
    assert len(captured["pairing_minima"]) == 2


def test_idpp_screen_threads_prominence_barrier_and_bond_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom prominence, spurious-barrier, and bond-tolerance reach the screen gates."""
    captured: dict[str, Any] = {}

    def _fake_interpolate(*_args: Any, **kwargs: Any) -> list[Atoms]:
        captured["interpolate"] = kwargs
        return []

    def _fake_profile(_energies: list[float], **kwargs: Any) -> None:
        captured["profile"] = kwargs

    def _fake_priority(
        _energies: list[float], *, min_saddle_prominence: float = 0.40
    ) -> tuple[int, float, float]:
        captured["priority_prominence"] = min_saddle_prominence
        return (2, 0.9, 0.9)

    monkeypatch.setattr(
        "scgo.ts_search.neb_interpolation.prepare_neb_endpoints",
        lambda a, b, _cfg: (a.copy(), b.copy()),
    )
    monkeypatch.setattr(ts_run_mod, "interpolate_path", _fake_interpolate)
    monkeypatch.setattr(ts_run_mod, "validate_initial_neb_path", lambda *a, **k: None)
    monkeypatch.setattr(
        ts_run_mod, "validate_initial_neb_energy_profile", _fake_profile
    )
    monkeypatch.setattr(ts_run_mod, "idpp_band_optimization_priority", _fake_priority)
    monkeypatch.setattr(
        ts_run_mod,
        "evaluate_bands_single_point",
        lambda bands, _relaxer: [[0.0, 0.9, 0.2, 0.9, 0.0] for _ in bands],
    )

    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    stub_relaxer: Any = object()
    kept = ts_run_mod._prioritize_adsorbate_pairs_by_idpp(
        [(0, 1)],
        [(0.0, h2), (0.3, h2.copy())],
        max_pairs=1,
        relaxer=stub_relaxer,
        neb_cfg=_gas_neb_cfg(
            neb_n_images=3,
            neb_interpolation_method="linear",
            neb_align_endpoints=False,
            system_type="gas_cluster_adsorbate",
            neb_surface_cell_remap=False,
            neb_surface_max_lattice_shift=0,
            max_endpoint_mismatch=1.25,
            neb_prescreen_clash_distance=0.7,
            min_saddle_prominence=0.63,
            neb_max_spurious_barrier=4.2,
            neb_interpolation_bond_tolerance_a=0.33,
        ),
        rng=None,
        logger=logging.getLogger(LOGGER_NAME),
        verbosity=0,
    )

    [(i, j, images)] = kept
    assert (i, j) == (0, 1)
    assert images == []
    assert captured["profile"]["min_saddle_prominence"] == pytest.approx(0.63)
    assert captured["profile"]["max_spurious_barrier"] == pytest.approx(4.2)
    assert captured["priority_prominence"] == pytest.approx(0.63)
    assert captured["interpolate"][
        "neb_interpolation_bond_tolerance_a"
    ] == pytest.approx(0.33)


def test_idpp_screen_rejects_drifted_symmetry_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A symmetry copy whose single-point drifts by > 0.1 eV is vetoed during IDPP screening."""
    h2_a = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    h2_b = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.20]])
    h2_c = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.45]])

    def _fake_interpolate(a1: Atoms, a2: Atoms, **_kwargs: Any) -> list[Atoms]:
        prod = a2.copy()
        if abs(float(a2.positions[1, 2]) - 1.20) < 1e-6:
            prod.info["scgo_symmetry_copy"] = True
        return [a1.copy(), a1.copy(), prod]

    monkeypatch.setattr(
        "scgo.ts_search.neb_interpolation.prepare_neb_endpoints",
        lambda a, b, _cfg: (a.copy(), b.copy()),
    )
    monkeypatch.setattr(ts_run_mod, "interpolate_path", _fake_interpolate)
    monkeypatch.setattr(ts_run_mod, "validate_initial_neb_path", lambda *a, **k: None)
    monkeypatch.setattr(
        ts_run_mod,
        "evaluate_bands_single_point",
        lambda _bands, _relaxer: [
            [0.0, 0.8, 0.25],
            [0.0, 0.9, 0.0],
        ],
    )

    stub_relaxer: Any = object()
    kept = ts_run_mod._prioritize_adsorbate_pairs_by_idpp(
        [(0, 1), (0, 2)],
        [(0.0, h2_a), (0.0, h2_b), (0.0, h2_c)],
        max_pairs=1,
        relaxer=stub_relaxer,
        neb_cfg=_gas_neb_cfg(
            neb_n_images=1,
            neb_interpolation_method="linear",
            neb_align_endpoints=True,
            system_type="surface_adsorbate",
            max_endpoint_mismatch=0.5,
            neb_prescreen_clash_distance=0.7,
            min_saddle_prominence=0.1,
            neb_max_spurious_barrier=8.0,
            neb_interpolation_bond_tolerance_a=0.5,
        ),
        rng=None,
        logger=logging.getLogger(LOGGER_NAME),
        verbosity=0,
    )

    assert len(kept) == 1
    assert (kept[0][0], kept[0][1]) == (0, 2)


def test_frozen_slab_surface_adsorbate_hop_bucket_and_inferred_pair_scoring() -> None:
    """Frozen-slab surface_adsorbate (n_core_mobile=0, n_slab>0) ranks nearest-neighbor hops ahead of multi-site jumps."""
    slab = Atoms(
        "Pt6",
        positions=[
            [0.0, 0.0, 0.0],
            [2.77, 0.0, 0.0],
            [5.54, 0.0, 0.0],
            [0.0, 2.77, 0.0],
            [2.77, 2.77, 0.0],
            [5.54, 2.77, 0.0],
        ],
        cell=[14.0, 14.0, 18.0],
        pbc=[True, True, False],
    )
    m0 = slab + Atoms("O", positions=[[0.0, 0.0, 1.8]])
    m_near = slab + Atoms("O", positions=[[2.77, 0.0, 1.8]])  # ~1.02 * d_cov (bucket 0)
    m_far = slab + Atoms("O", positions=[[5.54, 0.5, 1.8]])  # > 1.90 * d_cov (bucket 1)

    pairs = select_structure_pairs(
        [(-10.0, m0), (-9.8, m_far), (-9.8, m_near)],
        max_pairs=1,
        energy_gap_threshold=1.0,
        surface_aware=True,
        adsorbate_aware=True,
        use_mic=True,
        n_slab=6,
        n_core_mobile=0,
        max_endpoint_mismatch=6.5,
        system_type=None,
    )
    assert pairs == [(0, 2)]

    neb_cfg = _gas_neb_cfg(
        neb_n_images=3,
        neb_spring_constant=0.2,
        neb_fmax=0.05,
        neb_steps=20,
        neb_climb=True,
        neb_perturb_sigma=0.0,
        neb_interpolation_method="linear",
        neb_tangent_method="improvedtangent",
        neb_align_endpoints=False,
        neb_interpolation_mic=True,
        neb_surface_cell_remap=False,
        neb_surface_max_lattice_shift=0,
        max_endpoint_mismatch=6.5,
        neb_prescreen_clash_distance=0.4,
        min_saddle_prominence=0.05,
        neb_max_spurious_barrier=8.0,
        neb_interpolation_bond_tolerance_a=0.5,
        system_type="surface_adsorbate",
        surface_config=SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True),
        n_slab=6,
        n_core_mobile=0,
        n_adsorbate_mobile=1,
    )

    def _barrier_energy(atoms: Atoms) -> float:
        x, y = float(atoms.positions[-1, 0]), float(atoms.positions[-1, 1])
        if abs(x) < 0.05 and abs(y) < 0.05:
            return -10.0
        if (abs(x - 2.77) < 0.05 and abs(y) < 0.05) or (
            abs(x - 5.54) < 0.05 and abs(y - 0.5) < 0.05
        ):
            return -9.8
        return -9.2

    screened = _prioritize_adsorbate_pairs_by_idpp(
        [(0, 1), (0, 2)],
        [(-10.0, m0), (-9.8, m_far), (-9.8, m_near)],
        max_pairs=1,
        relaxer=StubNebRelaxer(sp_energy=_barrier_energy),
        neb_cfg=neb_cfg,
        rng=np.random.default_rng(0),
        logger=logging.getLogger("test.hop_bucket"),
        verbosity=0,
    )
    assert len(screened) == 1
    assert (screened[0][0], screened[0][1]) == (0, 2)


# ---------------------------------------------------------------------------
# Direct-call preset resolution
# ---------------------------------------------------------------------------


def _stub_ts_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    minima_by_formula: dict[str, list[tuple[float, Atoms]]],
) -> dict[str, Any]:
    """Stub minima loading/pairing; capture the NebRunConfig reaching NEB."""
    captured: dict[str, Any] = {}

    def _fake_load(
        _minima_dir: Any, _composition: Any, **_kwargs: Any
    ) -> dict[str, list[tuple[float, Atoms]]]:
        return dict(minima_by_formula)

    def _fake_select_pairs(_minima: Any, **_kwargs: Any) -> list[tuple[int, int]]:
        return [(0, 1)]

    def _fake_find_transition_state(
        reactant: Atoms,
        product: Atoms,
        calculator: Any,
        *,
        neb_cfg: Any = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        _ = reactant, product, calculator
        captured["neb_cfg"] = neb_cfg
        return {
            "status": "failed",
            "pair_id": _kwargs.get("pair_id", "stub"),
            "error": "stub",
            "neb_converged": False,
        }

    monkeypatch.setattr(ts_run_mod, "load_minima_by_composition", _fake_load)
    monkeypatch.setattr(ts_run_mod, "select_structure_pairs", _fake_select_pairs)
    monkeypatch.setattr(
        ts_run_mod, "find_transition_state", _fake_find_transition_state
    )
    monkeypatch.setattr(
        "scgo.ts_search.neb_execution.save_neb_result", lambda *a, **k: None
    )
    monkeypatch.setattr(
        ts_run_mod, "save_transition_state_results", lambda *a, **k: None
    )
    monkeypatch.setattr(ts_run_mod, "save_ts_network_metadata", lambda *a, **k: None)
    return captured


def test_gas_adsorbate_direct_call_resolves_adsorbate_presets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Direct call without NEB kwargs resolves gas_cluster_adsorbate presets."""
    composition = ["Pt", "Pt", "O", "H"]
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt", "Pt"],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    formula = get_cluster_formula(composition)
    atoms = Atoms(
        "Pt2OH",
        positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0], [3.7, 1.2, 0.0], [3.7, 1.2, 1.0]],
    )
    atoms_b = Atoms(
        "Pt2OH",
        positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0], [1.2, 1.5, 0.0], [1.2, 1.5, 1.0]],
    )
    captured = _stub_ts_pipeline(
        monkeypatch,
        {formula: [(0.0, atoms), (0.3, atoms_b)]},
    )

    ts_run_mod.run_transition_state_search(
        composition=composition,
        system_type="gas_cluster_adsorbate",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        adsorbate_definition=ads_def,
        verbosity=0,
        use_torchsim=False,
        use_parallel_neb=False,
        dedupe_ts=False,
        tag_ts_in_db=False,
    )

    cfg = captured["neb_cfg"]
    assert 0.25 <= float(cfg.neb_spring_constant) <= 1.0
    assert cfg.neb_steps == "auto"
    assert int((cfg.torchsim_params or {})["max_steps"]) >= 2500
    assert cfg.neb_n_images == "auto"
    assert cfg.neb_climb is True
    assert cfg.neb_interpolation_mic is False


def test_surface_adsorbate_direct_call_keeps_registry_safe_rotation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """surface_adsorbate resolves MIC on, cell remap on, and lattice rotation off."""
    cfg_surf, _n_fixed, _n_slab = _prepared_search_config()
    combined = cfg_surf.slab.copy() + Atoms(
        "OH",
        positions=[
            [cfg_surf.slab.positions[0, 0], cfg_surf.slab.positions[0, 1], 9.0],
            [cfg_surf.slab.positions[0, 0], cfg_surf.slab.positions[0, 1], 9.97],
        ],
    )
    combined_b = combined.copy()
    combined_b.positions[-2:, 0] += 1.4
    formula = get_cluster_formula(
        list(cfg_surf.slab.get_chemical_symbols()) + ["O", "H"]
    )
    captured = _stub_ts_pipeline(
        monkeypatch,
        {formula: [(0.0, combined), (0.3, combined_b)]},
    )
    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )

    ts_run_mod.run_transition_state_search(
        composition=["O", "H"],
        system_type="surface_adsorbate",
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        surface_config=cfg_surf,
        adsorbate_definition=ads_def,
        verbosity=0,
        use_torchsim=False,
        use_parallel_neb=False,
        dedupe_ts=False,
        tag_ts_in_db=False,
    )

    cfg = captured["neb_cfg"]
    assert 0.25 <= float(cfg.neb_spring_constant) <= 1.0
    assert cfg.neb_steps == "auto"
    assert int((cfg.torchsim_params or {})["max_steps"]) >= 2500
    assert cfg.neb_interpolation_mic is True
    assert cfg.neb_surface_cell_remap is True


# ---------------------------------------------------------------------------
# Partition-aware pre-pair minima deduplication for slab-search TS runs
# ---------------------------------------------------------------------------


def test_surface_adsorbate_dedupe_keeps_distinct_top_layer_registries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Adsorbate-identical minima with distinct mobile top layers stay unique."""
    cfg, n_fixed, _n_slab = _prepared_search_config()
    z_top = float(cfg.slab.positions[n_fixed:, 2].max())
    xy = cfg.slab.positions[n_fixed, :2].copy()
    oh_z = z_top + 1.6
    oh = [[xy[0], xy[1], oh_z], [xy[0], xy[1], oh_z + 0.97]]

    def _combined(shift_first_mobile: bool) -> Atoms:
        atoms = cfg.slab.copy() + Atoms("OH", positions=oh)
        if shift_first_mobile:
            pos = atoms.get_positions()
            pos[n_fixed, 0] += 0.5
            atoms.set_positions(pos)
        return atoms

    m_a = (0.0, _combined(False))
    m_b = (0.005, _combined(True))
    m_dup = (0.002, m_a[1].copy())

    formula = get_cluster_formula(list(cfg.slab.get_chemical_symbols()) + ["O", "H"])
    captured = _capture_pairing_minima(monkeypatch, {formula: [m_dup, m_b, m_a]})

    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    _run_ts_until_pairing(
        composition=["O", "H"],
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads_def,
        tmp_path=tmp_path,
    )

    kept = captured["pairing_minima"]
    assert len(kept) == 2
    energies = sorted(e for e, _ in kept)
    assert energies[0] == pytest.approx(0.0, abs=1e-9)
    assert energies[1] == pytest.approx(0.005, abs=1e-9)


def test_surface_adsorbate_dedupe_still_collapses_true_duplicates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exact copies within the energy window collapse to one representative."""
    cfg, n_fixed, _n_slab = _prepared_search_config()
    z_top = float(cfg.slab.positions[n_fixed:, 2].max())
    xy = cfg.slab.positions[n_fixed, :2].copy()
    oh = [[xy[0], xy[1], z_top + 1.6], [xy[0], xy[1], z_top + 2.57]]

    def _combined(shift_first_mobile: bool) -> Atoms:
        atoms = cfg.slab.copy() + Atoms("OH", positions=oh)
        if shift_first_mobile:
            pos = atoms.get_positions()
            pos[n_fixed, 0] += 0.5
            atoms.set_positions(pos)
        return atoms

    formula = get_cluster_formula(list(cfg.slab.get_chemical_symbols()) + ["O", "H"])
    captured = _capture_pairing_minima(
        monkeypatch,
        {
            formula: [
                (0.0, _combined(False)),
                (0.002, _combined(False)),
                (0.01, _combined(False)),
                (5.0, _combined(True)),
            ]
        },
    )

    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    _run_ts_until_pairing(
        composition=["O", "H"],
        system_type="surface_adsorbate",
        surface_config=cfg,
        adsorbate_definition=ads_def,
        tmp_path=tmp_path,
    )

    kept = captured["pairing_minima"]
    assert len(kept) == 2
    energies = sorted(e for e, _ in kept)
    assert energies == pytest.approx([0.0, 5.0])


def test_bare_surface_dedupe_ignores_frozen_slab_and_keeps_top_layers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bare ``surface`` compares the mobile tail, not the full frozen slab."""
    cfg, n_fixed, _n_slab = _prepared_search_config()

    def _slab_only(shift_first_mobile: bool) -> Atoms:
        atoms = cfg.slab.copy()
        if shift_first_mobile:
            pos = atoms.get_positions()
            pos[n_fixed, 1] += 0.5
            atoms.set_positions(pos)
        return atoms

    m_a = (0.0, _slab_only(False))
    m_b = (0.004, _slab_only(True))
    m_dup = (0.001, _slab_only(False))

    formula = get_cluster_formula(list(cfg.slab.get_chemical_symbols()))
    captured = _capture_pairing_minima(monkeypatch, {formula: [m_b, m_dup, m_a]})

    _run_ts_until_pairing(
        composition=[],
        system_type="surface",
        surface_config=cfg,
        adsorbate_definition=None,
        tmp_path=tmp_path,
    )

    kept = captured["pairing_minima"]
    assert len(kept) == 2
    energies = sorted(e for e, _ in kept)
    assert energies[0] == pytest.approx(0.0, abs=1e-9)
    assert energies[1] == pytest.approx(0.004, abs=1e-9)


def test_cluster_adsorbate_any_mismatch_superset_and_unwrapped_hop_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'any' mismatch covers restructuring bounds and unwrapped moieties skip MIC folding in hop bucketing."""
    import logging

    from scgo.pair_selection_defaults import resolve_max_endpoint_mismatch
    from scgo.surface.config import SurfaceSystemConfig

    for st in ("gas_cluster_adsorbate", "surface_cluster_adsorbate"):
        any_m = resolve_max_endpoint_mismatch(
            "auto", system_type=st, symbols=["Pt"] * 5, target_mode="any"
        )
        rest_m = resolve_max_endpoint_mismatch(
            "auto",
            system_type=st,
            symbols=["Pt"] * 5,
            target_mode="nanoparticle_restructuring",
        )
        assert any_m is not None and rest_m is not None
        assert any_m >= rest_m

    slab = Atoms(
        "Pt4",
        positions=[
            [0.0, 0.0, 0.0],
            [2.77, 0.0, 0.0],
            [0.0, 2.77, 0.0],
            [2.77, 2.77, 0.0],
        ],
        cell=[8.0, 8.0, 16.0],
        pbc=[True, True, False],
    )
    core = Atoms("Pt2", positions=[[2.0, 1.4, 2.1], [4.5, 1.4, 2.1]])
    m_base = slab + core + Atoms("O", positions=[[1.4, 1.4, 3.6]])
    m_antipodal = (
        slab + core + Atoms("O", positions=[[6.0, 1.4, 3.6]])
    )  # 4.6 A unwrapped (3.4 A if MIC-folded!)
    m_single = (
        slab + core + Atoms("O", positions=[[3.8, 1.4, 3.6]])
    )  # 2.4 A single-site hop

    def _fake_build(atom_i: Atoms, atom_j: Atoms, _cfg: Any, **_kw: Any) -> list[Atoms]:
        mid = atom_i.copy()
        mid.positions[-1] = 0.5 * (atom_i.positions[-1] + atom_j.positions[-1])
        prod = atom_j.copy()
        if float(np.linalg.norm(prod.positions[-1] - atom_i.positions[-1])) > 4.0:
            prod.info["scgo_moiety_breaks_mic"] = True
        return [atom_i.copy(), mid, prod]

    def _flat_saddle_energy(atoms: Atoms) -> float:
        x = float(atoms.positions[-1, 0])
        if abs(x - 1.4) < 1e-3:
            return -10.0
        if abs(x - 6.0) < 1e-3 or abs(x - 3.8) < 1e-3:
            return -9.8
        return -9.2

    monkeypatch.setattr(ts_run_mod, "build_validated_neb_band_from_cfg", _fake_build)
    neb_cfg = _gas_neb_cfg(
        system_type="surface_cluster_adsorbate",
        surface_config=SurfaceSystemConfig(slab=slab, fix_all_slab_atoms=True),
        n_slab=4,
        n_core_mobile=2,
        n_adsorbate_mobile=1,
        freeze_core_geometry=True,
        neb_interpolation_mic=True,
    )
    kept = ts_run_mod._prioritize_adsorbate_pairs_by_idpp(
        [(0, 1), (0, 2)],
        [(-10.0, m_base), (-9.8, m_antipodal), (-9.8, m_single)],
        max_pairs=1,
        relaxer=StubNebRelaxer(sp_energy=_flat_saddle_energy),
        neb_cfg=neb_cfg,
        rng=np.random.default_rng(0),
        logger=logging.getLogger("test.unwrapped_hop_bucket"),
        verbosity=0,
    )
    assert len(kept) == 1
    assert (kept[0][0], kept[0][1]) == (0, 2)


def test_cpu_backfill_forwards_reference_energies_to_veto_drifted_symmetry_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CPU backfill with stripped symmetry-copy tags must still veto >0.1 eV endpoint drift."""
    a0 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], cell=[10, 10, 10])
    a1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.40]], cell=[10, 10, 10])
    mid = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.07]], cell=[10, 10, 10])

    # Prebuilt CPU-backfilled band whose aligned product had cached energy tags
    # cleared and was marked as a symmetry copy; live calc evaluates product at
    # -4.0 eV while canonical minimum[1][0] was -10.0 eV (6 eV drift!).
    prod_sym = a1.copy()
    prod_sym.info["scgo_symmetry_copy"] = True
    prod_sym.info["scgo_band_geom_verified"] = True
    prebuilt = {(0, 1): [a0.copy(), mid, prod_sym]}

    class _DriftedCalc(EMT):
        def get_potential_energy(
            self, atoms: Atoms | None = None, force_consistent: bool = False
        ) -> float:
            _ = force_consistent
            assert atoms is not None
            d = float(atoms.get_distance(0, 1))
            if abs(d - 0.74) < 0.05:
                return -10.0
            if abs(d - 1.40) < 0.05:
                return -4.0
            return -8.5

    monkeypatch.setattr(
        "scgo.ts_search.neb_execution.save_neb_result", lambda *_a, **_k: None
    )
    neb_cfg = _gas_neb_cfg(
        neb_n_images=1,
        neb_steps=5,
        neb_align_endpoints=False,
        max_endpoint_mismatch=1.5,
        min_saddle_prominence=0.05,
        neb_max_spurious_barrier=8.0,
    )
    results = ts_run_mod._run_serial_neb_search(
        [(0, 1)],
        [(-10.0, a0), (-10.0, a1)],
        neb_cfg=neb_cfg,
        run_dir=tmp_path,
        calculator_class=_DriftedCalc,
        calculator_kwargs={},
        rng=np.random.default_rng(0),
        use_torchsim=False,
        verbosity=0,
        prebuilt_bands=prebuilt,
    )
    assert len(results) == 1
    assert results[0]["status"] == "skipped"
    assert "symmetry copy" in str(results[0].get("error", "")).lower()
