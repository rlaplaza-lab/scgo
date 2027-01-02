"""Shared NEB test helpers importable across the CPU and GPU TS test suites."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixBondLengths

from scgo.calculators.torchsim_neb import NebBandRelaxOutput
from scgo.constants import DEFAULT_NEB_TANGENT_METHOD
from scgo.initialization.initialization_config import CLASH_HARD_CAP_FACTOR
from scgo.metadata.atoms import set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.system_types import AdsorbateDefinition
from scgo.ts_search import transition_state_run as ts_run_mod
from scgo.utils.ts_runner_kwargs import NebRunConfig

SIMULATED_OOM = (
    "CUDA out of memory [scgo-simulated-failure]. Tried to allocate 6.43 GiB."
)


def pt_slab(
    size: tuple[int, int, int] = (2, 2, 1),
    *,
    vacuum: float = 8.0,
    orthogonal: bool = True,
    element: str = "Pt",
) -> tuple[Atoms, int, float]:
    """Return ``(slab, n_slab, z_top)`` for a 2D-periodic ``fcc111`` slab."""
    slab = fcc111(element, size=size, vacuum=vacuum, orthogonal=orthogonal)
    slab.pbc = [True, True, False]
    return slab, len(slab), float(slab.get_positions()[:, 2].max())


def pt8_cube() -> Atoms:
    """Return a 2.5 Å Pt8 cube cluster."""
    return Atoms(
        "Pt8",
        positions=[
            [i, j, k] for i in (0.0, 2.5) for j in (0.0, 2.5) for k in (0.0, 2.5)
        ],
    )


def pt8_oh_pair(*, product_side: str = "side") -> tuple[Atoms, Atoms]:
    """Pt8 cube with OH on the top face (reactant) and a side or 90°-rotated product."""
    core = pt8_cube()
    length = 0.97
    oh_r = Atoms(
        "OH",
        positions=[[1.25, 1.25, 4.3], [1.25, 1.25, 4.3 + length]],
    )
    if product_side == "side":
        oh_p = Atoms(
            "OH",
            positions=[[4.3, 1.25, 1.25], [4.3 + length, 1.25, 1.25]],
        )
    elif product_side == "rotated_90":
        oh_p = Atoms(
            "OH",
            positions=[[1.25, 1.25, 4.3], [1.25 + length, 1.25, 4.3]],
        )
    else:
        raise ValueError(product_side)
    a1, a2 = core.copy() + oh_r, core.copy() + oh_p
    for atoms in (a1, a2):
        atoms.set_constraint(FixBondLengths([(8, 9)]))
    return a1, a2


def pt8_water_pair(*, open_hh: bool = False) -> tuple[Atoms, Atoms]:
    """Pt8 cube + H2O on top (+z) hopping to side (+x) with 90° rotation or open H–H."""
    core = pt8_cube()
    water_r = Atoms(
        "OHH",
        positions=[
            [1.25, 1.25, 4.3],
            [1.25 + 0.76, 1.25, 4.3 + 0.59],
            [1.25 - 0.76, 1.25, 4.3 + 0.59],
        ],
    )
    if open_hh:
        water_p = Atoms(
            "OHH",
            positions=[
                [4.3, 1.25, 1.25],
                [4.3 + 0.3, 1.25 + 1.1, 1.25],
                [4.3 + 0.3, 1.25 - 1.1, 1.25],
            ],
        )
        for hi in (1, 2):
            d_r = float(np.linalg.norm(water_r.positions[hi] - water_r.positions[0]))
            direction = water_p.positions[hi] - water_p.positions[0]
            water_p.positions[hi] = water_p.positions[0] + d_r * (
                direction / np.linalg.norm(direction)
            )
        pairs = [(8, 9), (8, 10)]
    else:
        water_p = water_r.copy()
        pos = water_p.get_positions()
        origin = pos[0].copy()
        rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        pos = origin + (pos - origin) @ rot90.T
        water_p.set_positions(pos + (np.array([4.3, 1.25, 1.25]) - pos[0]))
        pairs = [(8, 9), (8, 10), (9, 10)]
    a1, a2 = core.copy() + water_r, core.copy() + water_p
    for atoms in (a1, a2):
        atoms.set_constraint(FixBondLengths(pairs))
    return a1, a2


def make_ts_result_stub(
    pair_id: str = "0_1",
    *,
    atoms: Atoms | None = None,
    status: str = "success",
    neb_converged: bool = True,
    ts_energy: float = -0.5,
    barrier_height: float = 0.5,
    n_imaginary_modes: int | None = 1,
    raw_score: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a minimal TS result dict for post-processing/checkpoint/runner tests."""
    ts_atoms = (
        atoms.copy()
        if atoms is not None
        else Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.0]])
    )
    if raw_score is not None:
        ts_atoms.info.setdefault("key_value_pairs", {})["raw_score"] = raw_score
    res: dict[str, Any] = {
        "pair_id": pair_id,
        "status": status,
        "neb_converged": neb_converged,
        "n_images": 3,
        "spring_constant": 0.1,
        "interpolation_method": "idpp",
        "climb": False,
        "neb_tangent_method": "improvedtangent",
        "use_torchsim": False,
        "reactant_energy": -1.0,
        "product_energy": -0.9,
        "ts_energy": ts_energy,
        "barrier_height": barrier_height,
        "barrier_forward": barrier_height,
        "barrier_reverse": max(0.0, barrier_height - 0.1),
        "n_imaginary_modes": n_imaginary_modes,
        "saddle_verified": n_imaginary_modes == 1,
        "error": None,
        "transition_state": ts_atoms,
    }
    res.update(extra)
    return res


def stub_ts_search_run(
    monkeypatch: pytest.MonkeyPatch,
    minima_by_formula: dict[str, list[tuple[float, Atoms]]],
    *,
    pairs: list[tuple[int, int]] | Callable[..., list[tuple[int, int]]] | None = None,
    find_ts: Callable[..., dict[str, Any]] | None = None,
    stub_io: bool = True,
) -> dict[str, Any]:
    """Stub minima load, pair selection, calculator lookup, and serial NEB in ``ts_run_mod``."""
    captured: dict[str, Any] = {"find_kwargs": {}, "pair_kwargs": {}}

    def _default_find(_r: Atoms, _p: Atoms, _c: Any, **kw: Any) -> dict[str, Any]:
        captured["find_kwargs"].update(kw)
        return {
            "status": "failed",
            "pair_id": kw.get("pair_id", "stub"),
            "error": "stub",
            "neb_converged": False,
        }

    def _select(minima: Any, **kw: Any) -> list[tuple[int, int]]:
        captured["pair_kwargs"].update(kw)
        if callable(pairs):
            return pairs(minima, **kw)
        return [(0, 1)] if pairs is None else list(pairs)

    monkeypatch.setattr(
        ts_run_mod,
        "load_minima_by_composition",
        lambda *_a, **_k: dict(minima_by_formula),
    )
    monkeypatch.setattr(ts_run_mod, "select_structure_pairs", _select)
    monkeypatch.setattr(ts_run_mod, "get_calculator_class", lambda _n: object)
    monkeypatch.setattr(ts_run_mod, "find_transition_state", find_ts or _default_find)
    if stub_io:
        monkeypatch.setattr(
            "scgo.ts_search.neb_checkpoint.save_neb_result", lambda *_a, **_k: None
        )
        monkeypatch.setattr(
            ts_run_mod, "save_transition_state_results", lambda *_a, **_k: None
        )
        monkeypatch.setattr(
            ts_run_mod, "save_ts_network_metadata", lambda *_a, **_k: None
        )
    return captured


class StubNebRelaxer:
    """Configurable ``TorchSimBatchRelaxer`` stand-in for NEB/TS unit tests."""

    def __init__(
        self,
        *,
        sp_energy: float | Callable[[Atoms], float] = 0.0,
        endpoint_energy: float = 0.0,
        interior_energy: float = 0.0,
        converged: bool = True,
        final_fmax: float = 0.0,
        steps_taken: int = 1,
        force_calls: int = 2,
        force_value: float = 0.0,
        failed: bool = False,
        error: str | None = None,
        assert_steps_zero: bool = False,
        **_ignored: Any,
    ) -> None:
        self._sp_energy = sp_energy
        self._endpoint_energy = float(endpoint_energy)
        self._interior_energy = float(interior_energy)
        self._converged = bool(converged)
        self._final_fmax = float(final_fmax)
        self._steps_taken = int(steps_taken)
        self._force_calls = int(force_calls)
        self._force_value = float(force_value)
        self._failed = bool(failed)
        self._error = error
        self._assert_steps_zero = bool(assert_steps_zero)
        self.sp_calls = 0
        self.sp_batch_sizes: list[int] = []
        self.neb_calls: list[dict[str, Any]] = []

    def relax_batch(
        self, atoms_list: list[Atoms], steps: int = 0
    ) -> list[tuple[float, Atoms]]:
        if self._assert_steps_zero:
            assert steps == 0
        self.sp_calls += 1
        self.sp_batch_sizes.append(len(atoms_list))
        out: list[tuple[float, Atoms]] = []
        for a in atoms_list:
            ra = a.copy()
            ra.arrays["forces"] = np.full((len(a), 3), self._force_value, dtype=float)
            energy = (
                float(self._sp_energy(a))
                if callable(self._sp_energy)
                else float(self._sp_energy)
            )
            out.append((energy, ra))
        return out

    def relax_neb_bands(
        self, bands: list[list[Atoms]], **kwargs: Any
    ) -> list[NebBandRelaxOutput]:
        self.neb_calls.append({"n_bands": len(bands), **kwargs})
        outs: list[NebBandRelaxOutput] = []
        for band in bands:
            imgs: list[Atoms] = []
            energies: list[float] = []
            for idx, img in enumerate(band):
                e = (
                    self._interior_energy
                    if 0 < idx < len(band) - 1
                    else self._endpoint_energy
                )
                c = img.copy()
                c.calc = SinglePointCalculator(c, energy=e)
                set_tags(c, potential_energy=e, raw_score=-e)
                imgs.append(c)
                energies.append(e)
            outs.append(
                NebBandRelaxOutput(
                    images=imgs,
                    energies=energies,
                    converged=self._converged,
                    final_fmax=self._final_fmax,
                    steps_taken=self._steps_taken,
                    force_calls=self._force_calls,
                    failed=self._failed,
                    error=self._error,
                )
            )
        return outs


def _gas_neb_cfg(**overrides) -> NebRunConfig:
    """Minimal gas-cluster NebRunConfig for parallel NEB unit tests."""
    kwargs: dict = {
        "neb_n_images": 3,
        "neb_spring_constant": 0.1,
        "neb_fmax": 0.05,
        "neb_steps": 2,
        "neb_climb": False,
        "neb_interpolation_method": "linear",
        "neb_align_endpoints": False,
        "neb_perturb_sigma": 0.0,
        "neb_interpolation_mic": False,
        "neb_tangent_method": DEFAULT_NEB_TANGENT_METHOD,
        "neb_surface_cell_remap": True,
        "neb_surface_max_lattice_shift": 1,
        "n_slab": 0,
        "n_core_mobile": None,
        "n_adsorbate_mobile": None,
        "adsorbate_fragment_lengths": None,
        "max_endpoint_mismatch": None,
        "adsorbate_definition": None,
        "connectivity_factor": None,
        "allow_cluster_fragmentation": False,
        "allow_adsorbate_surface_detachment": False,
        "enforce_adsorbate_subgraph_integrity": True,
        "system_type": "gas_cluster",
        "surface_config": None,
        "torchsim_params": {},
    }
    # Per-system-type required fields (mirrors TS_DEFAULTS_BY_SYSTEM_TYPE). Set
    # here, before kwargs.update(overrides), so individual tests can still
    # override them. Must stay in sync with NebRunConfig's required fields.
    _high_spurious = ("surface_cluster", "surface")
    _spurious = (
        12.0 if overrides.get("system_type", "gas_cluster") in _high_spurious else 8.0
    )
    _clash, _prom = CLASH_HARD_CAP_FACTOR, 0.05
    kwargs.update(
        neb_prescreen_clash_distance=_clash,
        min_saddle_prominence=_prom,
        neb_max_spurious_barrier=_spurious,
        layer_cluster_threshold_ang=0.4,
        neb_interpolation_bond_tolerance_a=0.5,
    )
    kwargs.update(overrides)
    return NebRunConfig(**kwargs)


def _prepared_search_config() -> tuple[SurfaceSystemConfig, int, int]:
    """Return a slab-search config ordered [fixed...][mobile...] plus sizes."""
    slab, _n_slab, _z_top = pt_slab(size=(2, 2, 2), vacuum=6.0)
    cfg = SurfaceSystemConfig(
        slab=slab,
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    return cfg, int(part.n_fixed), len(cfg.slab)


def _capture_pairing_minima(
    monkeypatch: pytest.MonkeyPatch,
    minima_by_formula: dict[str, list[tuple[float, Atoms]]],
) -> dict[str, Any]:
    """Stub minima loading; capture the deduped minima reaching pair selection."""
    captured: dict[str, Any] = {}

    def _fake_load(_minima_dir, composition, **_kwargs):
        captured["loaded_composition"] = list(composition)
        return dict(minima_by_formula)

    def _fake_select_pairs(minima, **_kwargs):
        captured["pairing_minima"] = list(minima)
        return []

    monkeypatch.setattr(ts_run_mod, "load_minima_by_composition", _fake_load)
    monkeypatch.setattr(ts_run_mod, "select_structure_pairs", _fake_select_pairs)
    return captured


def _run_ts_until_pairing(
    *,
    composition: list[str],
    system_type: str,
    surface_config: SurfaceSystemConfig | None,
    adsorbate_definition: AdsorbateDefinition | None,
    tmp_path,
) -> None:
    ts_run_mod.run_transition_state_search(
        composition=composition,
        system_type=system_type,  # type: ignore[arg-type]
        output_dir=str(tmp_path),
        params={"calculator": "EMT", "calculator_kwargs": {}},
        surface_config=surface_config,
        adsorbate_definition=adsorbate_definition,
        verbosity=0,
        use_torchsim=False,
        use_parallel_neb=False,
    )
