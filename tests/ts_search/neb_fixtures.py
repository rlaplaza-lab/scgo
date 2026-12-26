"""Shared NEB test helpers importable across the CPU and GPU TS test suites."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.calculators.singlepoint import SinglePointCalculator

from scgo.calculators.torchsim_neb import NebBandRelaxOutput
from scgo.constants import DEFAULT_NEB_TANGENT_METHOD
from scgo.initialization.initialization_config import CLASH_HARD_CAP_FACTOR
from scgo.metadata.atoms import set_tags
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.partition import prepare_slab_search_surface_config
from scgo.system_types import AdsorbateDefinition
from scgo.ts_search import transition_state_run as ts_run_mod
from scgo.utils.ts_runner_kwargs import NebRunConfig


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
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=6.0, orthogonal=True)
    slab.pbc = [True, True, False]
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
