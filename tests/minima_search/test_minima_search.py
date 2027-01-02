"""Tests for scgo.minima_search core orchestration."""

import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.io import read
from numpy.random import Generator

import scgo.minima_search.core as main_mod
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.metadata.atoms import set_tags
from scgo.metadata.provenance import OUTPUT_JSON_SCHEMA_VERSION
from scgo.minima_search import run_trials, scgo
from scgo.system_types import AdsorbateDefinition
from scgo.utils.helpers import is_true_minimum
from tests.helpers import (
    assert_minima_structurally_valid,
    build_pt111_slab,
    create_test_atoms,
    disconnected_gas_cluster,
    make_pt111_surface_config,
    setup_test_atoms,
)


def _call_run_trials(
    output_dir: str | Path,
    rng: Generator,
    *,
    composition: list[str] | None = None,
    global_optimizer: Any = "bh",
    gok: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[tuple[float, Atoms]]:
    """Compact test wrapper around ``run_trials`` with EMT + gas_cluster defaults."""
    eff_gok = {"niter": 1, "system_type": "gas_cluster"} if gok is None else dict(gok)
    defaults: dict[str, Any] = {
        "calculator_for_global_optimization": EMT(),
        "validate_with_hessian": False,
        "verbosity": 0,
    }
    defaults.update(kwargs)
    return run_trials(
        composition=["Pt", "Pt"] if composition is None else composition,
        global_optimizer=global_optimizer,
        global_optimizer_kwargs=eff_gok,
        output_dir=str(output_dir),
        rng=rng,
        **defaults,
    )


class TestRequireCalculator:
    """Tests for _require_calculator function."""

    def test_require_calculator_with_none(self) -> None:
        """Test that None calculator raises SCGOValidationError."""
        with pytest.raises(
            SCGOValidationError, match="calculator_for_global_optimization is required"
        ):
            main_mod._require_calculator(None)

    def test_require_calculator_with_calculator(self) -> None:
        """Test that provided calculator is returned unchanged."""
        provided_calc = EMT()
        calc = main_mod._require_calculator(provided_calc)
        assert calc is provided_calc


def _call_scgo(
    output_dir: str | Path,
    rng: Generator,
    *,
    composition: list[str] | None = None,
    global_optimizer: Any = "simple",
    gok: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[tuple[float, Atoms]]:
    defaults: dict[str, Any] = {
        "calculator_for_global_optimization": EMT(),
        "verbosity": 0,
    }
    defaults.update(kwargs)
    return scgo(
        composition=["Pt", "Pt"] if composition is None else composition,
        global_optimizer=global_optimizer,
        global_optimizer_kwargs=(
            {"niter": 1, "system_type": "gas_cluster"} if gok is None else dict(gok)
        ),
        output_dir=str(output_dir),
        rng=rng,
        **defaults,
    )


class TestScgoFunction:
    """Tests for scgo() function - single GO run orchestration."""

    @pytest.mark.parametrize(
        ("optimizer", "composition", "extra_kwargs"),
        [
            ("bh", ["Pt", "Pt", "Pt"], {"niter": 2, "niter_local_relaxation": 3}),
            (
                "ga",
                ["Pt", "Pt", "Pt"],
                {"niter": 2, "population_size": 3, "niter_local_relaxation": 3},
            ),
            ("simple", ["Pt", "Pt"], {"niter": 1}),
        ],
    )
    def test_scgo_with_optimizer(
        self,
        tmp_path: Path,
        rng: Generator,
        optimizer: Literal["bh", "ga", "simple"],
        composition: list[str],
        extra_kwargs: dict[str, Any],
    ) -> None:
        """Test scgo() across bh, ga, and simple optimizers."""
        output_dir = tmp_path / f"test_{optimizer}"
        results = _call_scgo(
            output_dir,
            rng,
            composition=composition,
            global_optimizer=optimizer,
            gok={"system_type": "gas_cluster", **extra_kwargs},
        )
        assert len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=len(composition))
        assert output_dir.exists()

    def test_scgo_requires_system_type(self, tmp_path: Path, rng: Generator) -> None:
        with pytest.raises(SCGOValidationError, match="system_type must be set"):
            _call_scgo(tmp_path / "missing_system_type", rng, gok={"niter": 1})

    def test_scgo_surface_bh_is_supported(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        surface_config = make_pt111_surface_config(
            size=(2, 2, 1),
            pbc=(True, True, False),
            adsorption_height_min=1.0,
            adsorption_height_max=2.5,
        )
        captured: dict[str, Any] = {}

        def _fake_bh_go(*, atoms: Atoms, **kwargs: Any) -> list[tuple[float, Atoms]]:
            captured["atoms"] = atoms
            captured["kwargs"] = kwargs
            return []

        monkeypatch.setitem(main_mod._ALGORITHM_REGISTRY, "bh", _fake_bh_go)

        results = _call_scgo(
            tmp_path / "surface_bh",
            rng,
            composition=["Pt", "O", "H"],
            global_optimizer="bh",
            gok={
                "niter": 1,
                "niter_local_relaxation": 1,
                "system_type": "surface_cluster_adsorbate",
                "surface_config": surface_config,
                "adsorbate_definition": AdsorbateDefinition(
                    core_symbols=["Pt"], adsorbate_symbols=["O", "H"]
                ),
                "adsorbate_fragment_template": Atoms(
                    symbols=["O", "H"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]]
                ),
            },
        )
        assert results == [] and len(captured["atoms"]) > len(surface_config.slab)

    def test_scgo_gas_adsorbate_bh_strips_init_only_kwargs(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_bh_go(*, atoms: Atoms, **kwargs: Any) -> list[tuple[float, Atoms]]:
            captured["atoms"] = atoms
            captured["kwargs"] = kwargs
            return []

        monkeypatch.setitem(main_mod._ALGORITHM_REGISTRY, "bh", _fake_bh_go)

        ads_def = AdsorbateDefinition(
            core_symbols=["Pt", "Pt"],
            adsorbate_symbols=["O"],
            adsorbate_fragment_lengths=[1],
        )
        results = _call_scgo(
            tmp_path / "gas_bh",
            rng,
            composition=["Pt", "Pt", "O"],
            global_optimizer="bh",
            gok={
                "niter": 1,
                "niter_local_relaxation": 1,
                "system_type": "gas_cluster_adsorbate",
                "adsorbate_definition": ads_def,
                "adsorbate_fragment_template": Atoms(
                    symbols=["O"], positions=[[0.0, 0.0, 0.0]]
                ),
                "vacuum": 12.0,
                "init_mode": "smart",
                "max_hierarchical_attempts": 5,
                "previous_search_glob": "**/*.db",
            },
        )
        assert results == [] and len(captured["atoms"]) == 3
        bh_kwargs = captured["kwargs"]
        assert bh_kwargs["adsorbate_definition"] == ads_def
        assert "adsorbate_fragment_template" in bh_kwargs
        for stripped in (
            "vacuum",
            "init_mode",
            "max_hierarchical_attempts",
            "previous_search_glob",
        ):
            assert stripped not in bh_kwargs

    def test_scgo_gas_adsorbate_empty_core_is_noop(
        self, tmp_path: Path, rng: Generator
    ) -> None:
        results = _call_scgo(
            tmp_path / "gas_empty_core_noop",
            rng,
            composition=["O", "H"],
            global_optimizer="ga",
            gok={
                "niter": 1,
                "population_size": 2,
                "system_type": "gas_cluster_adsorbate",
                "adsorbate_definition": AdsorbateDefinition(
                    core_symbols=[],
                    adsorbate_symbols=["O", "H"],
                    adsorbate_fragment_lengths=[2],
                ),
                "adsorbate_fragment_template": Atoms(
                    symbols=["O", "H"], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.96]]
                ),
            },
        )
        assert results == []

    @pytest.mark.parametrize("bad_opt", ["unknown", None])
    def test_scgo_invalid_optimizer_raises(
        self, tmp_path: Path, rng: Generator, bad_opt: Any
    ) -> None:
        with pytest.raises(SCGOValidationError, match="Unknown global_optimizer"):
            _call_scgo(tmp_path / "test_bad_opt", rng, global_optimizer=bad_opt)

    def test_scgo_creates_output_directory_and_adds_provenance(
        self, tmp_path: Path, rng: Generator
    ) -> None:
        from scgo.metadata.atoms import get_tag

        output_dir = tmp_path / "new_dir" / "subdir"
        run_id = "test_run_123"
        results = _call_scgo(output_dir, rng, run_id=run_id)
        assert output_dir.exists() and len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=2)
        assert all(get_tag(atoms, "run_id") == run_id for _, atoms in results)

    def test_scgo_empty_composition(self, tmp_path: Path, rng: Generator) -> None:
        with pytest.raises(SCGOValidationError, match="Composition cannot be empty"):
            _call_scgo(
                tmp_path / "test_empty",
                rng,
                composition=[],
                gok={"niter": 1},
                calculator_for_global_optimization=None,
            )


class TestRunTrials:
    """Tests for run_trials() function - single run orchestration."""

    def test_run_trials_single_run(self, tmp_path: Path, rng: Generator) -> None:
        """run_trials() runs once, creates run_*/, and places the DB at the run root."""
        composition = ["Pt", "Pt", "Pt"]
        output_dir = str(tmp_path / "trials_test")
        results = _call_run_trials(
            output_dir,
            rng,
            composition=composition,
            gok={"niter": 2, "niter_local_relaxation": 3, "system_type": "gas_cluster"},
        )
        assert len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=len(composition))
        run_dirs = [d for d in os.listdir(output_dir) if d.startswith("run_")]
        assert len(run_dirs) == 1
        run_dir = os.path.join(output_dir, run_dirs[0])
        assert os.path.exists(os.path.join(run_dir, "bh_go.db"))
        assert not os.path.exists(os.path.join(run_dir, "trial_1"))

    def test_run_trials_missing_system_type_raises(
        self, tmp_path: Path, rng: Generator
    ) -> None:
        """Test run_trials() requires system_type in global_optimizer_kwargs."""
        with pytest.raises(SCGOValidationError, match="system_type must be set"):
            _call_run_trials(
                tmp_path / "trials_missing_st",
                rng,
                gok={"niter": 1},
                calculator_for_global_optimization=None,
            )

    def test_run_trials_with_run_id(self, tmp_path: Path, rng: Generator) -> None:
        """Test run_trials() uses provided run_id."""
        output_dir = tmp_path / "trials_custom_id"
        custom_run_id = "custom_run_123"
        _call_run_trials(
            output_dir, rng, global_optimizer="simple", run_id=custom_run_id
        )
        assert (output_dir / custom_run_id).exists()

    def test_run_trials_with_ga(self, tmp_path: Path, rng: Generator) -> None:
        """Test run_trials() with genetic algorithm."""
        composition = ["Pt", "Pt", "Pt"]
        results = _call_run_trials(
            tmp_path / "trials_ga",
            rng,
            composition=composition,
            global_optimizer="ga",
            gok={
                "niter": 2,
                "population_size": 3,
                "niter_local_relaxation": 3,
                "n_jobs_population_init": 1,
                "system_type": "gas_cluster",
            },
        )
        assert len(results) >= 1
        assert_minima_structurally_valid(results, expected_n_atoms=len(composition))


def _slab_pt_adsorbate_pair(
    *, mobile_xy: tuple[float, float] = (0.1, 0.1), wrap_x: bool = False
) -> tuple[Atoms, Atoms, int]:
    """Build reference and x-wrapped slab+Pt adsorbate minima with surface metadata."""
    slab = build_pt111_slab(size=(2, 2, 1), pbc=(True, True, False))
    n_slab = len(slab)
    z0 = float(slab.get_positions()[:, 2].max()) + 2.1
    ref = slab.copy() + Atoms("Pt", positions=[[mobile_xy[0], mobile_xy[1], z0]])
    x_mob = slab.cell[0, 0] - mobile_xy[0] if wrap_x else mobile_xy[0]
    wrapped = slab.copy() + Atoms("Pt", positions=[[x_mob, mobile_xy[1], z0]])
    for atoms in (ref, wrapped):
        atoms.pbc = slab.pbc
        set_tags(
            atoms,
            run_id="run_test",
            system_type="surface_cluster",
            n_slab_atoms=n_slab,
            slab_chemical_symbols_json=list(slab.get_chemical_symbols()),
            raw_score=0.0,
        )
    return ref, wrapped, n_slab


class TestRunTrialsSurfaceAlignment:
    """Slab final minima are aligned to the lowest-energy minimum before write."""

    def test_resolve_surface_alignment_defaults(self) -> None:
        from scgo.constants import DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT
        from scgo.system_types import get_system_policy

        kwargs = main_mod._resolve_surface_alignment_kwargs(
            get_system_policy("surface_cluster")
        )
        assert kwargs == {
            "enable_cell_remap": True,
            "max_lattice_shift": DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT,
        }

    def test_resolve_surface_alignment_gas_returns_none(self) -> None:
        from scgo.system_types import get_system_policy

        assert (
            main_mod._resolve_surface_alignment_kwargs(get_system_policy("gas_cluster"))
            is None
        )

    def test_resolve_n_core_mobile_from_metadata_and_definition(self) -> None:
        atoms = Atoms("Pt2OH", positions=[[0, 0, 0], [2, 0, 0], [1, 0, 1], [1, 0, 2]])
        set_tags(atoms, n_core_atoms=2)
        assert main_mod._resolve_n_core_mobile_for_alignment(atoms, {}) == 2
        bare = Atoms("Pt2OH", positions=[[0, 0, 0], [2, 0, 0], [1, 0, 1], [1, 0, 2]])
        assert (
            main_mod._resolve_n_core_mobile_for_alignment(
                bare,
                {
                    "adsorbate_definition": AdsorbateDefinition(
                        core_symbols=["Pt", "Pt"],
                        adsorbate_symbols=["O", "H"],
                        adsorbate_fragment_lengths=[2],
                    )
                },
            )
            == 2
        )

    def test_align_slab_forwards_n_core_mobile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_align(
            _reactant: Atoms, product_positions: Any, **kwargs: Any
        ) -> tuple[np.ndarray, bool]:
            captured.update(kwargs)
            return np.asarray(product_positions, dtype=float), False

        monkeypatch.setattr(main_mod, "align_product_for_neb", _fake_align)
        ref = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2]], cell=[5, 5, 10], pbc=True)
        cand = ref.copy()
        main_mod._align_slab_minimum_to_reference(
            ref,
            cand,
            n_slab=1,
            enable_cell_remap=True,
            max_lattice_shift=1,
            n_core_mobile=1,
        )
        assert captured.get("n_core_mobile") == 1
        assert captured.get("surface_cell_remap") is True
        assert captured.get("surface_max_lattice_shift") == 1
        assert captured.get("allow_symmetry_copies") is False
        assert np.allclose(cand.get_positions(), ref.get_positions())

    def test_align_slab_does_not_apply_symmetry_copies(self) -> None:
        """GO write-out must not apply discrete symmetry copies."""
        from scgo.ts_search.neb_surface import (
            apply_inplane_symmetry,
            inplane_symmetry_operations,
            symmetry_anchor_center,
        )

        slab = build_pt111_slab(
            size=(2, 2, 1), vacuum=8.0, pbc=(True, True, False), orthogonal=False
        )
        n_slab = len(slab)
        z0 = float(slab.get_positions()[:, 2].max()) + 2.1
        ref = slab.copy() + Atoms(
            "PtPt",
            positions=[[1.0, 1.0, z0], [2.5, 1.0, z0]],
        )
        mats = [
            rot
            for rot, tau in inplane_symmetry_operations(ref, n_slab=n_slab)
            if float(np.linalg.norm(tau)) <= 1e-6
        ]
        center = symmetry_anchor_center(ref, n_slab=n_slab)
        assert len(mats) > 1 and center is not None
        mobile_mask = np.zeros(len(ref), dtype=bool)
        mobile_mask[n_slab:] = True
        anchor_mask = np.zeros(len(ref), dtype=bool)
        anchor_mask[:n_slab] = True
        cand = ref.copy()
        cand.set_positions(
            apply_inplane_symmetry(
                ref.get_positions(),
                mats[1],
                center=center,
                mobile_mask=mobile_mask,
                anchor_mask=anchor_mask,
                ref_pos=ref.get_positions(),
            ),
            apply_constraint=False,
        )
        main_mod._align_slab_minimum_to_reference(
            ref,
            cand,
            n_slab=n_slab,
            enable_cell_remap=True,
            max_lattice_shift=1,
        )
        disp = np.linalg.norm(
            cand.get_positions()[n_slab:] - ref.get_positions()[n_slab:], axis=1
        )
        assert float(np.max(disp)) > 0.5

    def test_run_trials_aligns_slab_final_minima_to_best(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref, wrapped, _n_slab = _slab_pt_adsorbate_pair(wrap_x=True)
        align_calls = 0

        def _fake_scgo(**_kwargs: Any) -> list[tuple[float, Atoms]]:
            return [(-1.0, ref), (-0.5, wrapped)]

        monkeypatch.setattr(main_mod, "scgo", _fake_scgo)

        orig_align = main_mod._align_slab_minimum_to_reference

        def _spy_align(reference: Atoms, candidate: Atoms, **kwargs: Any) -> None:
            nonlocal align_calls
            align_calls += 1
            orig_align(reference, candidate, **kwargs)

        monkeypatch.setattr(main_mod, "_align_slab_minimum_to_reference", _spy_align)

        cfg = make_pt111_surface_config(size=(2, 2, 1), fix_all_slab_atoms=True)
        output_dir = str(tmp_path / "slab_align")
        _call_run_trials(
            output_dir,
            rng,
            composition=["Pt"],
            global_optimizer="simple",
            gok={"niter": 1, "system_type": "surface_cluster", "surface_config": cfg},
            tag_final_minima=False,
        )

        assert align_calls == 1
        xyz_dir = os.path.join(output_dir, "final_unique_minima")
        written = sorted(f for f in os.listdir(xyz_dir) if f.endswith(".xyz"))
        assert len(written) == 2
        best_written = read(os.path.join(xyz_dir, written[0]))
        second_written = read(os.path.join(xyz_dir, written[1]))
        assert isinstance(best_written, Atoms)
        assert isinstance(second_written, Atoms)
        disp = second_written.get_positions() - best_written.get_positions()
        assert abs(float(disp[-1, 0])) < 0.5

    def test_run_trials_gas_skips_slab_alignment(
        self, tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        atoms = create_test_atoms(["Pt", "Pt"])
        set_tags(atoms, run_id="run_test", system_type="gas_cluster")
        align_calls = 0

        def _fake_scgo(**_kwargs: Any) -> list[tuple[float, Atoms]]:
            return [(-1.0, atoms)]

        monkeypatch.setattr(main_mod, "scgo", _fake_scgo)

        def _spy_align(*_args: Any, **_kwargs: Any) -> None:
            nonlocal align_calls
            align_calls += 1

        monkeypatch.setattr(main_mod, "_align_slab_minimum_to_reference", _spy_align)

        _call_run_trials(
            tmp_path / "gas_no_align",
            rng,
            global_optimizer="simple",
            tag_final_minima=False,
        )

        assert align_calls == 0


class TestWriteResultsSummary:
    """Tests for _write_results_summary function."""

    def test_write_results_summary_creates_file(self, tmp_path: Path) -> None:
        """Test _write_results_summary creates summary file."""
        output_dir = str(tmp_path / "summary_test")
        os.makedirs(output_dir, exist_ok=True)

        # Create some dummy results
        atoms1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]])
        setup_test_atoms(atoms1)
        atoms2 = Atoms("Pt3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.165, 0]])
        setup_test_atoms(atoms2)

        results = [(-10.0, atoms1), (-15.0, atoms2)]

        sample_params = {"global_optimizer": "bh"}
        main_mod._write_results_summary(
            output_dir=output_dir,
            final_minima=results,
            composition_str="Pt5",
            run_id="test_run_123",
            params=sample_params,
        )

        summary_file = os.path.join(output_dir, "results_summary.json")
        assert os.path.exists(summary_file)

        # Verify content
        with open(summary_file) as f:
            summary = json.load(f)

        assert "composition" in summary
        assert summary["composition"] == "Pt5"
        assert "total_unique_minima" in summary
        assert summary["total_unique_minima"] == 2
        assert summary["params"] == sample_params
        assert summary["run_metadata_relpath"] == "test_run_123/metadata.json"
        assert summary["schema_version"] == 4
        assert summary["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
        assert isinstance(summary.get("scgo_version"), str) and summary["scgo_version"]
        assert (
            isinstance(summary.get("python_version"), str) and summary["python_version"]
        )
        assert isinstance(summary.get("created_at"), str) and summary["created_at"]

    def test_write_results_summary_empty_results(self, tmp_path: Path) -> None:
        """Test _write_results_summary handles empty results."""
        output_dir = str(tmp_path / "summary_empty")
        os.makedirs(output_dir, exist_ok=True)

        main_mod._write_results_summary(
            output_dir=output_dir,
            final_minima=[],
            composition_str="Pt2",
            run_id="test_run_empty",
            params=None,
        )

        summary_file = os.path.join(output_dir, "results_summary.json")
        assert os.path.exists(summary_file)

        with open(summary_file) as f:
            summary = json.load(f)

        assert summary["total_unique_minima"] == 0
        assert summary["params"] is None
        assert summary["run_metadata_relpath"] == "test_run_empty/metadata.json"
        assert summary["schema_version"] == OUTPUT_JSON_SCHEMA_VERSION
        assert isinstance(summary.get("scgo_version"), str) and summary["scgo_version"]


def test_scgo_ga_delegates_to_ga_go(
    monkeypatch: pytest.MonkeyPatch, rng: Generator, tmp_path: Path
) -> None:
    """Unified GA path in scgo() calls ga_go."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    called = {"ga": False}

    def fake_ga_go(**kwargs: Any) -> list[tuple[float, Atoms]]:
        _ = kwargs
        called["ga"] = True
        return [(-1.0, atoms.copy())]

    monkeypatch.setattr(main_mod, "ga_go", fake_ga_go)

    results = scgo(
        composition=["H", "H"],
        global_optimizer="ga",
        global_optimizer_kwargs={
            "niter": 1,
            "population_size": 2,
            "system_type": "gas_cluster",
        },
        output_dir=str(tmp_path / "ga_delegate"),
        rng=rng,
        calculator_for_global_optimization=EMT(),
        verbosity=0,
    )

    assert called["ga"] is True
    assert len(results) == 1
    assert results[0][0] == pytest.approx(-1.0)
    assert results[0][1].get_chemical_symbols() == ["H", "H"]


def test_run_trials_backfills_run_id_before_xyz_filename(
    monkeypatch: pytest.MonkeyPatch, rng: Generator, tmp_path: Path
) -> None:
    """Exported XYZ filename must carry the run_id even when scgo returns untagged atoms."""
    untagged = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    monkeypatch.setattr(main_mod, "scgo", lambda **_kw: [(-2.0, untagged.copy())])

    output_dir = tmp_path / "Pt2_searches"
    run_id = "run_20260101_120000_000001"
    minima = _call_run_trials(
        output_dir, rng, tag_final_minima=False, run_id=run_id, clean=True
    )
    assert len(minima) == 1
    xyz_files = list((output_dir / "final_unique_minima").glob("*.xyz"))
    assert len(xyz_files) == 1
    assert run_id in xyz_files[0].name
    assert "_unknown.xyz" not in xyz_files[0].name


def test_sanitize_global_optimizer_kwargs_for_metadata_surface_config() -> None:
    """surface_config must not embed ASE Atoms in JSON metadata."""
    cfg = make_pt111_surface_config(
        size=(2, 2, 1),
        adsorption_height_min=1.0,
        adsorption_height_max=2.0,
    )
    slab = cfg.slab
    raw = {"niter": 1, "surface_config": cfg, "relaxer": object()}
    clean = main_mod._sanitize_global_optimizer_kwargs_for_metadata(raw)
    assert "relaxer" not in clean
    assert isinstance(clean["surface_config"], dict)
    assert clean["surface_config"]["present"] is True
    assert clean["surface_config"]["n_slab_atoms"] == len(slab)
    assert clean["surface_config"]["slab_chemical_symbols"] == list(
        slab.get_chemical_symbols()
    )
    assert clean["surface_config"]["surface_normal_axis"] == 2
    assert clean["surface_config"]["fix_all_slab_atoms"] is True
    assert clean["surface_config"]["n_fix_bottom_slab_layers"] is None
    assert clean["surface_config"]["n_relax_top_slab_layers"] is None
    assert clean["surface_config"]["adsorption_height_min"] == 1.0
    assert clean["surface_config"]["adsorption_height_max"] == 2.0
    assert clean["surface_config"]["comparator_use_mic"] is True
    assert clean["surface_config"]["cluster_init_vacuum"] == 8.0
    assert clean["surface_config"]["init_mode"] == "smart"
    assert clean["surface_config"]["max_placement_attempts"] == 200


def test_run_trials_passes_hessian_params_to_is_true_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    """Preset Hessian knobs must reach is_true_minimum when validation is enabled."""
    captured: dict[str, object] = {}

    def _fake_is_true_minimum(*, atoms: Atoms, calculator: Any, **kwargs: Any) -> bool:
        _ = (atoms, calculator)
        captured.update(kwargs)
        return True

    monkeypatch.setattr(main_mod, "is_true_minimum", _fake_is_true_minimum)

    def _fake_scgo(*_args: Any, **_kwargs: Any) -> list[tuple[float, Atoms]]:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
        atoms.calc = EMT()
        energy = float(atoms.get_potential_energy())
        return [(energy, atoms)]

    monkeypatch.setattr(main_mod, "scgo", _fake_scgo)
    monkeypatch.setattr(
        main_mod, "filter_unique_minima", lambda candidates, *_args, **_kw: candidates
    )

    _call_run_trials(
        tmp_path / "searches",
        rng,
        validate_with_hessian=True,
        check_hessian=False,
        fmax_threshold=0.02,
        imag_freq_threshold=25.0,
        clean=True,
    )

    assert captured.get("check_hessian") is False
    assert captured.get("fmax_threshold") == 0.02
    assert captured.get("imag_freq_threshold") == 25.0


def test_run_trials_dedupe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rng: Generator
) -> None:
    captured: dict[str, Any] = {}

    def _fake_scgo(*_args: Any, **_kwargs: Any) -> list[tuple[float, Atoms]]:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
        atoms.calc = EMT()
        return [(float(atoms.get_potential_energy()), atoms)]

    monkeypatch.setattr(main_mod, "scgo", _fake_scgo)

    def _spy_filter(
        candidates: list[tuple[float, Atoms]],
        energy_tolerance: Any = None,
        *,
        n_top: int,
        comparer: Any = None,
        **kwargs: Any,
    ) -> list[tuple[float, Atoms]]:
        _ = kwargs
        captured["energy_tolerance"] = energy_tolerance
        captured["comparer"] = comparer
        captured["n_top"] = n_top
        return candidates

    monkeypatch.setattr(main_mod, "filter_unique_minima", _spy_filter)

    _call_run_trials(
        tmp_path / "searches",
        rng,
        global_optimizer="ga",
        gok={
            "niter": 1,
            "system_type": "gas_cluster",
            "energy_tolerance": 0.05,
            "comparator_tol": 0.02,
            "comparator_pair_cor_max": 0.4,
            "comparator_n_top": 1,
        },
        clean=True,
        search_mobile_count=2,
    )

    assert captured["energy_tolerance"] == pytest.approx(0.05)
    assert captured["comparer"] is not None
    assert captured["comparer"].tol == pytest.approx(0.02)
    assert captured["comparer"].pair_cor_max == pytest.approx(0.4)
    assert captured["n_top"] == 1


@pytest.mark.parametrize(
    ("search_mobile_count", "expected_n_top"),
    [(5, 5), (None, 3)],
)
def test_run_trials_dedupe_n_top_override_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rng: Generator,
    search_mobile_count: int | None,
    expected_n_top: int,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_scgo(*_args: Any, **_kwargs: Any) -> list[tuple[float, Atoms]]:
        atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
        atoms.calc = EMT()
        return [(float(atoms.get_potential_energy()), atoms)]

    monkeypatch.setattr(main_mod, "scgo", _fake_scgo)

    def _spy_filter(
        candidates: list[tuple[float, Atoms]],
        _energy_tolerance: Any = None,
        *,
        n_top: int,
        **kwargs: Any,
    ) -> list[tuple[float, Atoms]]:
        _ = kwargs
        captured["n_top"] = n_top
        return candidates

    monkeypatch.setattr(main_mod, "filter_unique_minima", _spy_filter)

    extra_kw: dict[str, Any] = {}
    if search_mobile_count is not None:
        extra_kw["search_mobile_count"] = search_mobile_count

    _call_run_trials(
        tmp_path / "searches",
        rng,
        composition=["Pt", "Pt", "Pt"],
        clean=True,
        **extra_kw,
    )

    assert captured["n_top"] == expected_n_top


class _FakeExecutor:
    """Shared fake ProcessPoolExecutor for parallel validation unit tests."""

    def __init__(
        self,
        *,
        init_exc: Exception | None = None,
        future_exc: Exception | None = None,
        on_init: Any = None,
    ) -> None:
        self._future_exc = future_exc
        if on_init is not None:
            on_init()
        if init_exc is not None:
            raise init_exc

    def __enter__(self) -> "_FakeExecutor":
        return self

    def __exit__(self, *_a: Any) -> Literal[False]:
        return False

    def submit(self, fn: Any, payload: Any) -> Any:
        exc = self._future_exc

        class _Future:
            def result(self) -> Any:
                if exc is not None:
                    raise exc
                return fn(payload)

        return _Future()


class TestValidateCandidatesParallel:
    """Tests for parallel candidate validation and sequential fallback."""

    def _payloads(
        self, n: int = 4
    ) -> list[tuple[float, Atoms, float, bool, float | str]]:
        return [(float(i), Atoms("Pt2"), 0.1, False, 0.0) for i in range(n)]

    def test_single_worker_skips_parallel(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = {"init": False}
        monkeypatch.setattr(
            main_mod,
            "ProcessPoolExecutor",
            lambda *_a, **_k: _FakeExecutor(
                on_init=lambda: called.__setitem__("init", True)
            ),
        )
        ok, minima = main_mod._validate_candidates_parallel(EMT(), self._payloads(), 1)
        assert ok is False and minima == [] and called["init"] is False

    @pytest.mark.parametrize(
        "exc_factory",
        [
            lambda: __import__("pickle").PicklingError("not picklable"),
            lambda: __import__(
                "concurrent.futures.process", fromlist=["BrokenProcessPool"]
            ).BrokenProcessPool("worker died"),
        ],
        ids=["pickling_error", "broken_pool"],
    )
    def test_fallback_on_pool_startup_error(
        self, monkeypatch: pytest.MonkeyPatch, exc_factory: Any
    ) -> None:
        monkeypatch.setattr(
            main_mod,
            "ProcessPoolExecutor",
            lambda *_a, **_k: _FakeExecutor(init_exc=exc_factory()),
        )
        ok, minima = main_mod._validate_candidates_parallel(EMT(), self._payloads(), 2)
        assert ok is False and minima == []

    def test_parallel_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            main_mod, "ProcessPoolExecutor", lambda *_a, **_k: _FakeExecutor()
        )
        monkeypatch.setattr(
            main_mod, "_validate_minimum_worker", lambda p: (p[0], p[1])
        )
        ok, minima = main_mod._validate_candidates_parallel(EMT(), self._payloads(), 2)
        assert ok is True and {e for e, _ in minima} == {0.0, 1.0, 2.0, 3.0}

    @pytest.mark.parametrize(
        "worker_exc",
        [
            SCGORuntimeError("worker calc uninitialized"),
            RuntimeError("CUDA in fork"),
        ],
    )
    def test_parallel_validation_falls_back_on_worker_errors(
        self, monkeypatch: pytest.MonkeyPatch, worker_exc: Exception
    ) -> None:
        """SCGORuntimeError or 100% worker failures trigger sequential fallback."""
        monkeypatch.setattr(
            main_mod,
            "ProcessPoolExecutor",
            lambda *_a, **_k: _FakeExecutor(future_exc=worker_exc),
        )
        ok, res = main_mod._validate_candidates_parallel(
            EMT(), self._payloads(3), n_workers=2
        )
        assert ok is False and res == []


def test_is_true_minimum_propagates_scgo_runtime_error() -> None:
    """SCGORuntimeError during Hessian check must propagate instead of returning False."""
    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])

    class _AnalyticalBoomCalc(EMT):
        def get_forces(self, atoms: Atoms | None = None, **kwargs: Any) -> np.ndarray:
            n = len(atoms) if atoms is not None else 2
            return np.zeros((n, 3), dtype=float)

        def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
            raise SCGORuntimeError("worker calc uninitialized")

    with pytest.raises(SCGORuntimeError, match="worker calc uninitialized"):
        is_true_minimum(
            atoms,
            _AnalyticalBoomCalc(),
            fmax_threshold=0.05,
            check_hessian=True,
        )

    class _FdBoomCalc(EMT):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        def get_forces(self, atoms: Atoms | None = None, **kwargs: Any) -> np.ndarray:
            self._calls += 1
            if self._calls == 1:
                n = len(atoms) if atoms is not None else 2
                return np.zeros((n, 3), dtype=float)
            raise SCGORuntimeError("fd worker failure")

    with pytest.raises(SCGORuntimeError, match="fd worker failure"):
        is_true_minimum(
            atoms,
            _FdBoomCalc(),
            fmax_threshold=0.05,
            check_hessian=True,
        )


def _prepared_slab_search_config() -> tuple[Any, int, int]:
    """Return a prepared slab-search config plus (n_fixed, n_full)."""
    from scgo.surface.partition import prepare_slab_search_surface_config

    cfg = make_pt111_surface_config(
        size=(2, 2, 3),
        fix_all_slab_atoms=False,
        n_relax_top_slab_layers=1,
        comparator_use_mic=True,
    )
    cfg, part = prepare_slab_search_surface_config(cfg)
    return cfg, int(part.n_fixed), len(cfg.slab)


def _slab_adsorbate_candidate(
    cfg: Any, n_fixed: int, n_full: int, *, migrate_sheet: bool
) -> Atoms:
    """Build a slab + OH candidate; optionally sink part of the mobile sheet."""
    atoms = cfg.slab.copy()
    pos = atoms.get_positions()
    if migrate_sheet:
        pos[n_fixed : n_fixed + 2, 2] -= 7.5
        atoms.set_positions(pos)
    anchor = pos[n_full - 1]
    atoms += Atoms(
        "OH",
        positions=[
            [anchor[0], anchor[1], anchor[2] + 1.6],
            [anchor[0], anchor[1], anchor[2] + 2.56],
        ],
    )
    return atoms


def test_final_structural_gate_honors_n_slab_deposit() -> None:
    """Backstop gate drops a migrated mobile top slab layer even when n_slab_deposit=None.

    For ``surface_adsorbate`` with mobile top slab layers
    (``fix_all_slab_atoms=False``), the gate infers the fixed prefix when
    ``n_slab_deposit=None`` so sheet atoms sinking below the fixed-stack top are
    still dropped. When ``fix_all_slab_atoms=True`` and ``n_slab_deposit=None``,
    all slab atoms belong to the unchecked frozen prefix and the candidate is kept.
    """
    from dataclasses import replace

    cfg, n_fixed, n_full = _prepared_slab_search_config()

    ads_def = AdsorbateDefinition(
        core_symbols=[],
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    gate_kwargs = {
        "system_type": "surface_adsorbate",
        "adsorbate_definition": ads_def,
    }
    good = (-0.1, _slab_adsorbate_candidate(cfg, n_fixed, n_full, migrate_sheet=False))
    bad = (0.1, _slab_adsorbate_candidate(cfg, n_fixed, n_full, migrate_sheet=True))

    kept_with_deposit = main_mod._gate_structurally_valid_candidates(
        [good, bad],
        "surface_adsorbate",
        cfg,
        n_full,
        gate_kwargs,
        None,
        n_slab_deposit=n_fixed,
    )
    assert sorted(e for e, _ in kept_with_deposit) == [-0.1]

    # With mobile top slab layers (fix_all_slab_atoms=False), omitting
    # n_slab_deposit still validates the mobile slab prefix.
    kept_mobile_without_deposit = main_mod._gate_structurally_valid_candidates(
        [good, bad],
        "surface_adsorbate",
        cfg,
        n_full,
        gate_kwargs,
        None,
        n_slab_deposit=None,
    )
    assert sorted(e for e, _ in kept_mobile_without_deposit) == [-0.1]

    # With a fully fixed slab (fix_all_slab_atoms=True), the gate runs only
    # the full-slab adsorbate check.
    cfg_fixed = replace(cfg, fix_all_slab_atoms=True, n_relax_top_slab_layers=None)
    kept_fixed_without_deposit = main_mod._gate_structurally_valid_candidates(
        [good, bad],
        "surface_adsorbate",
        cfg_fixed,
        n_full,
        gate_kwargs,
        None,
        n_slab_deposit=None,
    )
    assert sorted(e for e, _ in kept_fixed_without_deposit) == [-0.1, 0.1]


@pytest.mark.slow
def test_bh_surface_gates_accept_conforming_trials(
    tmp_path: Path, rng: Generator
) -> None:
    """BH smoke on a slab-search surface: conforming trials pass the gates."""
    from ase.calculators.emt import EMT

    from scgo.algorithms.basinhopping_go import bh_go

    cfg, n_fixed, _n_full = _prepared_slab_search_config()
    atoms = cfg.slab.copy()
    atoms.calc = EMT()

    minima = bh_go(
        atoms,
        output_dir=str(tmp_path / "bh_surface"),
        niter=1,
        temperature=0.0,
        dr=0.15,
        niter_local_relaxation=3,
        system_type="surface",
        surface_config=cfg,
        verbosity=0,
        rng=rng,
    )
    assert len(minima) >= 1
    ref_fixed_pos = cfg.slab.get_positions()[:n_fixed]
    for energy, st in minima:
        probe = st.copy()
        probe.calc = EMT()
        assert np.isfinite(energy) and energy == pytest.approx(
            float(probe.get_potential_energy()), abs=1e-3
        )
        assert len(st) == len(cfg.slab)
        assert np.allclose(st.get_positions()[:n_fixed], ref_fixed_pos, atol=1e-6)


@pytest.mark.parametrize(
    "bad_run_id",
    ["", "   ", ".", "..", "../escape", "a/b", r"a\b", "bad\x00id"],
)
def test_run_trials_rejects_traversal_run_id_without_creating_dirs(
    tmp_path: Path, rng: Generator, bad_run_id: str
) -> None:
    """run_trials rejects unsafe run_id values before creating any directory."""
    output_dir = tmp_path / "Pt2_searches"
    with pytest.raises(SCGOValidationError, match="Invalid run_id"):
        _call_run_trials(
            output_dir, rng, global_optimizer="simple", run_id=bad_run_id, clean=True
        )
    assert not output_dir.exists()


def test_run_trials_sanitizes_db_sourced_atoms_run_id(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DB-sourced provenance run_id with path traversal cannot escape final_unique_minima."""
    from scgo.metadata.atoms import set_tags

    atoms = Atoms("Pt2", positions=[[0, 0, 0], [0, 0, 2.5]])
    set_tags(atoms, raw_score=-1.0, run_id="../../escape")

    monkeypatch.setattr(main_mod, "scgo", lambda **kw: [(-1.0, atoms.copy())])

    output_dir = tmp_path / "Pt2_searches"
    _call_run_trials(
        output_dir,
        rng,
        global_optimizer="simple",
        tag_final_minima=False,
        run_id="run_safe",
        clean=True,
    )

    final_dir = output_dir / "final_unique_minima"
    xyz_files = list(final_dir.glob("*.xyz"))
    assert len(xyz_files) == 1
    assert xyz_files[0].resolve().is_relative_to(final_dir.resolve())
    assert ".." not in xyz_files[0].name
    assert not (tmp_path / "escape").exists()


def test_run_trials_invalid_global_optimizer_leaves_no_orphan_dir(
    tmp_path: Path, rng: Generator
) -> None:
    """Unknown global_optimizer fails before creating run_output_dir or metadata.json."""
    output_dir = tmp_path / "Pt2_searches"
    with pytest.raises(SCGOValidationError, match="Unknown global_optimizer"):
        _call_run_trials(
            output_dir,
            rng,
            global_optimizer="not_an_optimizer",
            run_id="run_orphan_check",
            clean=True,
        )
    assert not output_dir.exists()


def test_run_trials_zero_minima_prunes_stale_xyz_and_uses_metadata_formula(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0-minima runs remove stale final_unique_minima/*.xyz and record non-empty formula."""
    import json

    from scgo.surface import make_defected_graphite_surface_config

    surface_config = make_defected_graphite_surface_config(
        slab_layers=2, slab_repeat_xy=1, n_vacancies=1, seed=0
    )
    output_dir = tmp_path / "defected_graphite_searches"
    final_dir = output_dir / "final_unique_minima"
    final_dir.mkdir(parents=True)
    stale = final_dir / "defected_graphite_minimum_01_run_old.xyz"
    stale.write_text("stale\n")

    monkeypatch.setattr(main_mod, "scgo", lambda **kw: [])

    result = _call_run_trials(
        output_dir,
        rng,
        composition=[],
        global_optimizer="ga",
        gok={
            "niter": 1,
            "niter_local_relaxation": 1,
            "population_size": 2,
            "system_type": "surface",
            "surface_config": surface_config,
        },
        run_id="run_empty_slab",
        clean=True,
    )

    assert result == []
    assert not stale.exists()
    summary = json.loads((output_dir / "results_summary.json").read_text())
    assert summary["composition"] == "defected_graphite"


@pytest.mark.slow
def test_create_surface_initialized_atoms_large_hopg_slab_over_118_atoms(
    rng: Generator,
) -> None:
    """_create_surface_initialized_atoms must use atomic numbers (not atom indices) for blmin."""
    from scgo.surface import make_graphite_surface_config

    surface_config = make_graphite_surface_config()
    n_slab = len(surface_config.slab)
    assert n_slab == 150  # n_slab + n_top = 152 >= len(covalent_radii) == 119

    atoms = main_mod._create_surface_initialized_atoms(
        composition=["Pt", "Pt"],
        surface_config=surface_config,
        rng=rng,
        system_type="surface_cluster",
    )
    assert len(atoms) == n_slab + 2
    assert atoms.get_chemical_symbols()[:n_slab] == ["C"] * n_slab
    assert atoms.get_chemical_symbols()[n_slab:] == ["Pt", "Pt"]
    assert np.all(np.isfinite(atoms.get_positions()))


def _connected_cu3() -> Atoms:
    """Cu3 triangle — stable and connected under EMT relaxation."""
    return Atoms(
        "Cu3",
        positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )


def test_run_trials_final_gate_drops_fragmented_candidate(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    connected = _connected_cu3()
    disconnected = disconnected_gas_cluster()

    monkeypatch.setitem(
        main_mod._ALGORITHM_REGISTRY,
        "bh",
        lambda *_args, **_kwargs: [(0.0, connected.copy()), (5.0, disconnected)],
    )
    monkeypatch.setattr(
        "scgo.minima_search.core.filter_unique_minima",
        lambda unfiltered, *_a, **_kw: list(unfiltered),
    )

    results = _call_run_trials(
        tmp_path / "trials_gate",
        rng,
        composition=["Cu", "Cu", "Cu"],
        gok={"niter": 1, "niter_local_relaxation": 3, "system_type": "gas_cluster"},
    )

    assert len(results) == 1
    surviving = results[0][1]
    assert len(surviving) == 3


def test_run_trials_invalid_lower_energy_does_not_shadow_valid_minimum(
    tmp_path: Path, rng: Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Structural gate runs before dedupe so an invalid lower-energy hit cannot shadow a valid minimum."""
    valid = _connected_cu3()
    invalid = disconnected_gas_cluster()
    seen_by_dedupe: list[float] = []

    monkeypatch.setitem(
        main_mod._ALGORITHM_REGISTRY,
        "bh",
        lambda *_args, **_kwargs: [(-10.0, invalid), (-9.99, valid)],
    )

    def _dedupe_keep_lowest_only(
        unfiltered: list[tuple[float, Atoms]], *_args: Any, **_kwargs: Any
    ) -> list[tuple[float, Atoms]]:
        seen_by_dedupe.extend(e for e, _ in unfiltered)
        ordered = sorted(unfiltered, key=lambda item: item[0])
        return ordered[:1]

    monkeypatch.setattr(
        "scgo.minima_search.core.filter_unique_minima", _dedupe_keep_lowest_only
    )

    results = _call_run_trials(
        tmp_path / "trials_shadow",
        rng,
        composition=["Cu", "Cu", "Cu"],
        gok={"niter": 1, "niter_local_relaxation": 3, "system_type": "gas_cluster"},
    )

    assert seen_by_dedupe == [-9.99]
    assert len(results) == 1
    assert results[0][0] == pytest.approx(-9.99)


def test_final_gate_honors_top_level_connectivity_factor() -> None:
    """``connectivity_factor`` applies at the dump-time structural gate."""
    from scgo.initialization.atomic_radii import get_covalent_radius
    from scgo.minima_search.core import _gate_structurally_valid_candidates

    r = get_covalent_radius("Pt")
    d = (r + r) * 1.7
    loose = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [d, 0.0, 0.0]],
        cell=[30.0, 30.0, 30.0],
        pbc=False,
    )
    candidates = [(0.0, loose)]

    dropped = _gate_structurally_valid_candidates(
        candidates,
        "gas_cluster",
        None,
        None,
        {},
        None,
        verbosity=0,
    )
    assert dropped == []

    kept = _gate_structurally_valid_candidates(
        candidates,
        "gas_cluster",
        None,
        None,
        {"connectivity_factor": 2.0},
        None,
        verbosity=0,
    )
    assert len(kept) == 1

    kept_dict = _gate_structurally_valid_candidates(
        candidates,
        "gas_cluster",
        None,
        None,
        {"connectivity_factor": {"Pt": 2.0}},
        None,
        verbosity=0,
    )
    assert len(kept_dict) == 1


def test_parallel_hessian_sequential_retry_preserves_ascending_energy_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Candidates retried sequentially after partial parallel failure keep ascending energy order."""
    candidates = [
        (energy, Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]))
        for energy in (-4.0, -3.0, -2.0, -1.0)
    ]
    recorded_failed: list[int] = []

    def _fake_parallel(
        _calc: Any,
        payloads: list[tuple[float, Atoms, float, bool, float | str]],
        _n_workers: int,
        *,
        failed_indices_out: list[int] | None = None,
    ) -> tuple[bool, list[tuple[float, Atoms]]]:
        assert failed_indices_out is not None
        failed_indices_out.append(0)
        recorded_failed.extend(failed_indices_out)
        return True, [(p[0], p[1]) for p in payloads[1:]]

    monkeypatch.setattr(main_mod, "_validate_candidates_parallel", _fake_parallel)
    monkeypatch.setattr(main_mod, "is_true_minimum", lambda **_kw: True)

    results = main_mod._validate_candidates_with_hessian(
        candidates,
        calculator=EMT(),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold="auto",
        validation_n_jobs=2,
        output_dir=str(tmp_path / "retry_order"),
        verbosity=0,
    )
    assert recorded_failed == [0]
    assert [e for e, _ in results] == [-4.0, -3.0, -2.0, -1.0]
    assert not (tmp_path / "retry_order" / "validation").exists()


def test_run_trials_zero_fmax_and_high_energy_log_label(
    tmp_path: Path,
    rng: Generator,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """fmax=0.0 is preserved (not overwritten by fmax_threshold) and high_energy log is accurate."""
    import logging

    a1 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    a2 = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.9, 0.0, 0.0]])
    set_tags(a1, raw_score=1.0)
    set_tags(a2, raw_score=3.0)
    monkeypatch.setattr(main_mod, "scgo", lambda **_kw: [(-3.0, a2), (-1.0, a1)])
    seen_fmax: list[float] = []
    orig_etol = main_mod.resolve_energy_tolerance

    def _spy_etol(raw: Any, *, fmax: float = 0.05, n_mobile: int = 1) -> float:
        seen_fmax.append(fmax)
        return orig_etol(raw, fmax=fmax, n_mobile=n_mobile)

    monkeypatch.setattr(main_mod, "resolve_energy_tolerance", _spy_etol)

    with caplog.at_level(logging.INFO, logger="scgo.minima_search.core"):
        _call_run_trials(
            tmp_path / "high_e",
            rng,
            gok={
                "niter": 1,
                "system_type": "gas_cluster",
                "fmax": 0.0,
                "fitness_strategy": "high_energy",
            },
            tag_final_minima=False,
            verbosity=1,
            clean=True,
        )
    assert seen_fmax == [0.0]
    msgs = [r.getMessage() for r in caplog.records]
    assert any("Top-ranked structure potential energy (high_energy)" in m for m in msgs)
    assert not any("Best potential energy:" in m for m in msgs)


@pytest.mark.parametrize(
    ("global_optimizer", "gok", "match"),
    [
        pytest.param(
            "simple",
            {"system_type": "surface_cluster"},
            "requires surface_config",
            id="missing_surface_config",
        ),
        pytest.param(
            "simple",
            {"system_type": "gas_cluster", "fitness_strategy": "not_a_strategy"},
            "fitness_strategy",
            id="invalid_fitness_strategy",
        ),
        pytest.param(
            123,
            {"system_type": "gas_cluster"},
            "Unknown global_optimizer",
            id="non_string_optimizer",
        ),
    ],
)
def test_run_trials_preflight_validation_leaves_no_orphan_dir(
    tmp_path: Path,
    rng: Generator,
    global_optimizer: Any,
    gok: dict[str, Any],
    match: str,
) -> None:
    """Pre-flight validation fails before creating run directories or metadata."""
    output_dir = tmp_path / "orphan_check"
    with pytest.raises(SCGOValidationError, match=match):
        _call_run_trials(
            output_dir,
            rng,
            global_optimizer=global_optimizer,
            gok=gok,
            clean=True,
        )
    assert not output_dir.exists()


def test_run_trials_input_validation_errors(rng: Generator) -> None:
    """run_trials rejects invalid output_dir, rng, and verbosity."""
    with pytest.raises(
        SCGOValidationError, match="output_dir must be a non-empty string"
    ):
        run_trials(["Pt"], "ga", {"system_type": "gas_cluster"}, "", rng)
    with pytest.raises(
        SCGOValidationError, match="rng must be a numpy.random.Generator"
    ):
        run_trials(["Pt"], "ga", {"system_type": "gas_cluster"}, "out", None)  # type: ignore[arg-type]
    with pytest.raises(
        SCGOValidationError, match="Invalid verbosity level: 5. Must be 0, 1, 2, or 3"
    ):
        run_trials(
            ["Pt"], "ga", {"system_type": "gas_cluster"}, "out", rng, verbosity=5
        )


def test_simple_optimizer_strips_go_only_kwargs(tmp_path: Path, rng: Generator) -> None:
    """Direct scgo/run_trials with global_optimizer='simple' strips fitness/core kwargs."""
    results = _call_run_trials(
        tmp_path / "simple_strip",
        rng,
        composition=["Pt", "Pt"],
        global_optimizer="simple",
        gok={
            "system_type": "gas_cluster",
            "fitness_strategy": "low_energy",
            "freeze_core_geometry": False,
            "reference_core": None,
            "niter_local_relaxation": 5,
        },
        tag_final_minima=False,
        clean=True,
    )
    assert len(results) == 1


def test_discover_matching_other_dbs_skips_unresolvable_run_id(
    tmp_path: Path,
) -> None:
    """Paths without a resolvable run_id are excluded from prior DB discovery."""
    from scgo.database.registry import get_registry
    from tests.helpers import write_minima_db

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    stray_db = write_minima_db(tmp_path / "stray.db", [(atoms, 1.0)])
    prior_db = write_minima_db(
        tmp_path / "run_20260101_000001_000001" / "ga_go.db", [(atoms, 1.0)]
    )

    reg = get_registry(tmp_path)
    reg.clear()
    reg.register_database(stray_db, composition=["Pt", "Pt"], run_id="run_stray")
    reg.register_database(
        prior_db,
        composition=["Pt", "Pt"],
        run_id="run_20260101_000001_000001",
    )

    current_dbs, prior_dbs, run_id_by_path = main_mod._discover_matching_other_dbs(
        tmp_path,
        run_id="run_20260101_000002_000002",
        prev_comp=["Pt", "Pt"],
    )
    assert current_dbs == []
    assert [p.resolve() for p in prior_dbs] == [prior_db.resolve()]
    assert stray_db.resolve() not in {p.resolve() for p in run_id_by_path}


def test_validation_workdir_consistent_between_emt_and_fileio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In-memory EMT never creates/uses validation/; FileIOCalculator does in seq & worker."""
    from ase.calculators.calculator import FileIOCalculator

    atoms = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    emt = EMT()
    orig_emt_dir = emt.directory
    seen_emt_dirs: list[str] = []

    def _spy_min_emt(**kwargs: Any) -> bool:
        seen_emt_dirs.append(str(kwargs["calculator"].directory))
        return True

    monkeypatch.setattr(main_mod, "is_true_minimum", _spy_min_emt)
    out_emt = tmp_path / "emt_val"
    out_emt.mkdir()
    res_emt = main_mod._validate_candidates_with_hessian(
        [(-1.0, atoms)],
        calculator=emt,
        output_dir=str(out_emt),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold="auto",
        validation_n_jobs=1,
        verbosity=0,
    )
    assert len(res_emt) == 1
    assert not (out_emt / "validation").exists()
    assert seen_emt_dirs == [orig_emt_dir]

    # Parallel worker path with EMT must also not create validation/ or temp dirs.
    monkeypatch.setattr(main_mod, "_VALIDATION_CALCULATOR", emt)
    seen_emt_dirs.clear()
    worker_res = main_mod._validate_minimum_worker((-1.0, atoms, 0.05, True, "auto"))
    assert worker_res is not None
    assert seen_emt_dirs == [orig_emt_dir]

    # FileIOCalculator creates validation/ and redirects directory in both sequential & worker.
    class _DummyFileIO(FileIOCalculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, directory: str = ".") -> None:
            super().__init__(directory=directory, command="true")

    fio = _DummyFileIO(directory=str(tmp_path / "orig"))
    seen_fio_dirs: list[tuple[str, bool]] = []

    def _spy_min_fio(**kwargs: Any) -> bool:
        d = str(kwargs["calculator"].directory)
        seen_fio_dirs.append((d, Path(d).is_dir()))
        return True

    monkeypatch.setattr(main_mod, "is_true_minimum", _spy_min_fio)
    out_fio = tmp_path / "fio_val"
    out_fio.mkdir()
    res_fio = main_mod._validate_candidates_with_hessian(
        [(-1.0, atoms)],
        calculator=fio,
        output_dir=str(out_fio),
        fmax_threshold=0.05,
        check_hessian=True,
        imag_freq_threshold="auto",
        validation_n_jobs=1,
        verbosity=0,
    )
    assert len(res_fio) == 1
    val_dir = out_fio / "validation"
    assert val_dir.is_dir()
    assert len(seen_fio_dirs) == 1
    seq_dir_str, seq_existed = seen_fio_dirs[0]
    assert seq_existed is True
    assert Path(seq_dir_str).parent == val_dir
    assert Path(seq_dir_str).name.startswith("cand_")
    assert fio.directory == str(tmp_path / "orig")

    # Worker path for FileIOCalculator creates cand_* temp subdir inside calculator.directory.
    fio.directory = str(val_dir)
    monkeypatch.setattr(main_mod, "_VALIDATION_CALCULATOR", fio)
    seen_fio_dirs.clear()
    worker_fio = main_mod._validate_minimum_worker((-1.0, atoms, 0.05, True, "auto"))
    assert worker_fio is not None
    assert len(seen_fio_dirs) == 1
    work_dir_str, existed_during = seen_fio_dirs[0]
    assert existed_during is True
    assert Path(work_dir_str).parent == val_dir
    assert Path(work_dir_str).name.startswith("cand_")
    assert fio.directory == str(val_dir)


def test_prune_stale_final_xyz_escapes_glob_metacharacters(tmp_path: Path) -> None:
    """Shared stale-XYZ pruning escapes brackets for both minima and TS outputs."""
    from scgo.utils.output_paths import prune_stale_xyz_files

    target_stale = tmp_path / "Pt2_[a]_minimum_01.xyz"
    unrelated = tmp_path / "Pt2_a_minimum_01.xyz"
    ts_stale = tmp_path / "Pt2_[a]_ts_01.xyz"
    ts_unrelated = tmp_path / "Pt2_a_ts_01.xyz"
    for p in (target_stale, unrelated, ts_stale, ts_unrelated):
        p.write_text("x", encoding="utf-8")

    main_mod._prune_stale_final_xyz(tmp_path, "Pt2_[a]", keep=set())
    prune_stale_xyz_files(tmp_path, "Pt2_[a]_ts_", "*.xyz", keep=set())
    assert not target_stale.exists() and not ts_stale.exists()
    assert unrelated.exists() and ts_unrelated.exists()


def test_export_prunes_and_writes_summary_before_db_tagging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DB tagging failure must not leave stale XYZs or an outdated results_summary.json."""
    from types import SimpleNamespace

    from scgo.exceptions import SCGODatabaseError
    from scgo.system_types.policy import get_system_policy

    xyz_dir = tmp_path / "final_unique_minima"
    xyz_dir.mkdir()
    stale = xyz_dir / "Pt2_minimum_01_run_old.xyz"
    stale.write_text("stale", encoding="utf-8")

    def _boom(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise SCGODatabaseError("disk full during DB tagging")

    monkeypatch.setattr(main_mod, "mark_final_minima_in_db", _boom)
    prepared = SimpleNamespace(
        policy=get_system_policy("gas_cluster"),
        optimizer_kwargs={},
    )
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    with pytest.raises(SCGODatabaseError, match="disk full"):
        main_mod._export_and_tag_final_minima(
            [(-5.0, atoms)],
            prepared,  # type: ignore[arg-type]
            output_dir=str(tmp_path),
            path_key="Pt2",
            run_id="run_new",
            metadata_formula="Pt2",
            params={},
            prev_comp=["Pt", "Pt"],
            clean=False,
            prior_db_paths=[],
            tag_final_minima=True,
            allow_metadata_mismatch=False,
            verbosity=0,
        )
    assert not stale.exists()
    summary = json.loads((tmp_path / "results_summary.json").read_text())
    assert summary["current_run_id"] == "run_new"
    assert summary["total_unique_minima"] == 1


def test_zero_minima_clean_false_preserves_existing_campaign_exports(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Zero-minima incremental run (clean=False) preserves prior campaign XYZs and summary."""
    import logging
    from types import SimpleNamespace

    from scgo.system_types.policy import get_system_policy

    xyz_dir = tmp_path / "final_unique_minima"
    xyz_dir.mkdir()
    prior_xyz = xyz_dir / "Pt2_minimum_01_run_old.xyz"
    prior_xyz.write_text("prior", encoding="utf-8")
    summary_path = tmp_path / "results_summary.json"
    summary_path.write_text('{"total_unique_minima": 1}', encoding="utf-8")

    prepared = SimpleNamespace(
        policy=get_system_policy("gas_cluster"),
        optimizer_kwargs={},
    )
    with caplog.at_level(logging.WARNING, logger="scgo.minima_search.core"):
        out = main_mod._export_and_tag_final_minima(
            [],
            prepared,  # type: ignore[arg-type]
            output_dir=str(tmp_path),
            path_key="Pt2",
            run_id="run_empty",
            metadata_formula="Pt2",
            params={},
            prev_comp=["Pt", "Pt"],
            clean=False,
            prior_db_paths=[],
            tag_final_minima=False,
            allow_metadata_mismatch=False,
            verbosity=0,
        )
    assert out == []
    assert prior_xyz.exists()
    assert json.loads(summary_path.read_text()) == {"total_unique_minima": 1}
    assert any(
        "preserving existing campaign exports" in r.getMessage() for r in caplog.records
    )


def test_optimizer_kwargs_for_algorithm_call_filters_bh_and_ga() -> None:
    """BH strips logfile/trajectory; GA strips init_mode/max_hierarchical_attempts/logfile/trajectory."""
    raw = {
        "vacuum": 10.0,
        "previous_search_glob": "*.db",
        "init_mode": "smart",
        "max_hierarchical_attempts": 5,
        "logfile": "opt.log",
        "trajectory": "opt.traj",
        "niter": 10,
    }
    bh_kw = main_mod._optimizer_kwargs_for_algorithm_call(raw, global_optimizer="bh")
    assert bh_kw == {"niter": 10}
    ga_kw = main_mod._optimizer_kwargs_for_algorithm_call(raw, global_optimizer="ga")
    assert ga_kw == {"vacuum": 10.0, "previous_search_glob": "*.db", "niter": 10}


def test_minima_validation_mixed_exception_and_runner_api_regressions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mixed Hessian reject+exception raises SCGORuntimeError; top-level exports, run_id, and campaign guards."""
    import inspect
    import logging

    from ase import Atoms
    from ase.calculators.emt import EMT

    import scgo
    from scgo.exceptions import SCGORuntimeError, SCGOValidationError
    from scgo.minima_search import core as core_mod
    from scgo.runner_api import run_go, run_go_campaign
    from scgo.runner_params import _run_campaign_loop, format_completion_details

    a1 = Atoms("Pt2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[12, 12, 12])
    a2 = Atoms("Pt2", positions=[[0, 0, 0], [2.7, 0, 0]], cell=[12, 12, 12])
    calls = {"n": 0}

    def _fake_validate(*_a: Any, **_k: Any) -> bool:
        calls["n"] += 1
        if calls["n"] == 1:
            return False
        raise RuntimeError("calculator exploded")

    monkeypatch.setattr(core_mod, "_validate_one_candidate", _fake_validate)
    with pytest.raises(SCGORuntimeError, match="exception"):
        core_mod._validate_candidates_with_hessian(
            [(0.0, a1), (0.1, a2)],
            calculator=EMT(),
            fmax_threshold=0.05,
            check_hessian=True,
            imag_freq_threshold=10.0,
            output_dir=str(tmp_path),
            validation_n_jobs=1,
            verbosity=0,
        )

    for name in (
        "build_one_element_compositions",
        "build_two_element_compositions",
        "select_scgo_minima_algorithm",
    ):
        assert hasattr(scgo, name) and name in scgo.__all__
    assert "run_id" in inspect.signature(scgo.run_go_ts).parameters
    assert "run_id" in inspect.signature(scgo.run_go_ts_campaign).parameters

    with pytest.raises(SCGOValidationError, match="ClusterAdsorbateConfig"):
        run_go(
            ["Pt", "Pt"],
            params={"calculator": "EMT", "cluster_adsorbate_config": "bad"},
            system_type="gas_cluster",
            output_dir=tmp_path,
            verbosity=0,
        )
    with pytest.raises(SCGOValidationError, match="go_target_mode"):
        run_go_campaign(
            [["Pt", "Pt"]],
            params={"go_target_mode": "adsorbate_repositioning"},
            system_type="gas_cluster",
            output_dir=str(tmp_path / "bad_target"),
            verbosity=0,
        )

    failed: list[str] = []
    out: dict[str, list[int]] = _run_campaign_loop(
        ["ok", "boom"],
        key_fn=lambda _i, x: x,
        step_fn=lambda _i, x, _k: (
            (_ for _ in ()).throw(ValueError("bad")) if x == "boom" else [1]
        ),
        empty_factory=list,
        campaign_name="test_campaign",
        verbosity=1,
        campaign_logger=logging.getLogger("test_campaign"),
        failed_keys=failed,
    )
    assert out == {"ok": [1], "boom": []} and failed == ["boom"]
    assert "failed=1" in format_completion_details(compositions=2, failed=1)
    with pytest.raises(ValueError, match="bad"):
        _run_campaign_loop(
            ["boom"],
            key_fn=lambda _i, x: x,
            step_fn=lambda _i, _x, _k: (_ for _ in ()).throw(ValueError("bad")),
            empty_factory=list,
            campaign_name="test_campaign",
            verbosity=1,
            campaign_logger=logging.getLogger("test_campaign"),
            fail_fast=True,
        )
