"""Acceptance tests for GA mutation operators and crossover at production-like sizes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase_ga.utilities import atoms_too_close, atoms_too_close_two_sets
from scipy.spatial.distance import pdist

from scgo.algorithms.ga_operators import (
    create_ga_pairing,
    create_mutation_operators,
)
from scgo.exceptions import SCGOValidationError
from scgo.initialization import create_initial_cluster
from scgo.surface.config import SurfaceSystemConfig
from scgo.surface.deposition import create_deposited_cluster
from scgo.system_types import (
    AdsorbateDefinition,
    StructureValidationPolicy,
    SystemType,
    validate_minimum_structure,
)
from tests.algorithms.ga_acceptance_helpers import (
    _gas_pt3_oh_parent,
    _surface_pt3_oh_parent,
)
from tests.helpers import (
    blmin_for_atoms,
    make_pt111_surface_config,
)
from tests.helpers import (
    oh_template as _oh_template,
)

MAX_MUTATION_ATTEMPTS = 20

_ACCEPTANCE_FLATTENING_THICKNESS = 0.5
_ACCEPTANCE_OP_KWARGS: dict[str, Any] = {
    "flattening_thickness_factor": _ACCEPTANCE_FLATTENING_THICKNESS,
    "flattening_max_inner_attempts": 12,
    "rotational_max_inner_attempts": 24,
    "mirror_max_tries": 12,
    "breathing_max_inner_attempts": 5,
    "in_plane_slide_max_inner_attempts": 12,
}
_MEAN_ATTEMPT_CEILINGS: dict[str, float] = {
    "rattle": 2.5,
    "anisotropic_rattle": 2.5,
    "flattening": 2.0,
    "flattening_core": 2.5,
    "breathing": 2.0,
    "breathing_core": 2.0,
    "shell_swap": 2.0,
    "in_plane_slide": 2.5,
    "fragment_reposition": 1.0,
}
_GAS_PT55_RANDOM_SPHERICAL_SEED = 1234
_AU4PT9 = ["Au"] * 4 + ["Pt"] * 9
_SYMMETRY_DECLINE_WITHOUT_GROUP_OPS = frozenset(
    {"symmetry_fragment", "symmetry_operator"}
)
_GAS_MULTI_FRAGMENT_OPS = (
    "rattle",
    "fragment_reposition",
    "mirror",
    "flattening_core",
)
_SURFACE_MULTI_FRAGMENT_OPS = (
    "rattle",
    "fragment_reposition",
    "in_plane_slide",
    "in_plane_rotate",
)


def _plain_atoms(a: Atoms) -> Atoms:
    return Atoms(
        numbers=a.get_atomic_numbers(),
        positions=a.get_positions(),
        cell=a.get_cell(),
        pbc=a.get_pbc(),
    )


def _prepare_ga_parent(atoms: Atoms, confid: int) -> Atoms:
    p = atoms.copy()
    p.info["confid"] = confid
    return p


def _mutant_is_new(cand: Atoms, parent: Atoms, n_slab: int) -> bool:
    """True if the mutant changed internals, slab contacts, or alloy site labels."""
    pos_a = np.asarray(cand.positions[n_slab:], dtype=float)
    pos_b = np.asarray(parent.positions[n_slab:], dtype=float)
    if pos_a.shape != pos_b.shape:
        return True
    if len(pos_a) < 2:
        if not np.allclose(pos_a, pos_b, atol=1e-6, rtol=0.0):
            return True
    elif not np.allclose(
        np.sort(pdist(pos_a)), np.sort(pdist(pos_b)), atol=1e-6, rtol=0.0
    ):
        return True
    if n_slab > 0:
        da = np.sort(
            np.linalg.norm(
                cand.positions[n_slab:, None, :] - cand.positions[None, :n_slab, :],
                axis=2,
            ).ravel()
        )
        db = np.sort(
            np.linalg.norm(
                parent.positions[n_slab:, None, :] - parent.positions[None, :n_slab, :],
                axis=2,
            ).ravel()
        )
        if da.shape != db.shape or not np.allclose(da, db, atol=1e-6, rtol=0.0):
            return True
    mobile_zs = parent.numbers[n_slab:]
    return len(set(mobile_zs.tolist())) > 1 and not np.allclose(
        pos_a, pos_b, atol=1e-6, rtol=0.0
    )


def _assert_accepted_geometry(
    atoms: Atoms,
    n_slab: int,
    blmin: dict,
    parent: Atoms,
    *,
    adsorbate_use_tags: bool = False,
    preserve_tags: bool = False,
    oh_pairs: list[tuple[int, int]] | None = None,
) -> None:
    assert len(atoms) == len(parent)
    assert np.array_equal(atoms.get_atomic_numbers(), parent.get_atomic_numbers())
    if preserve_tags and len(parent.get_tags()) == len(parent):
        assert np.array_equal(atoms.get_tags(), parent.get_tags())
    assert np.allclose(atoms.get_cell(), parent.get_cell())
    assert np.all(atoms.get_pbc() == parent.get_pbc())
    if n_slab == 0:
        assert not atoms_too_close(atoms, blmin, use_tags=adsorbate_use_tags)
    else:
        assert not atoms_too_close(atoms[n_slab:], blmin, use_tags=adsorbate_use_tags)
        assert not atoms_too_close_two_sets(atoms[:n_slab], atoms[n_slab:], blmin)
    for o_idx, h_idx in oh_pairs or ():
        d_c = float(np.linalg.norm(atoms.positions[h_idx] - atoms.positions[o_idx]))
        d_p = float(np.linalg.norm(parent.positions[h_idx] - parent.positions[o_idx]))
        assert abs(d_c - d_p) < 1e-5


def _oh_pairs(n_total: int, ads: AdsorbateDefinition | None) -> list[tuple[int, int]]:
    if ads is None:
        return []
    start = n_total - sum(ads.adsorbate_fragment_lengths)
    return [
        (start + 2 * i, start + 2 * i + 1)
        for i in range(len(ads.adsorbate_fragment_lengths))
    ]


def _surface_config_from_slab(
    slab: Atoms, *, height_min: float, height_max: float
) -> SurfaceSystemConfig:
    return SurfaceSystemConfig(
        slab=slab,
        adsorption_height_min=height_min,
        adsorption_height_max=height_max,
        comparator_use_mic=True,
        surface_normal_axis=2,
    )


def _gas_cluster_parent(
    composition: list[str], *, seed: int, mode: str
) -> tuple[Atoms, list[str], dict]:
    raw = create_initial_cluster(
        composition, rng=np.random.default_rng(seed), mode=mode, vacuum=10.0
    )
    parent = _plain_atoms(raw)
    return parent, list(composition), blmin_for_atoms(parent)


def _surface_cluster_system(
    composition: list[str],
    *,
    init_mode: str,
    rng_a: np.random.Generator,
    rng_b: np.random.Generator | None = None,
) -> tuple[Atoms, Atoms, Atoms, Atoms | None, list[str], dict, int]:
    cfg = make_pt111_surface_config(
        size=(4, 4, 2),
        vacuum=6.0,
        adsorption_height_min=1.0,
        adsorption_height_max=3.2,
        max_placement_attempts=3500,
        cluster_init_vacuum=10.0,
        init_mode=init_mode,
    )
    slab = cfg.slab
    n_slab = len(slab)
    tmpl = Atoms(
        symbols=list(slab.get_chemical_symbols()) + list(composition),
        positions=np.vstack([slab.get_positions(), np.zeros((len(composition), 3))]),
        cell=slab.cell,
        pbc=slab.pbc,
    )
    blmin = blmin_for_atoms(tmpl, ratio=0.7)
    p1_raw = create_deposited_cluster(composition, slab, blmin, rng_a, cfg)
    assert p1_raw is not None
    p2_raw = (
        create_deposited_cluster(composition, slab, blmin, rng_b, cfg)
        if rng_b is not None
        else None
    )
    if rng_b is not None:
        assert p2_raw is not None
    return (
        slab,
        tmpl,
        _plain_atoms(p1_raw),
        _plain_atoms(p2_raw) if p2_raw is not None else None,
        list(composition),
        blmin,
        n_slab,
    )


def _run_mutation_acceptance(
    op_name: str,
    parent: Atoms,
    composition: list[str],
    blmin: dict,
    *,
    system_type: SystemType,
    n_slab: int = 0,
    surface_config: SurfaceSystemConfig | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    full_gate: bool = False,
    n_runs: int = MAX_MUTATION_ATTEMPTS,
    require_all: bool = False,
    check_new: bool = True,
) -> bool:
    """Unified acceptance runner for single-success and full-gate N/N mutation checks."""
    n_opt = len(parent) - n_slab
    n_oh = (
        len(adsorbate_definition.adsorbate_fragment_lengths)
        if adsorbate_definition is not None
        else 0
    )
    templates = [_oh_template() for _ in range(n_oh)] if n_oh > 0 else None
    oh_pairs = _oh_pairs(len(parent), adsorbate_definition)
    op_kwargs = {
        **_ACCEPTANCE_OP_KWARGS,
        "rotational_max_inner_attempts": 48 if full_gate else 24,
        "breathing_max_inner_attempts": 12 if (full_gate or n_oh > 0) else 5,
    }
    _, ref_nm = create_mutation_operators(
        composition,
        n_opt,
        blmin,
        rng=np.random.default_rng(0),
        system_type=system_type,
        n_slab=n_slab,
        surface_normal_axis=2,
        adsorbate_definition=adsorbate_definition,
        adsorbate_fragment_template=templates,
        **op_kwargs,
    )
    assert op_name in ref_nm, f"{op_name!r} missing from {sorted(ref_nm)}"

    adsorbate_use_tags = system_type.endswith("_adsorbate") or (
        op_name == "rotational" and n_slab > 0
    )
    failures: list[str] = []
    attempt_counts: list[int] = []
    for run in range(n_runs):
        seed = (
            1_000 + run * 100 + ref_nm[op_name]
            if full_gate
            else 50_000 + run * 97 + ref_nm[op_name] * 13
        )
        ops, nm = create_mutation_operators(
            composition,
            n_opt,
            blmin,
            rng=np.random.default_rng(seed),
            system_type=system_type,
            n_slab=n_slab,
            surface_normal_axis=2,
            adsorbate_definition=adsorbate_definition,
            adsorbate_fragment_template=templates,
            **op_kwargs,
        )
        assert nm == ref_nm
        op = ops[nm[op_name]]
        from scgo.algorithms.ga_operators import _post_process_ga_mutant

        cand = _post_process_ga_mutant(op, parent, op.mutate(parent))
        attempt_counts.append(int(getattr(op, "last_attempt_count", 0)))
        if cand is None:
            failures.append(f"run {run}: operator returned None")
            continue
        if full_gate:
            is_sheet = system_type in {"surface", "surface_adsorbate"}
            val_n_slab = (
                len(surface_config.slab)
                if (surface_config is not None and is_sheet)
                else n_slab
            )
            eff_cf = (
                surface_config.structure_connectivity_factor
                if surface_config is not None
                else None
            )
            try:
                validate_minimum_structure(
                    cand,
                    system_type=system_type,
                    surface_config=surface_config,
                    n_slab=val_n_slab,
                    adsorbate_definition=adsorbate_definition,
                    validation=StructureValidationPolicy(
                        connectivity_factor=eff_cf,
                        n_slab_deposit=n_slab if is_sheet else None,
                    ),
                )
            except (ValueError, SCGOValidationError) as exc:
                failures.append(f"run {run}: {type(exc).__name__}: {exc}")
                continue
        else:
            _assert_accepted_geometry(
                cand,
                n_slab,
                blmin,
                parent,
                adsorbate_use_tags=adsorbate_use_tags,
                preserve_tags=adsorbate_use_tags or n_oh > 0,
                oh_pairs=oh_pairs,
            )
        if check_new and not _mutant_is_new(cand, parent, n_slab):
            failures.append(f"run {run}: isometric no-op")
            continue
        if not require_all:
            return True

    if require_all:
        assert not failures, (
            f"{op_name!r} ({system_type}) failed {len(failures)}/{n_runs} full-gate runs:\n"
            + "\n".join(failures[:3])
        )
        ceiling = _MEAN_ATTEMPT_CEILINGS.get(op_name)
        if full_gate and ceiling is not None and attempt_counts:
            mean_att = float(np.mean(attempt_counts))
            assert mean_att <= ceiling, (
                f"{op_name!r} ({system_type}) mean attempts {mean_att:.2f} > {ceiling:.2f}"
            )
        return True
    return False


def _run_crossover_full_gate(
    p1: Atoms,
    p2: Atoms,
    *,
    composition: list[str],
    blmin: dict,
    system_type: SystemType,
    n_slab: int = 0,
    slab_atoms: Atoms | None = None,
    template_atoms: Atoms | None = None,
    surface_config: SurfaceSystemConfig | None = None,
    adsorbate_definition: AdsorbateDefinition | None = None,
    n_runs: int = 10,
    min_success: int | None = None,
    max_mean_attempts: float = 4.0,
    check_non_clone: bool = True,
    **pairing_kwargs: Any,
) -> Atoms:
    """Single-call full-gate crossover acceptance runner with clone and retry assertions."""
    oh_pairs = _oh_pairs(len(p1), adsorbate_definition)
    use_tags = adsorbate_definition is not None
    tmpl = template_atoms if template_atoms is not None else p1.copy()
    is_sheet = system_type in {"surface", "surface_adsorbate"}
    val_n_slab = (
        len(surface_config.slab)
        if (surface_config is not None and is_sheet)
        else n_slab
    )
    eff_cf = (
        surface_config.structure_connectivity_factor
        if surface_config is not None
        else None
    )
    failures: list[str] = []
    attempt_counts: list[int] = []
    last_child: Atoms | None = None
    for run in range(n_runs):
        pairing = create_ga_pairing(
            tmpl,
            len(composition),
            rng=np.random.default_rng(80_000 + run * 31),
            slab_atoms=slab_atoms,
            system_type=system_type,
            composition=composition if use_tags else None,
            adsorbate_definition=adsorbate_definition,
            connectivity_factor=eff_cf,
            **pairing_kwargs,
        )
        cand, _desc = pairing.get_new_individual([p1, p2])
        attempt_counts.append(int(getattr(pairing, "last_attempt_count", 0)))
        if cand is None:
            failures.append(f"run {run}: pairing returned None")
            continue
        _assert_accepted_geometry(
            cand, n_slab, blmin, p1, adsorbate_use_tags=use_tags, oh_pairs=oh_pairs
        )
        try:
            validate_minimum_structure(
                cand,
                system_type=system_type,
                surface_config=surface_config,
                n_slab=val_n_slab,
                adsorbate_definition=adsorbate_definition,
                validation=StructureValidationPolicy(
                    connectivity_factor=eff_cf,
                    n_slab_deposit=n_slab if is_sheet else None,
                ),
            )
        except (ValueError, SCGOValidationError) as exc:
            failures.append(f"run {run}: {type(exc).__name__}: {exc}")
            continue
        if check_non_clone and (
            not _mutant_is_new(cand, p1, n_slab) or not _mutant_is_new(cand, p2, n_slab)
        ):
            failures.append(f"run {run}: parent clone")
            continue
        last_child = cand
    req = n_runs if min_success is None else int(min_success)
    n_ok = n_runs - len(failures)
    assert n_ok >= req, (
        f"crossover ({system_type}) passed {n_ok}/{n_runs} (< {req}):\n"
        + "\n".join(failures[:3])
    )
    mean_att = float(np.mean(attempt_counts))
    assert mean_att <= max_mean_attempts, (
        f"crossover ({system_type}) mean attempts {mean_att:.2f} > {max_mean_attempts:.2f}"
    )
    assert last_child is not None
    return last_child


@pytest.mark.slow
def test_mutations_gas_pt55_random_spherical_all_factory_operators() -> None:
    from scgo.symmetry.analyze import analyze_cluster_symmetry
    from scgo.symmetry.fragment_moves import _finite_group_label

    parent0, composition, blmin = _gas_cluster_parent(
        ["Pt"] * 55, seed=_GAS_PT55_RANDOM_SPHERICAL_SEED, mode="random_spherical"
    )
    parent = _prepare_ga_parent(parent0, confid=1)
    assert not atoms_too_close(parent, blmin, use_tags=False)

    _, name_map = create_mutation_operators(
        composition,
        55,
        blmin,
        rng=np.random.default_rng(0),
        flattening_thickness_factor=_ACCEPTANCE_FLATTENING_THICKNESS,
    )
    assert "permutation" not in name_map and "mirror" not in name_map

    try:
        sym_usable = _finite_group_label(analyze_cluster_symmetry(parent)) is not None
    except (SCGOValidationError, RuntimeError, ValueError):
        sym_usable = False

    for op_name in sorted(name_map, key=lambda k: name_map[k]):
        if op_name == "breathing":
            continue
        ok = _run_mutation_acceptance(
            op_name, parent, composition, blmin, system_type="gas_cluster"
        )
        if op_name in _SYMMETRY_DECLINE_WITHOUT_GROUP_OPS and not sym_usable:
            assert not ok, f"mutation {op_name!r} must decline a C1 parent"
        else:
            assert ok, (
                f"mutation {op_name!r} failed after {MAX_MUTATION_ATTEMPTS} tries"
            )


@pytest.mark.slow
def test_crossover_gas_pt55_random_spherical_then_rattle_mutate() -> None:
    p1_raw, composition, blmin = _gas_cluster_parent(
        ["Pt"] * 55, seed=11, mode="random_spherical"
    )
    p2_raw, _, _ = _gas_cluster_parent(["Pt"] * 55, seed=22, mode="random_spherical")
    p1, p2 = _prepare_ga_parent(p1_raw, 1), _prepare_ga_parent(p2_raw, 2)
    rng_pert = np.random.default_rng(5)
    for p in (p1, p2):
        for _ in range(30):
            probe = p.copy()
            probe.positions[:] = p.positions + rng_pert.normal(
                0, 0.06, size=p.positions.shape
            )
            if not atoms_too_close(probe, blmin):
                p.positions[:] = probe.positions
                break
        else:
            pytest.fail(f"could not perturb confid={p.info['confid']}")

    child = _run_crossover_full_gate(
        p1,
        p2,
        composition=composition,
        blmin=blmin,
        system_type="gas_cluster",
        n_runs=5,
    )
    assert _run_mutation_acceptance(
        "rattle",
        child,
        composition,
        blmin,
        system_type="gas_cluster",
        check_new=False,
    )


@pytest.mark.slow
@pytest.mark.parametrize("system_type", ["gas_cluster", "surface_cluster"])
def test_mutations_au4pt9_permutation_and_shell_swap(system_type: SystemType) -> None:
    if system_type == "gas_cluster":
        parent0, composition, blmin = _gas_cluster_parent(
            _AU4PT9, seed=42, mode="template"
        )
        n_slab = 0
    else:
        _, _, parent0, _, composition, blmin, n_slab = _surface_cluster_system(
            _AU4PT9, init_mode="template", rng_a=np.random.default_rng(55)
        )
    parent = _prepare_ga_parent(parent0, confid=1)
    for op_name in ("permutation", "shell_swap"):
        assert _run_mutation_acceptance(
            op_name,
            parent,
            composition,
            blmin,
            system_type=system_type,
            n_slab=n_slab,
        )


@pytest.mark.slow
def test_crossover_surface_pt20_then_rattle_mutate() -> None:
    slab, tmpl, raw_p1, raw_p2, composition, blmin, n_slab = _surface_cluster_system(
        ["Pt"] * 20,
        init_mode="random_spherical",
        rng_a=np.random.default_rng(303),
        rng_b=np.random.default_rng(404),
    )
    assert raw_p2 is not None
    p1, p2 = _prepare_ga_parent(raw_p1, 1), _prepare_ga_parent(raw_p2, 2)
    scfg = _surface_config_from_slab(slab, height_min=1.0, height_max=3.2)
    child = _run_crossover_full_gate(
        p1,
        p2,
        composition=composition,
        blmin=blmin,
        system_type="surface_cluster",
        n_slab=n_slab,
        slab_atoms=slab,
        template_atoms=tmpl,
        surface_config=scfg,
        n_runs=5,
    )
    assert _run_mutation_acceptance(
        "rattle",
        child,
        composition,
        blmin,
        system_type="surface_cluster",
        n_slab=n_slab,
        check_new=False,
    )


# ---------------------------------------------------------------------------
# Full-gate (validate_minimum_structure) 10/10 acceptance across all 6 system types
# ---------------------------------------------------------------------------


def _gas_cluster_setup():
    parent0, comp, blmin = _gas_cluster_parent(["Pt"] * 55, seed=2025, mode="template")
    return _prepare_ga_parent(parent0, 1), comp, blmin, "gas_cluster", 0, None, None


def _surface_cluster_setup():
    slab, _, raw_p1, _, comp, blmin, n_slab = _surface_cluster_system(
        ["Pt"] * 20,
        init_mode="random_spherical",
        rng_a=np.random.default_rng(101),
    )
    cfg = _surface_config_from_slab(slab, height_min=1.0, height_max=3.2)
    return (
        _prepare_ga_parent(raw_p1, 1),
        comp,
        blmin,
        "surface_cluster",
        n_slab,
        cfg,
        None,
    )


def _gas_cluster_adsorbate_setup():
    parent0, comp, blmin, ads = _gas_pt3_oh_parent()
    return (
        _prepare_ga_parent(parent0, 1),
        comp,
        blmin,
        "gas_cluster_adsorbate",
        0,
        None,
        ads,
    )


def _surface_cluster_adsorbate_setup():
    deposited, comp, blmin, ads, n_slab = _surface_pt3_oh_parent()
    cfg = _surface_config_from_slab(deposited[:n_slab], height_min=1.0, height_max=3.0)
    return (
        _prepare_ga_parent(deposited, 2),
        comp,
        blmin,
        "surface_cluster_adsorbate",
        n_slab,
        cfg,
        ads,
    )


def _bare_surface_setup():
    from scgo.surface.partition import prepare_slab_search_surface_config
    from scgo.surface.presets import make_defected_graphite_surface_config

    cfg, part = prepare_slab_search_surface_config(
        make_defected_graphite_surface_config(
            slab_layers=2,
            slab_repeat_xy=3,
            vacuum=10.0,
            n_vacancies=1,
            seed=42,
            structure_connectivity_factor=1.8,
        )
    )
    parent0 = _plain_atoms(cfg.slab)
    return (
        _prepare_ga_parent(parent0, 3),
        list(part.mobile_slab_symbols),
        blmin_for_atoms(parent0),
        "surface",
        int(part.n_fixed),
        cfg,
        None,
    )


def _surface_adsorbate_setup():
    from scgo.algorithms.partition_metadata import maybe_apply_mobile_core_ads_tags
    from scgo.surface.partition import prepare_slab_search_surface_config
    from scgo.surface.presets import make_n_doped_graphite_surface_config

    cfg, part = prepare_slab_search_surface_config(
        make_n_doped_graphite_surface_config(
            slab_layers=2,
            slab_repeat_xy=3,
            vacuum=10.0,
            n_dopants=2,
            seed=42,
            structure_connectivity_factor=1.8,
        )
    )
    slab = cfg.slab.copy()
    n_slab = int(part.n_fixed)
    top_pos = slab.positions[n_slab:]
    ax, ay = float(top_pos[0, 0]), float(top_pos[0, 1])
    zmax = float(np.max(top_pos[:, 2]))
    oh = Atoms("OH", positions=[[ax, ay, zmax + 1.55], [ax + 0.55, ay, zmax + 2.36]])
    combined = _plain_atoms(slab + oh)
    ads = AdsorbateDefinition(
        core_symbols=[], adsorbate_symbols=["O", "H"], adsorbate_fragment_lengths=[2]
    )
    comp = list(part.mobile_slab_symbols) + ["O", "H"]
    maybe_apply_mobile_core_ads_tags(combined, n_slab, comp, ads, "surface_adsorbate")
    return (
        _prepare_ga_parent(combined, 4),
        comp,
        blmin_for_atoms(combined),
        "surface_adsorbate",
        n_slab,
        cfg,
        ads,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "setup, excluded",
    [
        (_gas_cluster_setup, frozenset()),
        (_surface_cluster_setup, frozenset()),
        (_gas_cluster_adsorbate_setup, frozenset()),
        (_surface_cluster_adsorbate_setup, frozenset()),
        (_bare_surface_setup, frozenset({"in_plane_rotate"})),
        (_surface_adsorbate_setup, frozenset()),
    ],
)
def test_mutation_operators_pass_full_gate_ten_of_ten(setup, excluded) -> None:
    parent, comp, blmin, system_type, n_slab, surface_config, ads = setup()
    _, name_map = create_mutation_operators(
        comp,
        len(comp),
        blmin,
        rng=np.random.default_rng(0),
        system_type=system_type,
        n_slab=n_slab,
        surface_normal_axis=2,
        adsorbate_definition=ads,
        flattening_thickness_factor=0.5,
    )
    assert "anisotropic_rattle" in name_map
    if system_type != "surface_adsorbate":
        assert "permutation" not in name_map
    assert ("mirror" in name_map) is (
        system_type not in {"gas_cluster", "surface", "surface_adsorbate"}
    )

    for op_name in sorted(name_map, key=lambda k: name_map[k]):
        if op_name in excluded:
            continue
        _run_mutation_acceptance(
            op_name,
            parent,
            comp,
            blmin,
            system_type=system_type,
            n_slab=n_slab,
            surface_config=surface_config,
            adsorbate_definition=ads,
            full_gate=True,
            n_runs=10,
            require_all=True,
        )


def test_multimetallic_alloy_adsorbate_and_ternary_mutation_acceptance() -> None:
    """Core-scoped permutation & shell_swap pass full gate on alloy+adsorbate and ternary clusters."""
    from scgo.cluster_adsorbate import ClusterAdsorbateConfig, place_fragment_on_cluster

    core = create_initial_cluster(
        ["Pt"] * 3 + ["Au"] * 3,
        rng=np.random.default_rng(42),
        mode="template",
        vacuum=10.0,
    )
    ads_def = AdsorbateDefinition(
        core_symbols=["Pt"] * 3 + ["Au"] * 3,
        adsorbate_symbols=["O", "H"],
        adsorbate_fragment_lengths=[2],
    )
    placed = place_fragment_on_cluster(
        core,
        _oh_template(),
        np.random.default_rng(43),
        ClusterAdsorbateConfig(max_placement_attempts=300),
        anchor_index=0,
        bond_axis=(0, 1),
    )
    assert placed is not None
    parent_ads = _prepare_ga_parent(core + placed, confid=1)
    parent_ads.set_tags([0] * len(core) + [1, 1])
    comp_ads = parent_ads.get_chemical_symbols()
    blmin_ads = blmin_for_atoms(parent_ads)
    ops_ads, nm_ads = create_mutation_operators(
        comp_ads,
        len(comp_ads),
        blmin_ads,
        rng=np.random.default_rng(0),
        system_type="gas_cluster_adsorbate",
        adsorbate_definition=ads_def,
    )
    for op_name in ("permutation", "shell_swap"):
        _run_mutation_acceptance(
            op_name,
            parent_ads,
            comp_ads,
            blmin_ads,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=ads_def,
            full_gate=True,
            n_runs=5,
            require_all=True,
        )
        mut = ops_ads[nm_ads[op_name]].mutate(parent_ads)
        assert mut is not None
        assert mut.get_chemical_symbols()[6:] == ["O", "H"]
        assert mut.get_distance(6, 7) == pytest.approx(0.96, abs=1e-4)

    ternary_parent0, ternary_comp, blmin_tern = _gas_cluster_parent(
        ["La"] + ["Pt"] * 5 + ["Cu"] * 7, seed=55, mode="template"
    )
    ternary_parent = _prepare_ga_parent(ternary_parent0, confid=1)
    for op_name in ("permutation", "shell_swap"):
        _run_mutation_acceptance(
            op_name,
            ternary_parent,
            ternary_comp,
            blmin_tern,
            system_type="gas_cluster",
            full_gate=True,
            n_runs=5,
            require_all=True,
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("system_type", "op_name"),
    [
        *(("gas_cluster_adsorbate", op) for op in _GAS_MULTI_FRAGMENT_OPS),
        *(("surface_cluster_adsorbate", op) for op in _SURFACE_MULTI_FRAGMENT_OPS),
    ],
)
def test_two_oh_mutation_preserves_fragments(
    system_type: SystemType, op_name: str
) -> None:
    if system_type == "gas_cluster_adsorbate":
        parent, comp, blmin, ads = _gas_pt3_oh_parent(n_oh=2, seed=111)
        n_slab = 0
    else:
        parent, comp, blmin, ads, n_slab = _surface_pt3_oh_parent(n_oh=2, seed=17)
    assert _run_mutation_acceptance(
        op_name,
        _prepare_ga_parent(parent, 1),
        comp,
        blmin,
        system_type=system_type,
        n_slab=n_slab,
        adsorbate_definition=ads,
        n_runs=15,
        check_new=False,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "system_type", ["gas_cluster_adsorbate", "surface_cluster_adsorbate"]
)
def test_crossover_pt3_oh_then_rattle(system_type: SystemType) -> None:
    if system_type == "gas_cluster_adsorbate":
        p1_raw, comp, blmin, ads = _gas_pt3_oh_parent(seed=101)
        p2_raw, _, _, _ = _gas_pt3_oh_parent(seed=202)
        n_slab = 0
        slab_atoms = None
    else:
        p1_raw, comp, blmin, ads, n_slab = _surface_pt3_oh_parent(seed=3)
        p2_raw, _, _, _, _ = _surface_pt3_oh_parent(seed=9)
        slab_atoms = p1_raw[:n_slab]
    p1, p2 = _prepare_ga_parent(p1_raw, 1), _prepare_ga_parent(p2_raw, 2)
    scfg = (
        _surface_config_from_slab(slab_atoms, height_min=1.0, height_max=3.0)
        if slab_atoms is not None
        else None
    )
    child = _run_crossover_full_gate(
        p1,
        p2,
        composition=comp,
        blmin=blmin,
        system_type=system_type,
        n_slab=n_slab,
        slab_atoms=slab_atoms,
        surface_config=scfg,
        adsorbate_definition=ads,
        n_runs=10,
        exploratory_crossover_probability=0.0,
    )
    assert _run_mutation_acceptance(
        "rattle",
        _prepare_ga_parent(child, 3),
        comp,
        blmin,
        system_type=system_type,
        n_slab=n_slab,
        adsorbate_definition=ads,
        n_runs=15,
        check_new=False,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    [
        "gas_pt13",
        "gas_au4pt9",
        "gas_ternary",
        "surf_au4pt9",
        "gas_pt3_2oh",
        "surf_pt3_2oh",
        "bare_surface",
        "surface_adsorbate",
    ],
)
def test_crossover_passes_full_gate_across_all_system_types(case: str) -> None:
    """Single-call full-gate crossover acceptance, zero clones, and retry bounds across all 6 SystemTypes."""
    if case in {"gas_pt13", "gas_au4pt9", "gas_ternary"}:
        comp_map = {
            "gas_pt13": ["Pt"] * 13,
            "gas_au4pt9": _AU4PT9,
            "gas_ternary": ["La"] + ["Pt"] * 5 + ["Cu"] * 7,
        }
        p1_raw, comp, blmin = _gas_cluster_parent(
            comp_map[case], seed=11, mode="template"
        )
        p2_raw, _, _ = _gas_cluster_parent(
            comp_map[case], seed=22, mode="random_spherical"
        )
        _run_crossover_full_gate(
            _prepare_ga_parent(p1_raw, 1),
            _prepare_ga_parent(p2_raw, 2),
            composition=comp,
            blmin=blmin,
            system_type="gas_cluster",
            n_runs=10,
            exploratory_crossover_probability=0.25,
        )
    elif case == "surf_au4pt9":
        slab, tmpl, r1, r2, comp, blmin, ns = _surface_cluster_system(
            _AU4PT9,
            init_mode="template",
            rng_a=np.random.default_rng(11),
            rng_b=np.random.default_rng(22),
        )
        assert r2 is not None
        _run_crossover_full_gate(
            _prepare_ga_parent(r1, 1),
            _prepare_ga_parent(r2, 2),
            composition=comp,
            blmin=blmin,
            system_type="surface_cluster",
            n_slab=ns,
            slab_atoms=slab,
            template_atoms=tmpl,
            surface_config=_surface_config_from_slab(
                slab, height_min=1.0, height_max=3.2
            ),
            n_runs=10,
            exploratory_crossover_probability=0.25,
        )
    elif case == "gas_pt3_2oh":
        r1, comp, blmin, ads = _gas_pt3_oh_parent(seed=101, n_oh=2)
        r2, _, _, _ = _gas_pt3_oh_parent(seed=202, n_oh=2)
        _run_crossover_full_gate(
            _prepare_ga_parent(r1, 1),
            _prepare_ga_parent(r2, 2),
            composition=comp,
            blmin=blmin,
            system_type="gas_cluster_adsorbate",
            adsorbate_definition=ads,
            n_runs=10,
            exploratory_crossover_probability=0.25,
        )
    elif case == "surf_pt3_2oh":
        r1, comp, blmin, ads, ns = _surface_pt3_oh_parent(seed=5, n_oh=2)
        r2, _, _, _, _ = _surface_pt3_oh_parent(seed=21, n_oh=2)
        _run_crossover_full_gate(
            _prepare_ga_parent(r1, 1),
            _prepare_ga_parent(r2, 2),
            composition=comp,
            blmin=blmin,
            system_type="surface_cluster_adsorbate",
            n_slab=ns,
            slab_atoms=r1[:ns],
            surface_config=_surface_config_from_slab(
                r1[:ns], height_min=1.0, height_max=3.0
            ),
            adsorbate_definition=ads,
            n_runs=10,
            exploratory_crossover_probability=0.25,
        )
    elif case == "bare_surface":
        p1, comp, blmin, st, ns, scfg, ads = _bare_surface_setup()
        p2 = _prepare_ga_parent(p1.copy(), 2)
        p2.positions[ns:, :2] += np.random.default_rng(7).uniform(
            -0.3, 0.3, size=(len(p2) - ns, 2)
        )
        _run_crossover_full_gate(
            p1,
            p2,
            composition=comp,
            blmin=blmin,
            system_type=st,
            n_slab=ns,
            slab_atoms=p1[:ns],
            surface_config=scfg,
            adsorbate_definition=ads,
            n_runs=10,
        )
    else:
        p1, comp, blmin, st, ns, scfg, ads = _surface_adsorbate_setup()
        p2 = _prepare_ga_parent(p1.copy(), 2)
        p2.positions[ns + len(comp) - 2 :, :2] += [1.8, 1.2]
        p2.positions[ns : ns + len(comp) - 2, :2] += np.random.default_rng(9).uniform(
            -0.2, 0.2, size=(len(comp) - 2, 2)
        )
        _run_crossover_full_gate(
            p1,
            p2,
            composition=comp,
            blmin=blmin,
            system_type=st,
            n_slab=ns,
            slab_atoms=p1[:ns],
            surface_config=scfg,
            adsorbate_definition=ads,
            n_runs=10,
        )
