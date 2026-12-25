"""NEB band finalization, saddle verification, mechanism classification, and statistics."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import (
    Calculator,
)
from ase.constraints import FixBondLengths

from scgo.constants import (
    MAX_SPURIOUS_NEB_BARRIER_EV as MAX_SPURIOUS_NEB_BARRIER_EV,
)
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGONotImplementedError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.pair_selection_defaults import (
    resolve_pair_selection_gates,
)
from scgo.system_types import (
    CLUSTER_ADSORBATE_SYSTEM_TYPES,
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    SystemType,
    effective_cluster_adsorbate_target_mode,
)
from scgo.ts_search.neb_alignment import (
    _fixed_atom_mask,
    _pair_overlay_metrics,
)
from scgo.ts_search.neb_checkpoint import (
    _UNEXPECTED_PAIR_ERRORS,
    _UNSET,
    TS_MECHANISM_KEYS,
    _detach_calc,
    _resolve_saddle_gate_opts,
    _Unset,
    is_verified_first_order_saddle,
)
from scgo.ts_search.neb_interpolation import (
    _forces_from_relaxer,
    _image_potential_energy,
)
from scgo.ts_search.neb_surface import (
    _central_band_tangent,
    _mobile_hessian_indices,
    _requires_surface_pbc_alignment,
    classify_band,
    constrained_vibrational_spectrum,
    finite_difference_hessian,
)
from scgo.utils.cuda import is_cuda_oom_error, release_gpu_memory
from scgo.utils.logging import (
    get_logger,
)
from scgo.utils.ts_runner_kwargs import (
    NebRunConfig,
)

logger = get_logger(__name__)

_HESSIAN_RECOVERABLE_ERRORS: tuple[type[Exception], ...] = (
    NotImplementedError,
    SCGONotImplementedError,
    RuntimeError,
    ValueError,
    OSError,
)


def _is_torchsim_band_unusable(out: Any) -> tuple[bool, str | None, bool]:
    """Return ``(is_unusable, reason, is_runtime_failure)`` for a TorchSim NEB output.

    A band is unusable (must be marked ``"failed"`` without running
    ``_finalize_neb_result``) when forces or ``final_fmax`` are non-finite,
    the batch never ran (error text present with zero ``force_calls`` and zero
    ``steps_taken``), or ``out.failed`` is True.

    ``is_runtime_failure`` is True for hard runtime failures (``batch_never_ran``
    or ``out.failed`` when not simply non-finite forces) so callers can record
    them in :class:`UnexpectedPairErrorTracker`.
    """
    error_text = str(getattr(out, "error", None) or "")
    final_fmax = getattr(out, "final_fmax", None)
    force_calls = int(getattr(out, "force_calls", 0) or 0)
    steps_taken = int(getattr(out, "steps_taken", 0) or 0)
    failed = bool(getattr(out, "failed", False))

    batch_never_ran = bool(error_text and force_calls == 0 and steps_taken == 0)
    forces_non_finite = "non-finite" in error_text.lower() or (
        final_fmax is not None and not math.isfinite(float(final_fmax))
    )
    if forces_non_finite:
        return True, "non-finite forces", False
    if batch_never_ran:
        return True, "no steps taken", True
    if failed:
        return True, "hard failure", True
    return False, None, False


def _make_neb_hessian_evaluators(
    *,
    relaxer: Any | None = None,
    calculator: Calculator | None = None,
) -> tuple[
    Callable[[list[Atoms]], list[np.ndarray]],
    Callable[[Atoms], np.ndarray | None],
]:
    """Build ``(force_fn, hessian_fn)`` callbacks for post-NEB saddle verification."""

    def _force_fn(displaced: list[Atoms]) -> list[np.ndarray]:
        if relaxer is not None:
            return _forces_from_relaxer(relaxer, displaced)
        out: list[np.ndarray] = []
        for img in displaced:
            img.calc = calculator
            out.append(np.asarray(img.get_forces(apply_constraint=False), dtype=float))
        return out

    def _hessian_fn(ts_img: Atoms) -> np.ndarray | None:
        backend = relaxer if relaxer is not None else calculator
        get_h = getattr(backend, "get_hessian", None)
        if not callable(get_h):
            return None
        raw = get_h(ts_img)
        return None if raw is None else np.asarray(raw, dtype=float)

    return _force_fn, _hessian_fn


def neb_max_atom_force(neb_forces: np.ndarray | list[float]) -> float:
    """ASE-compatible fmax: maximum per-atom Euclidean force norm."""
    forces = np.asarray(neb_forces, dtype=float).reshape(-1, 3)
    if forces.size == 0:
        return 0.0
    return float(np.linalg.norm(forces, axis=1).max())


def compute_ts_statistics(
    ts_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute consistent success/convergence/barrier statistics."""
    successful = [r for r in ts_results if r.get("status") == "success"]
    barriers = [
        float(r["barrier_height"])
        for r in successful
        if r.get("barrier_height") is not None
        and math.isfinite(float(r["barrier_height"]))
    ]
    n_ok = len(successful)
    return {
        "total_ts_found": n_ok,
        "converged_ts": sum(1 for r in successful if r.get("neb_converged")),
        "successful_ts": n_ok,
        "min_barrier": float(min(barriers)) if barriers else None,
        "max_barrier": float(max(barriers)) if barriers else None,
        "avg_barrier": float(sum(barriers) / len(barriers)) if barriers else None,
    }


def classify_cluster_adsorbate_ts_mechanism(
    images: Sequence[Atoms],
    *,
    ts_index: int | None,
    lowest_mode_cartesian: np.ndarray | None = None,
    system_type: SystemType | None = None,
    n_slab: int = 0,
    n_core_mobile: int | None = None,
    n_adsorbate_mobile: int | None = None,
    use_mic: bool = False,
    max_lattice_shift: int = 1,
    ts_target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
    pair_core_rms_min: float | str | None = None,
    pair_core_rms_max: float | str | None = None,
    pair_ads_hop_min: float | str | None = None,
    pair_ads_hop_max: float | str | None = None,
) -> dict[str, Any]:
    """Classify a nanoparticle + adsorbate TS into adsorbate hop vs core restructuring.

    Uses mass-independent Cartesian displacement fractions from the constrained
    saddle eigenvector (falling back to the MIC central NEB tangent at
    ``ts_index`` when Hessian eigenvectors are unavailable) together with
    ``endpoint_core_rms``, ``ts_core_rms``, and ``endpoint_ads_hop``.
    """
    empty: dict[str, Any] = {
        **dict.fromkeys(TS_MECHANISM_KEYS),
        "target_ok": True,
        "target_error": None,
    }
    if system_type is not None and system_type not in CLUSTER_ADSORBATE_SYSTEM_TYPES:
        return empty
    if (
        len(images) < 3
        or n_core_mobile is None
        or n_adsorbate_mobile is None
        or int(n_core_mobile) <= 0
        or int(n_adsorbate_mobile) <= 0
    ):
        return empty
    n_slab_i = max(0, int(n_slab))
    n_core = int(n_core_mobile)
    n_ads = int(n_adsorbate_mobile)
    n_total = len(images[0])
    if n_slab_i + n_core + n_ads != n_total:
        return empty

    endpoint_core_rms, endpoint_ads_hop = _pair_overlay_metrics(
        images[0],
        images[-1],
        n_slab=n_slab_i,
        n_core=n_core,
        n_adsorbate=n_ads,
        use_mic=bool(use_mic),
        max_lattice_shift=int(max_lattice_shift),
    )
    k = (
        int(ts_index)
        if (ts_index is not None and 0 <= int(ts_index) < len(images))
        else len(images) // 2
    )
    ts_core_r, _ = _pair_overlay_metrics(
        images[0],
        images[k],
        n_slab=n_slab_i,
        n_core=n_core,
        n_adsorbate=n_ads,
        use_mic=bool(use_mic),
        max_lattice_shift=int(max_lattice_shift),
        compute_ads_hop=False,
    )
    ts_core_p, _ = _pair_overlay_metrics(
        images[k],
        images[-1],
        n_slab=n_slab_i,
        n_core=n_core,
        n_adsorbate=n_ads,
        use_mic=bool(use_mic),
        max_lattice_shift=int(max_lattice_shift),
        compute_ads_hop=False,
    )
    ts_core_rms = float(max(ts_core_r, ts_core_p))

    mode_vec: np.ndarray | None = None
    if lowest_mode_cartesian is not None:
        arr = np.asarray(lowest_mode_cartesian, dtype=float)
        if arr.shape == (n_total, 3) and np.all(np.isfinite(arr)):
            mode_vec = arr
    if mode_vec is None and 0 < k < len(images) - 1:
        tau = _central_band_tangent(
            images, k, use_mic=bool(use_mic), n_slab=n_slab_i
        ).copy()
        fixed_mask = _fixed_atom_mask(images[k])
        if n_slab_i > 0:
            fixed_mask[: min(n_slab_i, n_total)] = True
        if np.any(fixed_mask):
            tau[fixed_mask] = 0.0
        mode_vec = tau

    ts_mode_core_weight: float | None = None
    ts_mode_adsorbate_weight: float | None = None
    core_slice = slice(n_slab_i, n_slab_i + n_core)
    ads_slice = slice(n_slab_i + n_core, n_slab_i + n_core + n_ads)
    if mode_vec is not None:
        core_sq = (
            0.0
            if freeze_core_geometry
            else float(np.sum(mode_vec[core_slice] * mode_vec[core_slice]))
        )
        ads_sq = float(np.sum(mode_vec[ads_slice] * mode_vec[ads_slice]))
        denom = core_sq + ads_sq
        if denom > 1e-15:
            ts_mode_core_weight = float(core_sq / denom)
            ts_mode_adsorbate_weight = float(ads_sq / denom)
        elif freeze_core_geometry:
            ts_mode_core_weight = 0.0
            ts_mode_adsorbate_weight = 1.0

    eff_target = effective_cluster_adsorbate_target_mode(
        ts_target_mode,
        freeze_core_geometry=freeze_core_geometry,
        param_name="ts_target_mode",
    )
    surface_aware = n_slab_i > 0 or _requires_surface_pbc_alignment(
        images[0], n_slab=n_slab_i
    )
    max_core_excursion = max(endpoint_core_rms, ts_core_rms)

    all_syms = images[0].get_chemical_symbols()
    core_syms = all_syms[core_slice]
    ads_syms = all_syms[ads_slice]
    _r_cmin, default_reposition_core_cap, default_reposition_ads_floor, _r_amax = (
        resolve_pair_selection_gates(
            surface_aware=surface_aware,
            adsorbate_aware=True,
            target_mode="adsorbate_repositioning",
            freeze_core_geometry=freeze_core_geometry,
            core_symbols=core_syms,
            adsorbate_symbols=ads_syms,
            pair_core_rms_max="auto",
            pair_ads_hop_min="auto",
        )
    )
    default_restructure_core_floor, *_ = resolve_pair_selection_gates(
        surface_aware=surface_aware,
        adsorbate_aware=True,
        target_mode="nanoparticle_restructuring",
        freeze_core_geometry=False,
        core_symbols=core_syms,
        adsorbate_symbols=ads_syms,
        pair_core_rms_min="auto",
    )
    if (
        default_reposition_core_cap is None
        or default_reposition_ads_floor is None
        or default_restructure_core_floor is None
    ):
        raise SCGORuntimeError(
            "Auto pair-selection gate resolution returned None for cluster-adsorbate mechanism defaults"
        )

    _cmin_eff, cmax_eff, amin_eff, amax_eff = resolve_pair_selection_gates(
        surface_aware=surface_aware,
        adsorbate_aware=True,
        target_mode=eff_target,
        freeze_core_geometry=freeze_core_geometry,
        core_symbols=core_syms,
        adsorbate_symbols=ads_syms,
        pair_core_rms_min=pair_core_rms_min,
        pair_core_rms_max=pair_core_rms_max,
        pair_ads_hop_min=pair_ads_hop_min,
        pair_ads_hop_max=pair_ads_hop_max,
    )
    reposition_core_cap = (
        float(cmax_eff)
        if (eff_target == "adsorbate_repositioning" and cmax_eff is not None)
        else float(default_reposition_core_cap)
    )
    reposition_ads_floor = (
        float(amin_eff)
        if (eff_target == "adsorbate_repositioning" and amin_eff is not None)
        else float(default_reposition_ads_floor * 0.80)
    )
    reposition_ads_ceiling = (
        float(amax_eff)
        if (eff_target == "adsorbate_repositioning" and amax_eff is not None)
        else None
    )
    restructure_core_floor = (
        float(_cmin_eff)
        if (eff_target == "nanoparticle_restructuring" and _cmin_eff is not None)
        else float(default_restructure_core_floor)
    )

    ads_weight_ok = ts_mode_adsorbate_weight is None or ts_mode_adsorbate_weight >= 0.50
    core_weight_ok = ts_mode_core_weight is None or ts_mode_core_weight >= 0.20

    is_reposition = (
        max_core_excursion <= reposition_core_cap
        and endpoint_ads_hop >= reposition_ads_floor
        and (
            reposition_ads_ceiling is None or endpoint_ads_hop <= reposition_ads_ceiling
        )
        and ads_weight_ok
    )
    is_restructure = max_core_excursion >= restructure_core_floor and core_weight_ok
    if is_reposition and is_restructure:
        if ts_mode_core_weight is not None and ts_mode_core_weight >= 0.40:
            ts_mechanism = "nanoparticle_restructuring"
        else:
            ts_mechanism = "adsorbate_repositioning"
    elif is_reposition:
        ts_mechanism = "adsorbate_repositioning"
    elif is_restructure:
        ts_mechanism = "nanoparticle_restructuring"
    else:
        ts_mechanism = "coupled"

    target_ok = eff_target == "any" or ts_mechanism == eff_target
    target_error: str | None = None
    if not target_ok:
        w_core_str = (
            f"{ts_mode_core_weight:.3f}" if ts_mode_core_weight is not None else "n/a"
        )
        w_ads_str = (
            f"{ts_mode_adsorbate_weight:.3f}"
            if ts_mode_adsorbate_weight is not None
            else "n/a"
        )
        target_error = (
            f"TS mechanism {ts_mechanism!r} does not match requested "
            f"ts_target_mode={eff_target!r} "
            f"(endpoint_core_rms={endpoint_core_rms:.3f} A, "
            f"ts_core_rms={ts_core_rms:.3f} A, "
            f"endpoint_ads_hop={endpoint_ads_hop:.3f} A, "
            f"ts_mode_core_weight={w_core_str}, "
            f"ts_mode_adsorbate_weight={w_ads_str})"
        )

    return {
        "ts_mechanism": ts_mechanism,
        "endpoint_core_rms": float(endpoint_core_rms),
        "endpoint_ads_hop": float(endpoint_ads_hop),
        "ts_core_rms": float(ts_core_rms),
        "ts_mode_core_weight": ts_mode_core_weight,
        "ts_mode_adsorbate_weight": ts_mode_adsorbate_weight,
        "target_ok": target_ok,
        "target_error": target_error,
    }


def _finalize_neb_result(
    result: dict[str, Any],
    images: list[Atoms],
    *,
    logger: Any | None = None,
    neb_cfg: NebRunConfig | None = None,
    max_spurious_barrier: float | None | _Unset = _UNSET,
    n_slab: int | _Unset = _UNSET,
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor
    | None
    | _Unset = _UNSET,
    force_fn: Callable[[list[Atoms]], list[np.ndarray]] | None = None,
    hessian_fn: Callable[[Atoms], np.ndarray | None] | None = None,
    system_type: SystemType | None | _Unset = _UNSET,
    n_core_mobile: int | None | _Unset = _UNSET,
    n_adsorbate_mobile: int | None | _Unset = _UNSET,
    use_mic: bool | _Unset = _UNSET,
    max_lattice_shift: int | _Unset = _UNSET,
    ts_target_mode: str | None | _Unset = _UNSET,
    freeze_core_geometry: bool | _Unset = _UNSET,
    pair_core_rms_min: float | str | None | _Unset = _UNSET,
    pair_core_rms_max: float | str | None | _Unset = _UNSET,
    pair_ads_hop_min: float | str | None | _Unset = _UNSET,
    pair_ads_hop_max: float | str | None | _Unset = _UNSET,
    require_first_order_saddle: bool | None = None,
    hessian_max_mobile: int | None | _Unset = _UNSET,
) -> None:
    """Populate ``result`` with TS / endpoint geometry, energies, and barriers.

    Mutates ``result`` in place. Computes barriers consistently from the band
    endpoint energies ``band_energies[0]`` and ``band_energies[-1]`` when finite.
    Bands with non-finite energies, endpoint maxima, or barriers above
    :data:`MAX_SPURIOUS_NEB_BARRIER_EV` are marked failed.

    Always writes ``fidelity_single_step`` and ``fidelity_energy_at_bond_change``
    (diagnostic; never used for ``status``). Optionally writes
    ``n_imaginary_modes`` when ``force_fn`` is provided and the band succeeds
    with a small mobile set.

    Raises:
        SCGORuntimeError: If an endpoint energy is missing, or if no image energy
            could be read.
    """

    def _opt(val: Any, attr: str, default: Any) -> Any:
        if not isinstance(val, _Unset):
            return val
        return getattr(neb_cfg, attr) if neb_cfg is not None else default

    eff_max_spurious_barrier: float | None = _opt(
        max_spurious_barrier, "neb_max_spurious_barrier", MAX_SPURIOUS_NEB_BARRIER_EV
    )
    eff_n_slab = int(_opt(n_slab, "n_slab", 0))
    eff_connectivity_factor: (
        ConnectivityFactorInput | NormalizedConnectivityFactor | None
    ) = _opt(connectivity_factor, "connectivity_factor", None)
    mech_kwargs: dict[str, Any] = (
        neb_cfg.to_mechanism_kwargs()
        if neb_cfg is not None
        else {
            "system_type": None,
            "n_slab": 0,
            "n_core_mobile": None,
            "n_adsorbate_mobile": None,
            "use_mic": False,
            "max_lattice_shift": 1,
            "ts_target_mode": "any",
            "freeze_core_geometry": False,
            "pair_core_rms_min": None,
            "pair_core_rms_max": None,
            "pair_ads_hop_min": None,
            "pair_ads_hop_max": None,
        }
    )
    mech_kwargs.update(
        {
            m_key: m_val
            for m_key, m_val in (
                ("system_type", system_type),
                ("n_slab", n_slab),
                ("n_core_mobile", n_core_mobile),
                ("n_adsorbate_mobile", n_adsorbate_mobile),
                ("use_mic", use_mic),
                ("max_lattice_shift", max_lattice_shift),
                ("ts_target_mode", ts_target_mode),
                ("freeze_core_geometry", freeze_core_geometry),
                ("pair_core_rms_min", pair_core_rms_min),
                ("pair_core_rms_max", pair_core_rms_max),
                ("pair_ads_hop_min", pair_ads_hop_min),
                ("pair_ads_hop_max", pair_ads_hop_max),
            )
            if not isinstance(m_val, _Unset)
        }
    )
    eff_require_first_order_saddle, eff_hessian_max_mobile = _resolve_saddle_gate_opts(
        neb_cfg, require_first_order_saddle, hessian_max_mobile
    )

    pair_id = result.get("pair_id")

    react = images[0].copy()
    prod = images[-1].copy()
    _detach_calc(react)
    _detach_calc(prod)
    result["reactant_structure"] = react
    result["product_structure"] = prod

    band_energies: list[float] = [
        float(_image_potential_energy(atoms)) for atoms in images
    ]

    if not all(np.isfinite(band_energies)):
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = (
            f"Non-finite band energy encountered after NEB for pair {pair_id}"
        )
        result["fidelity_single_step"] = None
        result["fidelity_energy_at_bond_change"] = None
        result["n_imaginary_modes"] = None
        result["saddle_verified"] = False
        result["ts_imaginary_freq_cm"] = None
        result["ts_mode_tangent_overlap"] = None
        for key in TS_MECHANISM_KEYS:
            result[key] = None
        return

    if result.get("reactant_energy") is None or result.get("product_energy") is None:
        raise SCGORuntimeError(
            f"Missing endpoint energies after NEB for pair {pair_id}: "
            f"reactant={result.get('reactant_energy')}, product={result.get('product_energy')}"
        )

    # Use band endpoint energies consistently so TS and endpoint energies come
    # from the same calculator/precision (avoiding float64-GO vs float32-NEB drift).
    reactant_energy = float(band_energies[0])
    product_energy = float(band_energies[-1])
    result["reactant_energy"] = reactant_energy
    result["product_energy"] = product_energy

    max_energy_idx = int(np.argmax(band_energies))
    ts_energy = float(band_energies[max_energy_idx])
    ts_atoms = images[max_energy_idx]
    barrier_height = ts_energy - min(reactant_energy, product_energy)

    ts_copy = deepcopy(ts_atoms)
    _detach_calc(ts_copy)
    result["transition_state"] = ts_copy
    result["ts_energy"] = ts_energy
    result["ts_image_index"] = int(max_energy_idx)
    result["barrier_height"] = barrier_height
    result["barrier_forward"] = ts_energy - reactant_energy
    result["barrier_reverse"] = ts_energy - product_energy

    endpoint_ts = max_energy_idx == 0 or max_energy_idx == len(images) - 1
    # Match pre-NEB IDPP gate: absurd barriers are discontinuous / unphysical.
    max_final_barrier = eff_max_spurious_barrier
    if endpoint_ts:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = (
            f"Highest-energy image is an endpoint (image {max_energy_idx}); "
            "no interior saddle found"
        )
        if logger is not None:
            logger.debug(
                "NEB highest-energy image is an endpoint for pair %s (image %d) "
                "— marking as non-converged",
                pair_id,
                max_energy_idx,
            )
    elif max_final_barrier is not None and barrier_height > max_final_barrier:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = (
            f"NEB barrier {barrier_height:.3f} eV exceeds "
            f"neb_max_spurious_barrier={max_final_barrier:.3f} eV "
            "(likely discontinuous path)"
        )
        if logger is not None:
            logger.debug(
                "NEB barrier too high for pair %s (%.3f eV) — marking as failed",
                pair_id,
                barrier_height,
            )
    else:
        result["status"] = "success" if result.get("neb_converged") else "failed"

    single_step, energy_at_bond = classify_band(
        images,
        band_energies,
        n_slab=eff_n_slab,
        connectivity_factor=eff_connectivity_factor,
    )
    result["fidelity_single_step"] = single_step
    result["fidelity_energy_at_bond_change"] = energy_at_bond
    result["n_imaginary_modes"] = None
    result["saddle_verified"] = False
    result["ts_imaginary_freq_cm"] = None
    result["ts_mode_tangent_overlap"] = None

    mobile_idx = _mobile_hessian_indices(ts_atoms, n_slab=eff_n_slab)
    n_mobile = len(mobile_idx)
    lowest_mode_cart: np.ndarray | None = None
    hessian_skip_reason: str | None = None
    if result.get("status") == "success" and n_mobile > 0:
        try:
            hess: np.ndarray | None = None
            if hessian_fn is not None:
                try:
                    hess = hessian_fn(ts_atoms)
                except (SCGOConfigurationError, SCGOValidationError):
                    raise
                except (
                    NotImplementedError,
                    SCGONotImplementedError,
                ) as h_exc:  # fall back to FD
                    hessian_skip_reason = f"Hessian evaluation unavailable: {type(h_exc).__name__}: {h_exc}"
                    if logger is not None:
                        log_fn = (
                            logger.warning
                            if (eff_require_first_order_saddle and force_fn is None)
                            else logger.debug
                        )
                        log_fn(
                            "Analytical Hessian unavailable for pair %s (%s); "
                            "falling back to finite differences if within cap",
                            pair_id,
                            h_exc,
                        )
                except _UNEXPECTED_PAIR_ERRORS as h_exc:  # fall back to FD
                    if is_cuda_oom_error(h_exc):
                        release_gpu_memory(logger=logger)
                    hessian_skip_reason = (
                        f"Hessian evaluation failed: {type(h_exc).__name__}: {h_exc}"
                    )
                    if logger is not None:
                        logger.warning(
                            "Analytical Hessian failed for pair %s (%s: %s); "
                            "falling back to finite differences if within cap",
                            pair_id,
                            type(h_exc).__name__,
                            h_exc,
                        )
            has_fix_bonds = any(
                isinstance(c, FixBondLengths) for c in ts_atoms.constraints
            )
            base_forces: np.ndarray | None = None
            if hess is None and force_fn is not None:
                if eff_hessian_max_mobile is None or n_mobile <= eff_hessian_max_mobile:
                    hessian_skip_reason = None
                    ffn = force_fn
                    if has_fix_bonds:

                        def _fused_force_fn(disp_imgs: list[Atoms]) -> list[np.ndarray]:
                            nonlocal base_forces
                            all_forces = ffn([ts_atoms, *disp_imgs])
                            base_forces = all_forces[0]
                            return all_forces[1:]

                        hess = finite_difference_hessian(
                            ts_atoms, _fused_force_fn, n_slab=eff_n_slab
                        )
                    else:
                        hess = finite_difference_hessian(
                            ts_atoms, ffn, n_slab=eff_n_slab
                        )
                else:
                    hessian_skip_reason = (
                        f"n_mobile={n_mobile} exceeds "
                        f"hessian_max_mobile={eff_hessian_max_mobile} "
                        "(no analytical Hessian available)"
                    )
                    if logger is not None:
                        logger.warning(
                            "Skipping FD Hessian for pair %s: %s",
                            pair_id,
                            hessian_skip_reason,
                        )
            if hess is not None:
                if has_fix_bonds and base_forces is None and force_fn is not None:
                    base_forces = force_fn([ts_atoms])[0]
                spec = constrained_vibrational_spectrum(
                    ts_atoms,
                    hess,
                    forces=base_forces,
                    n_slab=eff_n_slab,
                    band_images=images,
                    ts_index=max_energy_idx,
                )
                result["n_imaginary_modes"] = spec["n_imaginary_modes"]
                result["ts_imaginary_freq_cm"] = spec["ts_imaginary_freq_cm"]
                result["ts_mode_tangent_overlap"] = spec["ts_mode_tangent_overlap"]
                lowest_mode_cart = spec.get("lowest_mode_cartesian")
        except (SCGOConfigurationError, SCGOValidationError):
            raise
        except _HESSIAN_RECOVERABLE_ERRORS as exc:
            if is_cuda_oom_error(exc):
                release_gpu_memory(logger=logger)
            hessian_skip_reason = (
                f"Hessian evaluation failed: {type(exc).__name__}: {exc}"
            )
            if logger is not None:
                log_fn = (
                    logger.warning if eff_require_first_order_saddle else logger.debug
                )
                log_fn(
                    "Imaginary-mode count failed for pair %s: %s",
                    pair_id,
                    exc,
                )

    result["saddle_verified"] = is_verified_first_order_saddle(result)
    if (
        eff_require_first_order_saddle
        and result.get("status") == "success"
        and not result["saddle_verified"]
    ):
        n_imag = result.get("n_imaginary_modes")
        if isinstance(n_imag, (int, np.integer)) and not isinstance(n_imag, bool):
            n_imag_i = int(n_imag)
            kind = (
                "local minimum / flat plateau"
                if n_imag_i == 0
                else f"higher-order saddle (order {n_imag_i})"
            )
            result["status"] = "failed"
            result["neb_converged"] = False
            result["error"] = (
                "Stationary point rejected by saddle-order gate: "
                f"n_imaginary_modes={n_imag_i} ({kind}); expected 1 for a first-order saddle"
            )
            if logger is not None:
                logger.debug(
                    "Saddle-order gate rejected pair %s: %s",
                    pair_id,
                    result["error"],
                )
        elif hessian_fn is not None or force_fn is not None:
            reason = (
                "no mobile atoms for Hessian evaluation"
                if n_mobile == 0
                else (hessian_skip_reason or "Hessian unavailable")
            )
            result["status"] = "failed"
            result["neb_converged"] = False
            result["error"] = (
                "Stationary point rejected by saddle-order gate: "
                f"imaginary modes could not be verified "
                f"({reason}); "
                "pass require_first_order_saddle=False or raise "
                "hessian_max_mobile to override"
            )
            if logger is not None:
                logger.warning(
                    "Saddle-order gate rejected pair %s: %s",
                    pair_id,
                    result["error"],
                )

    mech = classify_cluster_adsorbate_ts_mechanism(
        images,
        ts_index=max_energy_idx,
        lowest_mode_cartesian=lowest_mode_cart,
        **mech_kwargs,
    )
    for key in TS_MECHANISM_KEYS:
        result[key] = mech[key]
    if result.get("status") == "success" and not mech["target_ok"]:
        result["status"] = "failed"
        result["neb_converged"] = False
        result["error"] = mech["target_error"]
        if logger is not None:
            logger.debug(
                "TS mechanism gate rejected pair %s: %s",
                pair_id,
                mech["target_error"],
            )
