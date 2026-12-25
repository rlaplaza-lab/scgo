"""TS result schema, checkpoint persistence, resume, and pair error tracking."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read
from ase.io.formats import UnknownFileTypeError

from scgo.algorithms.partition_metadata import (
    extract_constraint_index_lists,
    reconstruct_constraints_from_index_lists,
)
from scgo.constants import (
    DEFAULT_NEB_TANGENT_METHOD,
)
from scgo.constants import (
    MAX_SPURIOUS_NEB_BARRIER_EV as MAX_SPURIOUS_NEB_BARRIER_EV,
)
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.metadata.atoms import get_tag, set_tags
from scgo.metadata.provenance import output_json_provenance
from scgo.system_types import (
    CLUSTER_ADSORBATE_SYSTEM_TYPES,
    SystemType,
    effective_cluster_adsorbate_target_mode,
)
from scgo.ts_search.neb_surface import (
    HESSIAN_MAX_MOBILE,
)
from scgo.utils.atomic_json import atomic_write_json, atomic_write_xyz
from scgo.utils.cuda import is_cuda_oom_error
from scgo.utils.helpers import (
    finite_float_or_none as _finite_float_or_none,
)
from scgo.utils.helpers import (
    prepare_atoms_for_xyz_export,
)
from scgo.utils.logging import (
    get_logger,
    log_debug_v,
)
from scgo.utils.output_paths import _validate_path_segment
from scgo.utils.ts_runner_kwargs import (
    NebRunConfig,
    resolve_hessian_max_mobile,
)

logger = get_logger(__name__)

logger = get_logger(__name__)

MIN_NEB_ENDPOINT_DISPLACEMENT_A: float = 0.30


_UNEXPECTED_PAIR_ERRORS: tuple[type[Exception], ...] = (
    RuntimeError,
    ValueError,
    OSError,
)


class _Unset(Enum):
    """Sentinel distinguishing omitted optional arguments from ``None``."""

    TOKEN = "unset"


_UNSET = _Unset.TOKEN


@dataclass
class UnexpectedPairErrorTracker:
    """Track unexpected per-pair runtime exceptions and escalate total failure."""

    count: int = 0
    all_oom: bool = True
    last_error: str | None = None

    def record(self, exc: Exception) -> None:
        """Record an unexpected runtime exception for one NEB pair."""
        self.count += 1
        if not is_cuda_oom_error(exc):
            self.all_oom = False
        self.last_error = f"{type(exc).__name__}: {exc}"

    def raise_if_all_failed(
        self,
        n_attempted: int,
        *,
        label: str = "TS",
    ) -> None:
        """Raise ``SCGORuntimeError`` if all ``n_attempted`` items failed unexpectedly."""
        if (
            self.count > 0
            and n_attempted > 0
            and self.count >= n_attempted
            and not self.all_oom
        ):
            raise SCGORuntimeError(
                f"All {n_attempted} attempted {label} pair(s) failed with unexpected "
                f"runtime exceptions (last error: {self.last_error})"
            )

    def raise_if_all_attempted_failed(
        self,
        results: Sequence[dict[str, Any]],
        *,
        label: str = "TS",
    ) -> None:
        """Raise ``SCGORuntimeError`` if every attempted pair failed unexpectedly."""
        n_attempted = sum(
            1 for r in results if not r.get("resumed") and r.get("status") != "skipped"
        )
        self.raise_if_all_failed(n_attempted, label=label)


def is_verified_first_order_saddle(result: Mapping[str, Any]) -> bool:
    """Return True iff ``result`` carries a verified first-order saddle count (``1``).

    Strictly rejects ``None``, ``bool`` (since ``isinstance(True, int)``), non-integer
    values, and any integer count other than ``1``.
    """
    n_imag = result.get("n_imaginary_modes")
    if isinstance(n_imag, bool) or not isinstance(n_imag, (int, np.integer)):
        return False
    return int(n_imag) == 1


def _validate_neb_endpoint_species(
    atoms1: Atoms,
    atoms2: Atoms,
    *,
    require_same_order: bool,
) -> None:
    """Validate NEB endpoint lengths, stoichiometry, and optional species order."""
    if len(atoms1) != len(atoms2):
        raise SCGOValidationError(
            f"Atoms objects have different lengths: {len(atoms1)} vs {len(atoms2)}"
        )
    if not np.array_equal(np.sort(atoms1.numbers), np.sort(atoms2.numbers)):
        raise SCGOValidationError(
            "NEB endpoints have different chemical compositions: "
            f"{atoms1.get_chemical_symbols()} vs {atoms2.get_chemical_symbols()}"
        )
    if require_same_order and not np.array_equal(atoms1.numbers, atoms2.numbers):
        raise SCGOValidationError(
            "NEB endpoints have mismatched species ordering "
            "(enable align_endpoints=True or reorder endpoints): "
            f"{atoms1.get_chemical_symbols()} vs {atoms2.get_chemical_symbols()}"
        )


def _resolve_saddle_gate_opts(
    neb_cfg: NebRunConfig | None,
    require_first_order_saddle: bool | None,
    hessian_max_mobile: int | None | _Unset,
) -> tuple[bool, int | None]:
    """Resolve ``(require_first_order_saddle, hessian_max_mobile)`` from args or ``neb_cfg``."""
    eff_req = (
        (neb_cfg.require_first_order_saddle if neb_cfg is not None else True)
        if require_first_order_saddle is None
        else bool(require_first_order_saddle)
    )
    eff_cap = resolve_hessian_max_mobile(
        (neb_cfg.hessian_max_mobile if neb_cfg is not None else HESSIAN_MAX_MOBILE)
        if isinstance(hessian_max_mobile, _Unset)
        else hessian_max_mobile
    )
    return eff_req, eff_cap


TS_MECHANISM_FLOAT_KEYS: tuple[str, ...] = (
    "endpoint_core_rms",
    "endpoint_ads_hop",
    "ts_core_rms",
    "ts_mode_core_weight",
    "ts_mode_adsorbate_weight",
)


TS_MECHANISM_KEYS: tuple[str, ...] = ("ts_mechanism", *TS_MECHANISM_FLOAT_KEYS)


def _detach_calc(atoms: Atoms | None) -> None:
    """Remove calculator from structure when present."""
    if atoms is None:
        return
    atoms.calc = None


def _detach_result_calculators(result: Mapping[str, Any]) -> None:
    """Remove calculators from all structure entries on a TS result dict."""
    for key in ("transition_state", "reactant_structure", "product_structure"):
        _detach_calc(result.get(key))


def _validate_safe_id(value: str, label: str) -> str:
    """Require ``value`` to be a safe single path segment containing no ``..``."""
    safe = _validate_path_segment(value, label)
    if ".." in safe:
        raise SCGOValidationError(f"{label} must not contain '..': {value!r}")
    return safe


def _clear_cached_energy_tags(atoms: Atoms) -> None:
    """Clear stale energy and force metadata after transforming atomic coordinates."""
    tags = atoms.info.get("key_value_pairs")
    if isinstance(tags, dict):
        tags.pop("raw_score", None)
        tags.pop("potential_energy", None)
    atoms.info.pop("raw_score", None)
    atoms.info.pop("potential_energy", None)
    atoms.arrays.pop("forces", None)
    atoms.calc = None


def attach_singlepoint_from_relax_output(
    atoms: Atoms,
    energy: float,
    relaxed_atoms: Atoms,
    *,
    require_forces: bool = True,
) -> None:
    """Attach ``SinglePointCalculator`` to ``atoms`` from one ``relax_batch`` result.

    Also stores ``potential_energy`` in atoms metadata so barrier finalize can
    still read energies if ASE invalidates the SinglePoint after a FIRE step.
    """
    energy_f = float(energy)
    forces = relaxed_atoms.arrays.get("forces")
    if forces is None and relaxed_atoms.calc is not None:
        with contextlib.suppress(AttributeError, NotImplementedError):
            forces = relaxed_atoms.get_forces()
    if forces is not None and getattr(forces, "size", 0) > 0:
        atoms.calc = SinglePointCalculator(atoms, energy=energy_f, forces=forces)
        set_tags(atoms, potential_energy=energy_f, raw_score=-energy_f)
        return
    if require_forces:
        raise SCGORuntimeError(
            "TorchSim did not return forces. Ensure the model is loaded with compute_forces=True."
        )
    atoms.calc = SinglePointCalculator(atoms, energy=energy_f)
    set_tags(atoms, potential_energy=energy_f, raw_score=-energy_f)


def make_ts_result(
    *,
    pair_id: str,
    n_images: int | str,
    spring_constant: float | str,
    use_torchsim: bool,
    fmax: float,
    neb_steps: int | str | None,
    interpolation_method: str,
    climb: bool,
    align_endpoints: bool,
    perturb_sigma: float,
    neb_interpolation_mic: bool,
    neb_tangent_method: str,
    use_parallel_neb: bool = False,
    reactant_energy: float | None = None,
    product_energy: float | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Build a normalized TS-result dict (failure shape, success-promoted later)."""
    return {
        "status": "failed",
        "pair_id": pair_id,
        "neb_converged": False,
        "n_images": n_images,
        "spring_constant": spring_constant,
        "reactant_energy": float(reactant_energy)
        if reactant_energy is not None
        else None,
        "product_energy": float(product_energy) if product_energy is not None else None,
        "ts_energy": None,
        "ts_image_index": None,
        "barrier_height": None,
        "barrier_forward": None,
        "barrier_reverse": None,
        "transition_state": None,
        "error": error,
        "use_torchsim": bool(use_torchsim),
        "use_parallel_neb": bool(use_parallel_neb),
        "fmax": float(fmax),
        "neb_steps": int(neb_steps)
        if isinstance(neb_steps, (int, np.integer))
        else neb_steps,
        "interpolation_method": interpolation_method,
        "climb": bool(climb),
        "align_endpoints": bool(align_endpoints),
        "perturb_sigma": float(perturb_sigma),
        "neb_interpolation_mic": bool(neb_interpolation_mic),
        "neb_tangent_method": neb_tangent_method,
        "final_fmax": None,
        "steps_taken": None,
        "n_imaginary_modes": None,
        "saddle_verified": False,
        "ts_imaginary_freq_cm": None,
        "ts_mode_tangent_overlap": None,
        **dict.fromkeys(TS_MECHANISM_KEYS),
    }


def make_ts_result_from_config(
    neb_cfg: NebRunConfig,
    *,
    pair_id: str,
    use_torchsim: bool,
    use_parallel_neb: bool = False,
    reactant_energy: float | None = None,
    product_energy: float | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """``make_ts_result`` filled from ``neb_cfg`` NEB fields."""
    res = make_ts_result(
        pair_id=pair_id,
        n_images=neb_cfg.neb_n_images,
        spring_constant=neb_cfg.neb_spring_constant,
        use_torchsim=use_torchsim,
        fmax=neb_cfg.neb_fmax,
        neb_steps=neb_cfg.neb_steps,
        interpolation_method=neb_cfg.neb_interpolation_method,
        climb=neb_cfg.neb_climb,
        align_endpoints=neb_cfg.neb_align_endpoints,
        perturb_sigma=neb_cfg.neb_perturb_sigma,
        neb_interpolation_mic=neb_cfg.neb_interpolation_mic,
        neb_tangent_method=neb_cfg.neb_tangent_method,
        use_parallel_neb=use_parallel_neb,
        reactant_energy=reactant_energy,
        product_energy=product_energy,
        error=error,
    )
    res["ts_target_mode"] = neb_cfg.ts_target_mode
    res["freeze_core_geometry"] = bool(neb_cfg.freeze_core_geometry)
    return res


def minima_provenance_dict(minima: list, idx: int) -> dict[str, Any]:
    """Extract per-minimum GO provenance for JSON serialization."""
    if not minima or idx < 0 or idx >= len(minima):
        logger.warning(
            "Invalid minima index %s for %d minima; returning empty provenance",
            idx,
            len(minima) if minima else 0,
        )
        return {}

    energy, atoms = minima[idx]
    return {
        "run_id": get_tag(atoms, "run_id"),
        "source_db": get_tag(atoms, "source_db"),
        "source_db_relpath": get_tag(atoms, "source_db_relpath"),
        "systems_row_id": get_tag(atoms, "systems_row_id"),
        "confid": get_tag(atoms, "confid"),
        "gaid": get_tag(atoms, "gaid"),
        "unique_id": get_tag(atoms, "unique_id"),
        "final_id": get_tag(atoms, "final_id"),
        "energy": float(energy) if energy is not None else None,
    }


def attach_minima_traceability(
    result: dict[str, Any],
    minima: list[tuple[float, Any]],
    i: int,
    j: int,
) -> None:
    """Record minima list indices and endpoint provenance on one TS result."""
    result["minima_indices"] = [int(i), int(j)]
    result["minima_provenance"] = [
        minima_provenance_dict(minima, i),
        minima_provenance_dict(minima, j),
    ]


_PROVENANCE_KEYS = (
    "system_type",
    "ts_target_mode",
    "freeze_core_geometry",
    "use_torchsim",
    "use_parallel_neb",
    "climb",
    "align_endpoints",
    "perturb_sigma",
    "neb_interpolation_mic",
    "interpolation_method",
    "fmax",
    "neb_steps",
    "minima_indices",
    "minima_provenance",
)


_TS_CONSTRAINT_ROLES: tuple[tuple[str, str], ...] = (
    ("reactant", "reactant_structure"),
    ("product", "product_structure"),
    ("transition_state", "transition_state"),
)


def serialize_ts_constraints_metadata(result: dict[str, Any]) -> dict[str, Any]:
    """Serialize FixAtoms / FixBondLengths index lists for TS result structures.

    Additive: only roles with an ``Atoms`` object carrying constraints are
    recorded. Shared by :func:`save_neb_result` and
    :func:`~scgo.ts_search.transition_state_io.save_transition_state_results`.
    """
    out: dict[str, Any] = {}
    for role, key in _TS_CONSTRAINT_ROLES:
        struct = result.get(key)
        if struct is None:
            continue
        lists = extract_constraint_index_lists(struct)
        if lists["fix_atoms_indices"]:
            out[f"{role}_fix_atoms_indices_json"] = lists["fix_atoms_indices"]
        if lists["fix_bond_lengths_pairs"]:
            out[f"{role}_fix_bond_lengths_pairs_json"] = lists["fix_bond_lengths_pairs"]
    return out


def _restore_compatible_constraints_from_minimum(
    target: Any,
    source: Any,
) -> None:
    """Copy compatible FixAtoms/FixBondLengths from an endpoint minimum onto *target*."""
    if not isinstance(target, Atoms) or not isinstance(source, Atoms):
        return
    if len(target) != len(source) or not np.array_equal(target.numbers, source.numbers):
        return
    lists = extract_constraint_index_lists(source)
    if lists["fix_atoms_indices"] or lists["fix_bond_lengths_pairs"]:
        reconstruct_constraints_from_index_lists(
            target,
            fix_atoms_indices=lists["fix_atoms_indices"] or None,
            fix_bond_lengths_pairs=lists["fix_bond_lengths_pairs"] or None,
        )


def _load_completed_neb_result_with_meta(
    output_dir: str | os.PathLike[str],
    pair_id: str,
) -> tuple[dict[str, Any] | None, set[str]]:
    """Load a completed NEB result plus the roles whose metadata carried constraint keys."""
    pair_id = _validate_safe_id(pair_id, "pair_id")
    metadata_path = os.path.join(str(output_dir), f"neb_{pair_id}_metadata.json")
    if not os.path.isfile(metadata_path):
        return None, set()
    try:
        with open(metadata_path) as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None, set()
    if not isinstance(metadata, dict) or metadata.get("status") != "success":
        return None, set()
    if not bool(metadata.get("neb_converged", False)):
        return None, set()

    ts_path = os.path.join(str(output_dir), f"ts_{pair_id}.xyz")
    if not os.path.isfile(ts_path):
        return None, set()
    try:
        transition_state = read(ts_path)
    except (OSError, ValueError, UnknownFileTypeError):
        return None, set()

    use_torchsim = metadata.get("neb_backend") == "torchsim" or bool(
        metadata.get("use_torchsim", False)
    )
    result = make_ts_result(
        pair_id=str(metadata.get("pair_id", pair_id)),
        n_images=int(metadata.get("n_images") or 0),
        spring_constant=float(metadata.get("spring_constant") or 0.0),
        use_torchsim=use_torchsim,
        fmax=float(metadata.get("fmax") or 0.0),
        neb_steps=metadata.get("neb_steps"),
        interpolation_method=str(metadata.get("interpolation_method") or "idpp"),
        climb=bool(metadata.get("climb", False)),
        align_endpoints=bool(metadata.get("align_endpoints", True)),
        perturb_sigma=float(metadata.get("perturb_sigma") or 0.0),
        neb_interpolation_mic=bool(metadata.get("neb_interpolation_mic", False)),
        neb_tangent_method=str(
            metadata.get("neb_tangent_method") or DEFAULT_NEB_TANGENT_METHOD
        ),
        use_parallel_neb=bool(metadata.get("use_parallel_neb", False)),
        reactant_energy=metadata.get("reactant_energy"),
        product_energy=metadata.get("product_energy"),
        error=metadata.get("error"),
    )
    result["status"] = "success"
    result["neb_converged"] = True
    result["ts_energy"] = metadata.get("ts_energy")
    result["ts_image_index"] = metadata.get("ts_image_index")
    result["barrier_height"] = metadata.get("barrier_height")
    barrier_forward = metadata.get("barrier_forward")
    if (
        barrier_forward is None
        and result["ts_energy"] is not None
        and result["reactant_energy"] is not None
    ):
        barrier_forward = float(result["ts_energy"]) - float(result["reactant_energy"])
    barrier_reverse = metadata.get("barrier_reverse")
    if (
        barrier_reverse is None
        and result["ts_energy"] is not None
        and result["product_energy"] is not None
    ):
        barrier_reverse = float(result["ts_energy"]) - float(result["product_energy"])
    result["barrier_forward"] = barrier_forward
    result["barrier_reverse"] = barrier_reverse
    result["fidelity_single_step"] = metadata.get("fidelity_single_step")
    result["fidelity_energy_at_bond_change"] = metadata.get(
        "fidelity_energy_at_bond_change"
    )
    n_imag_loaded = metadata.get("n_imaginary_modes")
    result["n_imaginary_modes"] = n_imag_loaded
    result["saddle_verified"] = is_verified_first_order_saddle(result)
    result["ts_imaginary_freq_cm"] = metadata.get("ts_imaginary_freq_cm")
    result["ts_mode_tangent_overlap"] = metadata.get("ts_mode_tangent_overlap")
    for key in TS_MECHANISM_KEYS:
        result[key] = metadata.get(key)
    result["final_fmax"] = metadata.get("final_fmax")
    result["steps_taken"] = metadata.get("steps_taken")
    result["force_calls"] = metadata.get("force_calls")
    result["resumed"] = True
    result["transition_state"] = transition_state

    for label, key in (
        ("reactant", "reactant_structure"),
        ("product", "product_structure"),
    ):
        ep_path = os.path.join(str(output_dir), f"{label}_{pair_id}.xyz")
        if os.path.isfile(ep_path):
            try:
                result[key] = read(ep_path)
            except (OSError, ValueError, UnknownFileTypeError) as exc:
                logger.warning(
                    "Failed to read %s endpoint XYZ %s for pair %s (%s); "
                    "ignoring cached result",
                    label,
                    ep_path,
                    pair_id,
                    exc,
                )
                return None, set()

    roles_with_constraint_metadata: set[str] = set()
    for role, key in _TS_CONSTRAINT_ROLES:
        fix_atoms_key = f"{role}_fix_atoms_indices_json"
        fix_bonds_key = f"{role}_fix_bond_lengths_pairs_json"
        if fix_atoms_key in metadata or fix_bonds_key in metadata:
            roles_with_constraint_metadata.add(role)
        struct = result.get(key)
        if not isinstance(struct, Atoms):
            continue
        fix_atoms = metadata.get(fix_atoms_key)
        fix_bonds = metadata.get(fix_bonds_key)
        if fix_atoms or fix_bonds:
            try:
                reconstruct_constraints_from_index_lists(
                    struct,
                    fix_atoms_indices=fix_atoms,
                    fix_bond_lengths_pairs=fix_bonds,
                )
            except (TypeError, ValueError, IndexError, SCGOValidationError) as exc:
                logger.warning(
                    "Corrupt %s constraint metadata in %s for pair %s (%s); "
                    "ignoring cached result",
                    role,
                    metadata_path,
                    pair_id,
                    exc,
                )
                return None, set()

    for key in _PROVENANCE_KEYS:
        if key in metadata:
            result[key] = metadata[key]
    return result, roles_with_constraint_metadata


def load_completed_neb_result(
    output_dir: str | os.PathLike[str],
    pair_id: str,
) -> dict[str, Any] | None:
    """Return a prior NEB result if ``neb_{pair_id}_metadata.json`` is resume-ready.

    Resume requires ``status == "success"``, ``neb_converged`` true (missing
    treated as not converged), and a readable ``ts_{pair_id}.xyz``. Corrupt or
    incomplete artifacts return ``None`` so the pair is re-run.
    """
    result, _has_constraints = _load_completed_neb_result_with_meta(output_dir, pair_id)
    return result


def serialize_neb_result_fields(result: dict[str, Any]) -> dict[str, Any]:
    """Serialize shared NEB energy, barrier, fidelity, saddle, mechanism, and constraint fields."""
    raw_spring_k = result.get("spring_constant")
    spring_k_json = (
        raw_spring_k
        if isinstance(raw_spring_k, str)
        else _finite_float_or_none(raw_spring_k)
    )
    payload: dict[str, Any] = {
        "pair_id": result["pair_id"],
        "status": result["status"],
        "neb_converged": result.get("neb_converged", False),
        "n_images": result.get("n_images"),
        "spring_constant": spring_k_json,
        "reactant_energy": _finite_float_or_none(result.get("reactant_energy")),
        "product_energy": _finite_float_or_none(result.get("product_energy")),
        "ts_energy": _finite_float_or_none(result.get("ts_energy")),
        "barrier_height": _finite_float_or_none(result.get("barrier_height")),
        "barrier_forward": _finite_float_or_none(result.get("barrier_forward")),
        "barrier_reverse": _finite_float_or_none(result.get("barrier_reverse")),
        "fidelity_single_step": result.get("fidelity_single_step"),
        "fidelity_energy_at_bond_change": result.get("fidelity_energy_at_bond_change"),
        "n_imaginary_modes": result.get("n_imaginary_modes"),
        "saddle_verified": result.get("saddle_verified"),
        "ts_imaginary_freq_cm": _finite_float_or_none(
            result.get("ts_imaginary_freq_cm")
        ),
        "ts_mode_tangent_overlap": _finite_float_or_none(
            result.get("ts_mode_tangent_overlap")
        ),
        "ts_mechanism": result.get("ts_mechanism"),
        **{
            key: _finite_float_or_none(result.get(key))
            for key in TS_MECHANISM_FLOAT_KEYS
        },
        "error": result.get("error"),
    }
    if result["status"] == "success":
        payload["ts_image_index"] = result.get("ts_image_index")
    payload.update(serialize_ts_constraints_metadata(result))
    return payload


def save_neb_result(
    result: dict[str, Any],
    output_dir: str,
    pair_id: str,
    *,
    verbosity: int = 1,
) -> None:
    """Save NEB result: TS and endpoint XYZ (when present) plus metadata JSON.

    Writes:

    - ``ts_{pair_id}.xyz`` on success when a TS geometry is present
    - ``reactant_{pair_id}.xyz`` / ``product_{pair_id}.xyz`` when
      ``reactant_structure`` / ``product_structure`` are on the result dict
    - ``neb_{pair_id}_metadata.json`` (includes schema/version/time and NEB params)

    Metadata uses temp + ``os.replace``. Per-file paths log at verbosity >= 2.
    """
    pair_id = _validate_safe_id(pair_id, "pair_id")
    os.makedirs(output_dir, exist_ok=True)

    ts_path = os.path.join(output_dir, f"ts_{pair_id}.xyz")
    if result["status"] == "success" and result["transition_state"] is not None:
        atomic_write_xyz(
            ts_path, prepare_atoms_for_xyz_export(result["transition_state"])
        )
        log_debug_v(
            logger,
            "Saved TS structure to %s",
            ts_path,
            verbosity=verbosity,
        )
    elif os.path.exists(ts_path):
        with contextlib.suppress(OSError):
            os.unlink(ts_path)

    for label, key in (
        ("reactant", "reactant_structure"),
        ("product", "product_structure"),
    ):
        atoms = result.get(key)
        if atoms is not None:
            ep_path = os.path.join(output_dir, f"{label}_{pair_id}.xyz")
            atomic_write_xyz(ep_path, prepare_atoms_for_xyz_export(atoms))
            log_debug_v(
                logger,
                "Saved %s endpoint structure to %s",
                label,
                ep_path,
                verbosity=verbosity,
            )

    extra = {key: result[key] for key in _PROVENANCE_KEYS if key in result}
    extra["neb_backend"] = (
        "torchsim" if result.get("use_torchsim") else result.get("neb_backend", "ase")
    )
    metadata = output_json_provenance(extra=extra)
    metadata.update(serialize_neb_result_fields(result))
    metadata.update(
        {
            "final_fmax": _finite_float_or_none(result.get("final_fmax")),
            "steps_taken": result.get("steps_taken"),
            "force_calls": result.get("force_calls"),
            "neb_tangent_method": result.get("neb_tangent_method"),
        }
    )

    metadata_path = os.path.join(output_dir, f"neb_{pair_id}_metadata.json")
    atomic_write_json(metadata_path, metadata, tmp_prefix=".tmp_neb_")

    log_debug_v(
        logger,
        "Saved NEB metadata to %s",
        metadata_path,
        verbosity=verbosity,
    )


def resume_completed_pair(
    pair_dir: str | os.PathLike[str],
    pair_id: str,
    minima: list[tuple[float, Any]],
    i: int,
    j: int,
    *,
    system_type: SystemType,
    ts_target_mode: str | None = "any",
    freeze_core_geometry: bool = False,
    require_first_order_saddle: bool = True,
) -> dict[str, Any] | None:
    """Load a completed pair result (or ``None``) and stamp ``system_type`` / traceability."""
    resumed, roles_with_constraint_metadata = _load_completed_neb_result_with_meta(
        pair_dir, pair_id
    )
    if resumed is None:
        return None
    if require_first_order_saddle and not is_verified_first_order_saddle(resumed):
        return None
    if "freeze_core_geometry" in resumed and bool(
        resumed.get("freeze_core_geometry")
    ) != bool(freeze_core_geometry):
        return None
    eff_target = effective_cluster_adsorbate_target_mode(
        ts_target_mode,
        freeze_core_geometry=freeze_core_geometry,
        param_name="ts_target_mode",
    )
    if eff_target != "any":
        if system_type in CLUSTER_ADSORBATE_SYSTEM_TYPES:
            if resumed.get("ts_mechanism") != eff_target:
                return None
        elif (
            resumed.get("ts_mechanism") is not None
            and resumed.get("ts_mechanism") != eff_target
        ):
            return None
    if minima and 0 <= i < len(minima) and 0 <= j < len(minima):
        saved_prov = resumed.get("minima_provenance")
        if isinstance(saved_prov, list) and len(saved_prov) == 2:
            cur_provs = (
                minima_provenance_dict(minima, i),
                minima_provenance_dict(minima, j),
            )
            for saved_p, cur_p in zip(saved_prov, cur_provs, strict=True):
                if not isinstance(saved_p, dict):
                    continue
                for id_key in ("unique_id", "final_id", "confid"):
                    sv = saved_p.get(id_key)
                    cv = cur_p.get(id_key)
                    if sv is not None and cv is not None and str(sv) != str(cv):
                        return None
                se = _finite_float_or_none(saved_p.get("energy"))
                ce = _finite_float_or_none(cur_p.get("energy"))
                if se is not None and ce is not None and abs(se - ce) > 1e-3:
                    return None
        # Saved reactant, aligned product, and TS structures all share the aligned
        # reactant (min_i) atom-index frame; never apply unpermuted min_j indices.
        min_i = minima[i][1]
        if min_i is not None:
            for role, key in _TS_CONSTRAINT_ROLES:
                if role not in roles_with_constraint_metadata:
                    _restore_compatible_constraints_from_minimum(
                        resumed.get(key), min_i
                    )
    resumed["system_type"] = system_type
    if "minima_indices" not in resumed:
        attach_minima_traceability(resumed, minima, i, j)
    return resumed


def record_pair_result(
    result: dict[str, Any],
    minima: list[tuple[float, Any]],
    i: int,
    j: int,
    *,
    pair_dir: str | os.PathLike[str],
    pair_id: str,
    system_type: SystemType,
    verbosity: int = 1,
    save: bool = True,
    save_fn: Callable[..., None] | None = None,
) -> None:
    """Stamp ``system_type`` + minima traceability; ``save_fn`` lets runners keep test patches."""
    result["system_type"] = system_type
    attach_minima_traceability(result, minima, i, j)
    if save:
        (save_fn or save_neb_result)(
            result, str(pair_dir), pair_id, verbosity=verbosity
        )


def record_skipped_pair(
    neb_cfg: NebRunConfig,
    minima: list[tuple[float, Any]],
    i: int,
    j: int,
    *,
    pair_dir: str | os.PathLike[str],
    pair_id: str,
    reactant_energy: float,
    product_energy: float,
    error: str,
    use_torchsim: bool,
    use_parallel_neb: bool = False,
    verbosity: int = 1,
    save_fn: Callable[..., None] | None = None,
    status: str = "skipped",
) -> dict[str, Any]:
    """Build, stamp, persist (``save=True``), and return a skipped or failed pair result."""
    res = make_ts_result_from_config(
        neb_cfg,
        pair_id=pair_id,
        use_torchsim=use_torchsim,
        use_parallel_neb=use_parallel_neb,
        reactant_energy=float(reactant_energy),
        product_energy=float(product_energy),
        error=error,
    )
    res["status"] = status
    record_pair_result(
        res,
        minima,
        i,
        j,
        pair_dir=pair_dir,
        pair_id=pair_id,
        system_type=neb_cfg.system_type,
        verbosity=verbosity,
        save=True,
        save_fn=save_fn or save_neb_result,
    )
    return res
