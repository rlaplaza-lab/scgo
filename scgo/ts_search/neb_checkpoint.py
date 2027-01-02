"""TS result schema, checkpoint persistence, resume, and pair error tracking."""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Mapping, Sequence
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
    DEFAULT_MIN_TS_MODE_TANGENT_OVERLAP,
    DEFAULT_NEB_TANGENT_METHOD,
    HESSIAN_MAX_MOBILE,
    is_auto_sentinel,
)
from scgo.exceptions import (
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.metadata.atoms import get_tag, pop_tags, set_tags
from scgo.metadata.provenance import output_json_provenance
from scgo.system_types import (
    CLUSTER_ADSORBATE_SYSTEM_TYPES,
    SystemType,
    effective_cluster_adsorbate_target_mode,
    get_system_policy,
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

_RESUME_ENDPOINT_ENERGY_TOL_EV: float = 1e-3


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
    """Return True iff ``result`` is a verified first-order saddle.

    Requires ``n_imaginary_modes == 1`` and, when present and finite, a
    ``ts_mode_tangent_overlap`` meeting ``DEFAULT_MIN_TS_MODE_TANGENT_OVERLAP``.
    Strictly rejects ``None``, ``bool``, non-integer values, and any integer
    count other than ``1``. Missing/``None`` tangent overlap remains permissive
    for single-point or legacy results without a band tangent.
    """
    n_imag = result.get("n_imaginary_modes")
    if isinstance(n_imag, bool) or not isinstance(n_imag, (int, np.integer)):
        return False
    if int(n_imag) != 1:
        return False
    overlap = _finite_float_or_none(result.get("ts_mode_tangent_overlap"))
    return overlap is None or overlap >= float(DEFAULT_MIN_TS_MODE_TANGENT_OVERLAP)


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
    return _validate_path_segment(value, label, disallow_double_dot=True)


def _clear_cached_energy_tags(atoms: Atoms) -> None:
    """Clear stale energy and force metadata after transforming atomic coordinates."""
    pop_tags(atoms, "raw_score", "potential_energy")
    atoms.arrays.pop("forces", None)
    atoms.calc = None


def _extract_relaxed_forces(relaxed_atoms: Atoms) -> np.ndarray | None:
    """Return cached raw PES forces from a relaxed ``Atoms`` object, or ``None``."""
    forces = None
    if relaxed_atoms.calc is not None:
        results = getattr(relaxed_atoms.calc, "results", None)
        if isinstance(results, dict):
            forces = results.get("forces")
    if forces is None:
        forces = relaxed_atoms.arrays.get("forces")
    if forces is None and relaxed_atoms.calc is not None:
        with contextlib.suppress(AttributeError, NotImplementedError):
            forces = relaxed_atoms.get_forces(apply_constraint=False)
    if forces is None or getattr(forces, "size", 0) == 0:
        return None
    return np.asarray(forces, dtype=float)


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
    forces = _extract_relaxed_forces(relaxed_atoms)
    if forces is not None:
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
    if neb_cfg.calculator_identity is not None:
        res["calculator_identity"] = dict(neb_cfg.calculator_identity)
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
    "calculator_identity",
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


_LOAD_PROVENANCE_KEYS = (
    "system_type",
    "ts_target_mode",
    "freeze_core_geometry",
    "calculator_identity",
    "minima_indices",
    "minima_provenance",
)

_TS_CONSTRAINT_ROLES: tuple[tuple[str, str], ...] = (
    ("reactant", "reactant_structure"),
    ("product", "product_structure"),
    ("transition_state", "transition_state"),
)

# Shared scalar schema driving both serialize_neb_result_fields and load_completed_neb_result:
# (field_name, is_finite_float).
_RESULT_SCALAR_SCHEMA: tuple[tuple[str, bool], ...] = (
    ("ts_energy", True),
    ("barrier_height", True),
    ("barrier_forward", True),
    ("barrier_reverse", True),
    ("fidelity_single_step", False),
    ("fidelity_energy_at_bond_change", False),
    ("n_imaginary_modes", False),
    ("ts_imaginary_freq_cm", True),
    ("ts_mode_tangent_overlap", True),
    ("ts_mechanism", False),
    *((key, True) for key in TS_MECHANISM_FLOAT_KEYS),
)
_LOAD_EXTRA_FIELDS: tuple[str, ...] = (
    "ts_image_index",
    "final_fmax",
    "steps_taken",
    "force_calls",
)


def load_completed_neb_result(
    output_dir: str | os.PathLike[str],
    pair_id: str,
) -> dict[str, Any] | None:
    """Return a prior NEB result if ``neb_{pair_id}_metadata.json`` is resume-ready.

    Resume requires ``status == "success"``, ``neb_converged`` true (missing
    treated as not converged), and a readable ``ts_{pair_id}.xyz``. Corrupt or
    incomplete artifacts return ``None`` so the pair is re-run.
    """
    pair_id = _validate_safe_id(pair_id, "pair_id")
    metadata_path = os.path.join(str(output_dir), f"neb_{pair_id}_metadata.json")
    if not os.path.isfile(metadata_path):
        return None
    try:
        with open(metadata_path) as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(metadata, dict) or metadata.get("status") != "success":
        return None
    if not bool(metadata.get("neb_converged", False)):
        return None
    if (
        _finite_float_or_none(metadata.get("ts_energy")) is None
        or _finite_float_or_none(metadata.get("barrier_height")) is None
    ):
        logger.warning(
            "Corrupt success metadata in %s for pair %s (missing finite ts_energy/barrier_height); ignoring cached result",
            metadata_path,
            pair_id,
        )
        return None

    ts_path = os.path.join(str(output_dir), f"ts_{pair_id}.xyz")
    if not os.path.isfile(ts_path):
        return None
    try:
        transition_state = read(ts_path)
    except (OSError, ValueError, UnknownFileTypeError):
        return None

    raw_backend = metadata.get("neb_backend")
    if not isinstance(raw_backend, str) or raw_backend.strip().lower() not in {
        "torchsim",
        "ase",
    }:
        logger.warning(
            "Corrupt or missing neb_backend (%r) in %s for pair %s; ignoring cached result",
            raw_backend,
            metadata_path,
            pair_id,
        )
        return None
    neb_backend = raw_backend.strip().lower()
    use_torchsim = neb_backend == "torchsim"

    raw_n_images = metadata.get("n_images")
    if (
        isinstance(raw_n_images, bool)
        or not isinstance(raw_n_images, (int, np.integer))
        or int(raw_n_images) < 1
    ):
        logger.warning(
            "Corrupt or missing n_images (%r) in %s for pair %s; ignoring cached result",
            raw_n_images,
            metadata_path,
            pair_id,
        )
        return None
    n_images_val = int(raw_n_images)

    spring_k_val = _finite_float_or_none(metadata.get("spring_constant"))
    if spring_k_val is None or spring_k_val <= 0.0:
        logger.warning(
            "Corrupt or missing spring_constant (%r) in %s for pair %s; ignoring cached result",
            metadata.get("spring_constant"),
            metadata_path,
            pair_id,
        )
        return None

    try:
        result = make_ts_result(
            pair_id=str(metadata.get("pair_id", pair_id)),
            n_images=n_images_val,
            spring_constant=spring_k_val,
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
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Corrupt scalar metadata in %s for pair %s (%s); ignoring cached result",
            metadata_path,
            pair_id,
            exc,
        )
        return None

    # Preserve absence of band-definition keys so _band_definition_matches fails
    # closed on incomplete metadata rather than matching fabricated defaults.
    for band_key in (
        "interpolation_method",
        "climb",
        "align_endpoints",
        "perturb_sigma",
        "neb_interpolation_mic",
        "neb_tangent_method",
    ):
        if band_key not in metadata or metadata[band_key] is None:
            result.pop(band_key, None)

    result["neb_backend"] = neb_backend

    result["status"] = "success"
    result["neb_converged"] = True
    for key, _is_float in _RESULT_SCALAR_SCHEMA:
        result[key] = metadata.get(key)
    for key in _LOAD_EXTRA_FIELDS:
        result[key] = metadata.get(key)
    result["saddle_verified"] = is_verified_first_order_saddle(result)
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
                return None

    for role, key in _TS_CONSTRAINT_ROLES:
        struct = result.get(key)
        if not isinstance(struct, Atoms):
            continue
        fix_atoms = metadata.get(f"{role}_fix_atoms_indices_json")
        fix_bonds = metadata.get(f"{role}_fix_bond_lengths_pairs_json")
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
                return None

    for key in _LOAD_PROVENANCE_KEYS:
        if key in metadata:
            result[key] = metadata[key]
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
        "saddle_verified": result.get("saddle_verified"),
        **{
            key: (
                _finite_float_or_none(result.get(key)) if is_float else result.get(key)
            )
            for key, is_float in _RESULT_SCALAR_SCHEMA
        },
        "error": result.get("error"),
    }
    if result["status"] == "success":
        payload["ts_image_index"] = result.get("ts_image_index")
    for role, key in _TS_CONSTRAINT_ROLES:
        struct = result.get(key)
        if struct is None:
            continue
        lists = extract_constraint_index_lists(struct)
        if lists["fix_atoms_indices"]:
            payload[f"{role}_fix_atoms_indices_json"] = lists["fix_atoms_indices"]
        if lists["fix_bond_lengths_pairs"]:
            payload[f"{role}_fix_bond_lengths_pairs_json"] = lists[
                "fix_bond_lengths_pairs"
            ]
    return payload


def save_neb_result(
    result: dict[str, Any],
    output_dir: str,
    pair_id: str,
    *,
    verbosity: int = 1,
) -> None:
    """Save NEB result: TS and endpoint XYZ (on success) plus metadata JSON.

    Unlinks stale ``ts_{pair_id}.xyz``, ``reactant_{pair_id}.xyz``, and
    ``product_{pair_id}.xyz`` on failed/skipped saves so prior success artifacts
    cannot linger. Metadata uses temp + ``os.replace``.
    """
    pair_id = _validate_safe_id(pair_id, "pair_id")
    os.makedirs(output_dir, exist_ok=True)
    metadata_path = os.path.join(output_dir, f"neb_{pair_id}_metadata.json")
    # Invalidate any prior metadata before overwriting XYZ geometries so an
    # interrupted write can never pair new XYZs with stale metadata on resume.
    with contextlib.suppress(FileNotFoundError, OSError):
        os.unlink(metadata_path)

    is_success = result["status"] == "success"
    for prefix, key in (
        ("ts", "transition_state"),
        ("reactant", "reactant_structure"),
        ("product", "product_structure"),
    ):
        xyz_path = os.path.join(output_dir, f"{prefix}_{pair_id}.xyz")
        atoms = result.get(key)
        if is_success and atoms is not None:
            atomic_write_xyz(xyz_path, prepare_atoms_for_xyz_export(atoms))
            log_debug_v(
                logger,
                "Saved %s structure to %s",
                prefix,
                xyz_path,
                verbosity=verbosity,
            )
        elif os.path.exists(xyz_path):
            with contextlib.suppress(OSError):
                os.unlink(xyz_path)

    extra = {key: result[key] for key in _PROVENANCE_KEYS if key in result}
    extra["neb_backend"] = "torchsim" if result.get("use_torchsim") else "ase"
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

    atomic_write_json(metadata_path, metadata, tmp_prefix=".tmp_neb_")

    log_debug_v(
        logger,
        "Saved NEB metadata to %s",
        metadata_path,
        verbosity=verbosity,
    )


def _band_definition_matches(
    resumed: Mapping[str, Any],
    *,
    neb_n_images: int | str | None = None,
    neb_spring_constant: float | str | None = None,
    neb_steps: int | str | None = None,
    neb_interpolation_method: str | None = None,
    neb_interpolation_mic: bool | None = None,
    neb_align_endpoints: bool | None = None,
    neb_perturb_sigma: float | None = None,
    neb_climb: bool | None = None,
    neb_tangent_method: str | None = None,
    neb_backend: str | None = None,
) -> bool:
    """Return True iff saved NEB band configuration matches requested non-auto parameters."""
    if neb_n_images is not None and not is_auto_sentinel(neb_n_images):
        saved_imgs = resumed.get("n_images")
        if saved_imgs is None or int(saved_imgs) != int(neb_n_images):
            return False
    if neb_spring_constant is not None and not is_auto_sentinel(neb_spring_constant):
        saved_k = _finite_float_or_none(resumed.get("spring_constant"))
        if saved_k is None or not math.isclose(
            saved_k, float(neb_spring_constant), rel_tol=1e-6, abs_tol=1e-9
        ):
            return False
    if neb_steps is not None and not is_auto_sentinel(neb_steps):
        saved_steps = resumed.get("neb_steps")
        if saved_steps is None or is_auto_sentinel(saved_steps):
            return False
        if int(saved_steps) != int(neb_steps):
            return False
    if neb_interpolation_method is not None:
        saved_interp = resumed.get("interpolation_method")
        if (
            saved_interp is None
            or str(saved_interp).strip().lower()
            != str(neb_interpolation_method).strip().lower()
        ):
            return False
    if neb_interpolation_mic is not None and (
        "neb_interpolation_mic" not in resumed
        or bool(resumed.get("neb_interpolation_mic")) != bool(neb_interpolation_mic)
    ):
        return False
    if neb_align_endpoints is not None and (
        "align_endpoints" not in resumed
        or bool(resumed.get("align_endpoints")) != bool(neb_align_endpoints)
    ):
        return False
    if neb_perturb_sigma is not None:
        saved_sigma = _finite_float_or_none(resumed.get("perturb_sigma"))
        if saved_sigma is None or not math.isclose(
            saved_sigma, float(neb_perturb_sigma), rel_tol=1e-6, abs_tol=1e-9
        ):
            return False
    if neb_climb is not None and (
        "climb" not in resumed or bool(resumed.get("climb")) != bool(neb_climb)
    ):
        return False
    if neb_tangent_method is not None:
        saved_tan = resumed.get("neb_tangent_method")
        if (
            saved_tan is None
            or str(saved_tan).strip().lower() != str(neb_tangent_method).strip().lower()
        ):
            return False
    if neb_backend is not None:
        saved_backend = resumed.get("neb_backend")
        if saved_backend is None:
            saved_backend = (
                "torchsim" if bool(resumed.get("use_torchsim", False)) else "ase"
            )
        if str(saved_backend).strip().lower() != str(neb_backend).strip().lower():
            return False
    return True


def resume_completed_pair(
    pair_dir: str | os.PathLike[str],
    pair_id: str,
    minima: list[tuple[float, Any]],
    i: int,
    j: int,
    *,
    neb_cfg: NebRunConfig | None = None,
    system_type: SystemType | None = None,
    ts_target_mode: str | None | _Unset = _UNSET,
    freeze_core_geometry: bool | None = None,
    require_first_order_saddle: bool | None = None,
    neb_fmax: float | None | _Unset = _UNSET,
    neb_n_images: int | str | None | _Unset = _UNSET,
    neb_spring_constant: float | str | None | _Unset = _UNSET,
    neb_steps: int | str | None | _Unset = _UNSET,
    neb_interpolation_method: str | None | _Unset = _UNSET,
    neb_interpolation_mic: bool | None | _Unset = _UNSET,
    neb_align_endpoints: bool | None | _Unset = _UNSET,
    neb_perturb_sigma: float | None | _Unset = _UNSET,
    neb_climb: bool | None | _Unset = _UNSET,
    neb_tangent_method: str | None | _Unset = _UNSET,
    neb_backend: str | None = None,
    calculator_identity: dict[str, Any] | None | _Unset = _UNSET,
) -> dict[str, Any] | None:
    """Load a completed pair result (or ``None``) and stamp ``system_type`` / traceability."""
    eff_system_type = (
        system_type
        if system_type is not None
        else (neb_cfg.system_type if neb_cfg is not None else None)
    )
    if eff_system_type is None:
        raise SCGOValidationError(
            "resume_completed_pair requires either neb_cfg or system_type"
        )

    def _pick(raw: Any, attr: str, default: Any = None) -> Any:
        if not isinstance(raw, _Unset):
            return raw
        return getattr(neb_cfg, attr) if neb_cfg is not None else default

    eff_target_mode = _pick(ts_target_mode, "ts_target_mode", "any")
    eff_freeze_core = (
        bool(neb_cfg.freeze_core_geometry)
        if (freeze_core_geometry is None and neb_cfg is not None)
        else bool(freeze_core_geometry or False)
    )
    eff_require_saddle = (
        bool(neb_cfg.require_first_order_saddle)
        if (require_first_order_saddle is None and neb_cfg is not None)
        else (
            True
            if require_first_order_saddle is None
            else bool(require_first_order_saddle)
        )
    )
    eff_fmax = _pick(neb_fmax, "neb_fmax")
    eff_calc_identity = _pick(calculator_identity, "calculator_identity")

    resumed = load_completed_neb_result(pair_dir, pair_id)
    if resumed is None:
        return None
    saved_system_type = resumed.get("system_type")
    if saved_system_type is None or str(saved_system_type) != str(eff_system_type):
        return None
    if eff_calc_identity is not None:
        saved_calc_id = resumed.get("calculator_identity")
        if saved_calc_id != eff_calc_identity:
            logger.debug(
                "Ignoring cached NEB result for pair %s due to calculator/model identity mismatch",
                pair_id,
            )
            return None
    if eff_fmax is not None:
        saved_fmax = _finite_float_or_none(resumed.get("fmax"))
        if (
            saved_fmax is None
            or saved_fmax <= 0.0
            or saved_fmax > float(eff_fmax) * (1.0 + 1e-6)
        ):
            return None
    if not _band_definition_matches(
        resumed,
        neb_n_images=_pick(neb_n_images, "neb_n_images"),
        neb_spring_constant=_pick(neb_spring_constant, "neb_spring_constant"),
        neb_steps=_pick(neb_steps, "neb_steps"),
        neb_interpolation_method=_pick(
            neb_interpolation_method, "neb_interpolation_method"
        ),
        neb_interpolation_mic=_pick(neb_interpolation_mic, "neb_interpolation_mic"),
        neb_align_endpoints=_pick(neb_align_endpoints, "neb_align_endpoints"),
        neb_perturb_sigma=_pick(neb_perturb_sigma, "neb_perturb_sigma"),
        neb_climb=_pick(neb_climb, "neb_climb"),
        neb_tangent_method=_pick(neb_tangent_method, "neb_tangent_method"),
        neb_backend=neb_backend,
    ):
        logger.debug(
            "Ignoring cached NEB result for pair %s due to band configuration change",
            pair_id,
        )
        return None
    if get_system_policy(eff_system_type).needs_supported_deposit_validation and (
        resumed.get("reactant_structure") is None
        or resumed.get("product_structure") is None
    ):
        return None
    if eff_require_saddle and not is_verified_first_order_saddle(resumed):
        return None
    eff_max_barrier = _pick(_UNSET, "neb_max_spurious_barrier")
    if eff_max_barrier is not None:
        saved_barrier = _finite_float_or_none(resumed.get("barrier_height"))
        if saved_barrier is not None and saved_barrier > float(eff_max_barrier):
            return None
    if bool(resumed.get("freeze_core_geometry", False)) != eff_freeze_core:
        return None
    eff_target = effective_cluster_adsorbate_target_mode(
        eff_target_mode,
        freeze_core_geometry=eff_freeze_core,
        param_name="ts_target_mode",
    )
    if eff_target != "any":
        if eff_system_type in CLUSTER_ADSORBATE_SYSTEM_TYPES:
            if resumed.get("ts_mechanism") != eff_target:
                return None
        elif (
            resumed.get("ts_mechanism") is not None
            and resumed.get("ts_mechanism") != eff_target
        ):
            return None
    if minima and 0 <= i < len(minima) and 0 <= j < len(minima):
        saved_prov = resumed.get("minima_provenance")
        if not (isinstance(saved_prov, list) and len(saved_prov) == 2):
            return None
        cur_provs = (
            minima_provenance_dict(minima, i),
            minima_provenance_dict(minima, j),
        )
        for saved_p, cur_p in zip(saved_prov, cur_provs, strict=True):
            if not isinstance(saved_p, dict):
                return None
            matched_field = False
            for id_key in ("unique_id", "final_id", "confid"):
                sv = saved_p.get(id_key)
                cv = cur_p.get(id_key)
                if sv is not None and cv is not None:
                    if str(sv) != str(cv):
                        return None
                    matched_field = True
            se = _finite_float_or_none(saved_p.get("energy"))
            ce = _finite_float_or_none(cur_p.get("energy"))
            if se is not None and ce is not None:
                if abs(se - ce) > _RESUME_ENDPOINT_ENERGY_TOL_EV:
                    return None
                matched_field = True
            if not matched_field:
                return None
    resumed["system_type"] = eff_system_type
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
) -> None:
    """Stamp ``system_type`` + minima traceability and optionally persist the pair result."""
    result["system_type"] = system_type
    attach_minima_traceability(result, minima, i, j)
    if save:
        save_neb_result(result, str(pair_dir), pair_id, verbosity=verbosity)
