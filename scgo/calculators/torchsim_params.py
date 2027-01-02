"""Model-identity kwargs and result finalization shared by TorchSim relaxers."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from scgo.calculators.ase_batch_relaxer import finalize_non_finite_atoms_tags
from scgo.calculators.dispersion import (
    MATPES_R2SCAN_MODEL,
    dispersion_xc_for_mace_kwargs,
)
from scgo.exceptions import SCGORuntimeError, SCGOValidationError
from scgo.metadata.atoms import pop_tags
from scgo.utils.helpers import ensure_float64_forces

_CANONICAL_MODEL_KIND = {
    "mace": "mace",
    "fairchem": "fairchem",
    "uma": "fairchem",
    "upet": "upet",
    "metatomic": "upet",
}


def canonical_model_kind(name: str) -> str | None:
    """``mace``, ``fairchem`` (``uma``), or ``upet`` (``metatomic``). Unknown is ``None``."""
    return _CANONICAL_MODEL_KIND.get(str(name).strip().lower())


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def build_torchsim_params(
    calc_name: str,
    calculator_kwargs: Mapping[str, Any] | None,
    *,
    allow_missing_model_name: bool = False,
) -> dict[str, Any]:
    """Model fields for a calculator name or relaxer kind. No device or live model."""
    ck = calculator_kwargs or {}
    kind = canonical_model_kind(calc_name)
    if kind == "fairchem":
        model_name = _as_optional_str(ck.get("model_name"))
        task_name = _as_optional_str(ck.get("task_name"))
        if not allow_missing_model_name and (model_name is None or task_name is None):
            raise SCGOValidationError(
                "TorchSim fairchem/UMA configuration requires "
                "calculator_kwargs with 'model_name' and 'task_name'."
            )
        return {
            "model_kind": "fairchem",
            "fairchem_model_name": model_name,
            "fairchem_task_name": task_name,
        }
    if kind == "upet":
        model_name = _as_optional_str(ck.get("model_name"))
        checkpoint_path = ck.get("checkpoint_path")
        if (
            not allow_missing_model_name
            and model_name is None
            and not _as_optional_str(checkpoint_path)
        ):
            raise SCGOValidationError(
                "TorchSim UPET configuration requires "
                "calculator_kwargs with 'model_name' or 'checkpoint_path'."
            )
        return {
            "model_kind": "upet",
            "upet_model_name": model_name,
            "upet_version": ck.get("version"),
            "upet_checkpoint_path": checkpoint_path,
            "upet_non_conservative": bool(ck.get("non_conservative", False)),
        }
    if kind == "mace":
        model_name = _as_optional_str(ck.get("model_name"))
        return {
            "model_kind": "mace",
            "mace_model_name": (
                model_name
                if (model_name is not None or allow_missing_model_name)
                else MATPES_R2SCAN_MODEL
            ),
            "dispersion_xc": dispersion_xc_for_mace_kwargs(ck),
        }
    raise SCGOValidationError(f"Unknown TorchSim calculator {calc_name!r}")


def _reattach_input_metadata(relaxed: Atoms, source: Atoms) -> None:
    """Copy ``tags`` / ``constraints`` / ``info`` from the input onto an output."""
    if len(relaxed) == len(source):
        relaxed.set_tags(source.get_tags())
        if source.constraints:
            relaxed.set_constraint(copy.deepcopy(source.constraints))
    for key, value in source.info.items():
        if key in relaxed.info:
            continue
        if key == "data" or isinstance(value, (dict, list, set, bytearray, np.ndarray)):
            try:
                relaxed.info[key] = copy.deepcopy(value)
            except (TypeError, copy.Error):
                relaxed.info[key] = value.copy() if hasattr(value, "copy") else value
        else:
            relaxed.info[key] = value


def _finalize_torchsim_atoms(
    out: Atoms,
    reference: Atoms,
    energy: float,
    *,
    forces: np.ndarray | None = None,
    relaxation_steps: int | None = None,
    final_fmax: float | None = None,
    relax_converged: bool | None = None,
    reattach_metadata: bool = False,
) -> Atoms:
    """Apply shared static/optimize result finalization to one Atoms object."""
    if reattach_metadata:
        _reattach_input_metadata(out, reference)
    positions_finite = bool(np.all(np.isfinite(out.get_positions())))
    energy_finite = math.isfinite(energy)
    if forces is not None:
        forces_arr = np.asarray(forces, dtype=np.float64)
        if forces_arr.shape != (len(out), 3):
            raise SCGORuntimeError(
                f"Forces shape mismatch: expected ({len(out)}, 3), "
                f"got {forces_arr.shape}"
            )
        if energy_finite and positions_finite and bool(np.all(np.isfinite(forces_arr))):
            # Mirror perform_local_relaxation: SPC holds unprojected forces and
            # ensure_float64_forces projects constraint-adjusted forces into arrays['forces'].
            out.calc = SinglePointCalculator(out, energy=energy, forces=forces_arr)
            ensure_float64_forces(out)
        elif energy_finite and positions_finite:
            out.arrays.pop("forces", None)
            out.calc = SinglePointCalculator(out, energy=energy)
        else:
            out.arrays.pop("forces", None)
            out.calc = None
    else:
        out.arrays.pop("forces", None)
        out.calc = (
            SinglePointCalculator(out, energy=energy)
            if (energy_finite and positions_finite)
            else None
        )
    if (
        final_fmax is None
        and energy_finite
        and positions_finite
        and "forces" in out.arrays
    ):
        proj_forces = np.asarray(out.arrays["forces"], dtype=np.float64)
        final_fmax = (
            float(np.linalg.norm(proj_forces, axis=1).max())
            if len(proj_forces) > 0
            else 0.0
        )
    tag_kwargs: dict[str, Any] = {}
    if relaxation_steps is not None:
        tag_kwargs["relaxation_steps"] = relaxation_steps
    if final_fmax is not None and math.isfinite(final_fmax):
        tag_kwargs["final_fmax"] = float(final_fmax)
    else:
        pop_tags(out, "final_fmax")
    if relax_converged is not None:
        tag_kwargs["relax_converged"] = bool(relax_converged)
    finite_tags = {**tag_kwargs, "potential_energy": energy, "raw_score": -energy}
    finalize_non_finite_atoms_tags(
        out,
        energy,
        extra_tags=tag_kwargs,
        finite_tags=finite_tags,
        source_label="TorchSim",
    )
    return out
