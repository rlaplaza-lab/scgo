"""DFT-D3(BJ) correction shared by the ASE and TorchSim MACE paths.

Coefficients are the simple-dftd3 ``r2scan`` / ``d3.bj`` parameters
(Ehlert et al., J. Chem. Phys. 154, 061101, 2021). Both paths use
TorchSim's ``D3DispersionModel`` (nvalchemiops), not ``mace_mp(dispersion=True)``.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

from scgo.calculators.torch_device import (
    as_torch_device,
    canonical_cuda_device_key,
    is_cuda_device,
    resolve_torch_dtype,
)
from scgo.exceptions import SCGOValidationError
from scgo.utils.cuda import (
    clear_oom_traceback,
    is_cuda_oom_error,
    release_gpu_memory,
)

# MatPES r²SCAN checkpoint. The only MACE model this correction is valid for.
MATPES_R2SCAN_MODEL = "mace_matpes_0"
R2SCAN_DISPERSION_XC = "r2scan"

# simple-dftd3 assets/parameters.toml [parameter.r2scan] d3.bj. s6 is the
# D3(BJ) default of 1.
R2SCAN_D3BJ_A1 = 0.49484001
R2SCAN_D3BJ_A2 = 5.73083694
R2SCAN_D3BJ_S8 = 0.78981345
R2SCAN_D3BJ_S6 = 1.0


class _DispersionUnset:
    """Marker: dispersion follows the MatPES r²SCAN default."""

    def __repr__(self) -> str:
        return "DISPERSION_UNSET"


DISPERSION_UNSET: _DispersionUnset = _DispersionUnset()
# Static type alias used on ``MACE`` and ``TorchSimBatchRelaxer`` signatures so
# ``DISPERSION_UNSET`` type-checks cleanly; ``None`` turns the correction off,
# and omitting the argument follows the MatPES default. Sphinx ignores the
# private ``_DispersionUnset`` marker cross-reference via ``nitpick_ignore`` in
# ``docs/source/conf.py``.
DispersionXC = str | None | _DispersionUnset


# Canonical MatPES r2SCAN checkpoint URL (referenced by MaceUrls.mace_matpes_0).
MATPES_R2SCAN_URL = (
    "https://github.com/ACEsuit/mace-foundations/releases/download/"
    "mace_matpes_0/MACE-matpes-r2scan-omat-ft.model"
)


def _is_matpes_r2scan_model(model_name: Any) -> bool:
    """Return True for ``mace_matpes_0`` or its canonical ``MaceUrls`` URL."""
    return isinstance(model_name, str) and model_name.strip() in (
        MATPES_R2SCAN_MODEL,
        MATPES_R2SCAN_URL,
    )


def resolve_mace_dispersion_xc(
    model_name: str,
    dispersion_xc: DispersionXC = DISPERSION_UNSET,
) -> str | None:
    """Return the dispersion functional for an ASE MACE calculator.

    Unset means r²SCAN-D3 on ``mace_matpes_0`` and no correction otherwise.
    ``None`` turns the correction off. Any other combination raises.
    """
    if isinstance(dispersion_xc, _DispersionUnset):
        if _is_matpes_r2scan_model(model_name):
            return R2SCAN_DISPERSION_XC
        return None
    if dispersion_xc is not None and not isinstance(dispersion_xc, str):
        raise SCGOValidationError(
            f"dispersion_xc must be a string or None, got {type(dispersion_xc).__name__}."
        )
    return _require_r2scan_on_matpes(
        model_name=model_name,
        dispersion_xc=dispersion_xc,
    )


def resolve_relaxer_dispersion_xc(
    *,
    model_kind: str,
    mace_model_name: str,
    dispersion_xc: DispersionXC,
    supplied_model: bool,
) -> str | None:
    """Return the dispersion functional for a TorchSim relaxer.

    A caller-supplied ``model`` is left bare unless ``dispersion_xc`` is set
    explicitly. Loading the default MatPES checkpoint applies r²SCAN-D3.
    """
    kind = str(model_kind or "mace").strip().lower()
    if isinstance(dispersion_xc, _DispersionUnset):
        if (
            not supplied_model
            and kind == "mace"
            and _is_matpes_r2scan_model(mace_model_name)
        ):
            return R2SCAN_DISPERSION_XC
        return None
    if dispersion_xc is None:
        return None
    if not isinstance(dispersion_xc, str):
        raise SCGOValidationError(
            f"dispersion_xc must be a string or None, got {type(dispersion_xc).__name__}."
        )
    if kind != "mace":
        raise SCGOValidationError(
            "dispersion_xc is only supported for MACE "
            f"({MATPES_R2SCAN_MODEL!r}). Got model_kind={model_kind!r}, "
            f"dispersion_xc={dispersion_xc!r}."
        )
    return _require_r2scan_on_matpes(
        model_name=mace_model_name,
        dispersion_xc=dispersion_xc,
    )


def _require_r2scan_on_matpes(
    *,
    model_name: str,
    dispersion_xc: str | None,
) -> str | None:
    if dispersion_xc is None:
        return None
    if dispersion_xc == R2SCAN_DISPERSION_XC and _is_matpes_r2scan_model(model_name):
        return R2SCAN_DISPERSION_XC
    raise SCGOValidationError(
        f"DFT-D3(BJ) dispersion_xc={R2SCAN_DISPERSION_XC!r} applies only to "
        f"MACE model {MATPES_R2SCAN_MODEL!r}. Got model_name={model_name!r}, "
        f"dispersion_xc={dispersion_xc!r}. Pass dispersion_xc=None for other "
        "MACE checkpoints (mace_off already includes dispersion; the PBE "
        "checkpoints are not r²SCAN)."
    )


def dispersion_xc_for_mace_kwargs(
    calculator_kwargs: Mapping[str, Any] | None,
) -> str | None:
    """Resolve dispersion for a MACE ``calculator_kwargs`` dict.

    A missing ``dispersion_xc`` follows the MatPES default. An explicit value
    is checked against ``model_name``.
    """
    ck = calculator_kwargs or {}
    raw_name = ck.get("model_name")
    model_name = (
        raw_name.strip()
        if isinstance(raw_name, str) and raw_name.strip()
        else MATPES_R2SCAN_MODEL
    )
    raw = ck.get("dispersion_xc", DISPERSION_UNSET)
    return resolve_mace_dispersion_xc(model_name, raw)


def drop_mace_dispersion_unless_matpes(
    calculator_kwargs: dict[str, Any],
    model_name: str,
    *,
    explicit: bool,
) -> None:
    """Drop the MatPES default correction when the checkpoint is not MatPES."""
    if explicit or _is_matpes_r2scan_model(model_name):
        return
    calculator_kwargs.pop("dispersion_xc", None)


# Grimme DFT-D3 tables for elements 1-94, in atomic units (Bohr, Hartree·Bohr^6).
# TorchSim converts positions from Å before the kernel runs.
_D3_REFERENCE_NPZ = Path(__file__).parent / "data" / "dftd3_reference.npz"
_d3_parameter_cache_lock = threading.Lock()
_d3_parameter_cache: dict[tuple[str, str], Any] = {}


def clear_d3_parameter_cache() -> None:
    """Release cached DFT-D3 reference parameter tensors."""
    with _d3_parameter_cache_lock:
        _d3_parameter_cache.clear()


def _r2scan_d3_parameters(*, device: object, dtype: object) -> Any:
    """Load the Grimme DFT-D3 reference tables as ``D3Parameters``."""
    import torch
    from nvalchemiops.torch.interactions.dispersion import D3Parameters

    resolved_device = (
        device if isinstance(device, torch.device) else as_torch_device(device)
    )
    resolved_dtype = (
        dtype
        if dtype in (torch.float32, torch.float64)
        else resolve_torch_dtype(dtype, label="dispersion")
    )
    key = (canonical_cuda_device_key(resolved_device), str(resolved_dtype))
    with _d3_parameter_cache_lock:
        cached = _d3_parameter_cache.get(key)
        if cached is not None:
            return cached
        with np.load(_D3_REFERENCE_NPZ) as loaded:
            params = D3Parameters(
                rcov=torch.as_tensor(
                    loaded["rcov"],
                    device=resolved_device,
                    dtype=resolved_dtype,
                ),
                r4r2=torch.as_tensor(
                    loaded["r4r2"],
                    device=resolved_device,
                    dtype=resolved_dtype,
                ),
                c6ab=torch.as_tensor(
                    loaded["c6ab"],
                    device=resolved_device,
                    dtype=resolved_dtype,
                ),
                cn_ref=torch.as_tensor(
                    loaded["cn_ref"],
                    device=resolved_device,
                    dtype=resolved_dtype,
                ),
            )
        _d3_parameter_cache[key] = params
        return params


def make_r2scan_d3_model(
    *,
    device: object,
    dtype: object,
    compute_stress: bool = False,
) -> Any:
    """Build a TorchSim DFT-D3(BJ) model with the r²SCAN coefficients.

    ``compute_stress`` defaults to False so a stress-free MLIP result is not
    replaced by a D3-only stress.
    """
    from torch_sim.models.dispersion import D3DispersionModel

    resolved_device = as_torch_device(device)
    resolved_dtype = resolve_torch_dtype(dtype, label="dispersion")
    return D3DispersionModel(
        a1=R2SCAN_D3BJ_A1,
        a2=R2SCAN_D3BJ_A2,
        s8=R2SCAN_D3BJ_S8,
        s6=R2SCAN_D3BJ_S6,
        d3_params=_r2scan_d3_parameters(device=resolved_device, dtype=resolved_dtype),
        device=resolved_device,
        dtype=resolved_dtype,
        compute_forces=True,
        compute_stress=compute_stress,
    )


def _is_d3_dispersion_model(model: Any) -> bool:
    return any(cls.__name__ == "D3DispersionModel" for cls in type(model).__mro__)


# Float tolerance for matching r²SCAN D3(BJ) coefficients on wrapped models
# (accounts for float32 parameter storage in upstream D3DispersionModel).
_D3_COEFF_MATCH_TOL: float = 1e-6


def is_r2scan_d3_model(model: Any) -> bool:
    """Return True if ``model`` is a ``D3DispersionModel`` matching r²SCAN-D3(BJ) params."""
    if not _is_d3_dispersion_model(model):
        return False
    expected = (
        ("a1", R2SCAN_D3BJ_A1),
        ("a2", R2SCAN_D3BJ_A2),
        ("s8", R2SCAN_D3BJ_S8),
        ("s6", R2SCAN_D3BJ_S6),
    )
    for attr, target in expected:
        val = getattr(model, attr, None)
        if val is None:
            return False
        try:
            if not (abs(float(val) - target) <= _D3_COEFF_MATCH_TOL):
                return False
        except (TypeError, ValueError):
            return False
    return True


def wrap_model_with_r2scan_d3(model: Any) -> Any:
    """Return ``SumModel(model, r2scan_d3)`` at the parent device and dtype."""
    from torch_sim.models.interface import SumModel

    from scgo.calculators.torchsim_models import _walk_sum_model

    base, extras = _walk_sum_model(model)
    d3_submodels = [m for m in (base, *extras) if _is_d3_dispersion_model(m)]
    if d3_submodels:
        if len(d3_submodels) == 1 and is_r2scan_d3_model(d3_submodels[0]):
            return model
        raise SCGOValidationError(
            "Cannot wrap a model with r²SCAN-D3 when it already contains "
            "non-r²SCAN or multiple D3DispersionModel submodels."
        )
    d3 = make_r2scan_d3_model(
        device=model.device,
        dtype=model.dtype,
        compute_stress=bool(getattr(model, "compute_stress", False)),
    )
    return SumModel(model, d3)


def r2scan_d3_energy_forces(
    atoms: Atoms,
    model: Any,
) -> tuple[float, np.ndarray]:
    """Return D3 energy (eV) and forces (eV/Å) for one structure."""
    import torch
    import torch_sim as ts

    state = ts.initialize_state(atoms, model.device, model.dtype)
    with torch.inference_mode():
        out = model(state)
    energy = float(out["energy"].detach().cpu().reshape(-1)[0])
    forces = np.asarray(out["forces"].detach().cpu().numpy(), dtype=np.float64)
    return energy, forces


# Optimal central-difference displacement (Å) for nvalchemiops==0.4.1 DFT-D3,
# which evaluates forces in float32 (eps_f32^(1/3) ~ 5e-3 Å; 1e-4 Å loses ~1%
# to catastrophic cancellation). Kept decoupled from DEFAULT_FD_HESSIAN_DELTA_A
# used by float64 TS saddle Hessians.
_D3_FD_HESSIAN_DELTA_A: float = 2e-3
# Target ~4096 total atoms per batched FD forward pass to saturate GPU occupancy
# without risking OOM; cap chunks at 64 images so small clusters do not allocate
# oversized neighbor-list workspaces.
_D3_FD_HESSIAN_TARGET_ATOMS: int = 4096
_D3_FD_HESSIAN_MAX_CHUNK: int = 64


def r2scan_d3_hessian(
    atoms: Atoms,
    model: Any,
    *,
    delta: float = _D3_FD_HESSIAN_DELTA_A,
    chunk_size: int | None = None,
) -> np.ndarray:
    """Return symmetrized ``(3N, 3N)`` DFT-D3(BJ) Hessian (eV/Å²) via chunked central differences."""
    import torch
    import torch_sim as ts

    delta_f = float(delta)
    if not (math.isfinite(delta_f) and delta_f > 0.0):
        raise SCGOValidationError(
            f"r2scan_d3_hessian requires finite positive delta, got {delta!r}"
        )
    n = len(atoms)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    n_dof = 3 * n
    clean = atoms.copy()
    clean.constraints = []
    base_state: Any = ts.initialize_state(clean, model.device, model.dtype)
    pos_dev = base_state.positions.device
    pos_dtype = base_state.positions.dtype
    total = 2 * n_dof
    all_atom_idx: Any = torch.arange(
        n, dtype=torch.long, device=pos_dev
    ).repeat_interleave(6)
    all_col_idx: Any = (
        torch.arange(3, dtype=torch.long, device=pos_dev).repeat_interleave(2).repeat(n)
    )
    all_signed_delta: Any = torch.tensor(
        [delta_f, -delta_f], dtype=pos_dtype, device=pos_dev
    ).repeat(n_dof)

    step_chunk = (
        max(1, min(_D3_FD_HESSIAN_MAX_CHUNK, _D3_FD_HESSIAN_TARGET_ATOMS // n))
        if chunk_size is None
        else max(1, int(chunk_size))
    )
    force_chunks: list[np.ndarray] = []
    start = 0
    cached_state: Any = None
    cached_base_pos: Any = None
    cached_offsets: Any = None
    cached_len = 0
    try:
        while start < total:
            b_len = min(step_chunk, total - start)
            end = start + b_len
            out = None
            oom = False
            try:
                if cached_state is None or cached_len != b_len:
                    cached_state = ts.concatenate_states([base_state] * b_len)
                    cached_base_pos = cached_state.positions.clone()
                    cached_offsets = (
                        torch.arange(b_len, dtype=torch.long, device=pos_dev) * n
                    )
                    cached_len = b_len
                else:
                    cached_state.positions.copy_(cached_base_pos)
                cached_state.positions[
                    cached_offsets + all_atom_idx[start:end],
                    all_col_idx[start:end],
                ] += all_signed_delta[start:end]
                with torch.inference_mode():
                    out = model(cached_state)
                f_chunk = np.asarray(
                    out["forces"].detach().cpu().numpy(), dtype=np.float64
                ).reshape(b_len, n, 3)
                force_chunks.append(f_chunk)
                out = None
                start = end
            except (MemoryError, RuntimeError) as exc:
                if not is_cuda_oom_error(exc) or b_len <= 1:
                    raise
                clear_oom_traceback(exc)
                cached_state = None
                cached_base_pos = None
                cached_offsets = None
                cached_len = 0
                out = None
                oom = True
            if oom:
                # Release after exiting the except block so ``exc`` and CUDA tensors
                # are no longer referenced in this frame before retry allocation.
                release_gpu_memory(device=model.device)
                step_chunk = max(1, b_len // 2)
    finally:
        cached_state = None
        cached_base_pos = None
        cached_offsets = None
        all_atom_idx = None
        all_col_idx = None
        all_signed_delta = None
        base_state = None
        if is_cuda_device(model.device):
            release_gpu_memory(device=model.device)

    forces_paired = np.concatenate(force_chunks, axis=0).reshape(n_dof, 2, n_dof)
    hess = ((forces_paired[:, 1, :] - forces_paired[:, 0, :]) / (2.0 * delta_f)).T
    return 0.5 * (hess + hess.T)


def add_r2scan_d3_hessian(
    owner: Any,
    atoms: Atoms,
    hessian: np.ndarray,
    *,
    reuse_f64_model: bool = False,
) -> np.ndarray:
    """Add ``float64`` r²SCAN-D3(BJ) Hessian to ``hessian`` when enabled on ``owner``."""
    if owner.dispersion_xc is None or len(atoms) == 0:
        return hessian
    if owner._d3_hessian_model is None:
        existing = getattr(owner, "_d3_model", None) if reuse_f64_model else None
        if existing is not None:
            owner._d3_hessian_model = existing
        else:
            owner._d3_hessian_model = make_r2scan_d3_model(
                device=owner.device,
                dtype="float64",
                compute_stress=False,
            )
            if reuse_f64_model:
                owner._d3_model = owner._d3_hessian_model
    return hessian + r2scan_d3_hessian(atoms, owner._d3_hessian_model)
