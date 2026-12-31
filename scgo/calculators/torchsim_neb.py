"""Multi-band TorchSim NEB execution, force tracking, and periodic band unwrapping."""

from __future__ import annotations

import functools
import math
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from scgo.calculators.torch_device import is_cuda_device, torch
from scgo.calculators.torchsim_autobatch import (
    OOM_SCALER_BACKOFF_STEPS,
    evict_batcher_cached_states,
    run_items_recovering_oom,
)
from scgo.calculators.torchsim_params import _finalize_torchsim_atoms
from scgo.constants import DEFAULT_NEB_SPRING_CONSTANT
from scgo.exceptions import (
    SCGOConfigurationError,
    SCGORuntimeError,
    SCGOValidationError,
)
from scgo.utils.combine_atoms import copy_atoms
from scgo.utils.geometry_math import (
    effective_mic_pbc,
    find_mic_fast,
)
from scgo.utils.logging import get_logger
from scgo.utils.validation import extract_fixatoms_indices

logger = get_logger(__name__)

_NEB_UNWRAP_MIC_TOL_A: float = 1e-8


def _to_float_list(tensor: Any) -> list[float]:
    return [float(v) for v in tensor.detach().cpu().reshape(-1).tolist()]


@dataclass
class NebBandRelaxOutput:
    """Per-band output from :meth:`~scgo.calculators.torchsim_helpers.TorchSimBatchRelaxer.relax_neb_bands`."""

    images: list[Atoms]
    energies: list[float]
    converged: bool
    final_fmax: float | None
    steps_taken: int
    force_calls: int
    failed: bool = False
    error: str | None = None


@functools.lru_cache(maxsize=1)
def _get_neb_forces_fn() -> Any:
    """Import and cache ``torch_sim.workflows.neb.neb_forces`` once."""
    from scgo.utils.mlip_extras import TORCHSIM_MIN_VERSION

    try:
        from torch_sim.workflows.neb import neb_forces  # type: ignore
    except ImportError as exc:
        raise SCGOConfigurationError(
            "TorchSim NEB requires torch-sim-atomistic>="
            f"{TORCHSIM_MIN_VERSION} (missing torch_sim.workflows.neb.neb_forces)."
        ) from exc

    return neb_forces


def apply_constrained_neb_forces(
    state: Any,
    energy: Any,
    raw_forces: Any,
    *,
    spring_constant: float,
    climb: bool,
) -> Any:
    """Apply ``state.constraints`` before and after ``torch_sim.workflows.neb.neb_forces``."""
    neb_forces = _get_neb_forces_fn()

    forces_in = raw_forces
    if state.constraints:
        forces_in = raw_forces.clone()
        for con in state.constraints:
            con.adjust_forces(state, forces_in)
    forces_out = neb_forces(
        state,
        energy,
        forces_in,
        spring_constant=spring_constant,
        climb=climb,
    )
    if state.constraints:
        for con in state.constraints:
            con.adjust_forces(state, forces_out)
    return forces_out


@functools.lru_cache(maxsize=1)
def _tracked_neb_model_cls() -> type[Any]:
    """Lazily construct the ``ModelInterface`` subclass wrapping ``neb_forces``."""
    from torch_sim.models.interface import ModelInterface  # type: ignore
    from torch_sim.optimizers import OptimState  # type: ignore
    from torch_sim.state import SimState  # type: ignore

    class _TrackedNEBModel(ModelInterface):  # type: ignore[misc]
        """Wrap a TorchSim model with ``neb_forces`` and per-band step counting."""

        def __init__(
            self,
            model: Any,
            *,
            n_bands: int,
            spring_constant: float,
            climb: bool,
            total_atoms: int | None = None,
        ) -> None:
            super().__init__()
            if not getattr(model, "compute_forces", True):
                raise SCGOValidationError(
                    "TorchSim NEB requires a model with compute_forces=True."
                )
            self.model = model
            self._device = model.device
            self._dtype = model.dtype
            self._compute_forces = True
            self._compute_stress = False
            self._memory_scales_with = getattr(
                model, "memory_scales_with", "n_atoms_x_density"
            )
            self.spring_constant = float(spring_constant)
            self.climb = bool(climb)
            n_b = int(n_bands)
            self.band_steps = torch.zeros(n_b, dtype=torch.long, device=self._device)
            self._reactant_energy = torch.zeros(
                n_b, dtype=self._dtype, device=self._device
            )
            self._product_energy = torch.zeros(
                n_b, dtype=self._dtype, device=self._device
            )
            self._has_reactant = torch.zeros(n_b, dtype=torch.bool, device=self._device)
            self._has_product = torch.zeros(n_b, dtype=torch.bool, device=self._device)
            self._all_endpoints_cached = False
            n_tot = int(total_atoms) if total_atoms is not None else None
            self._last_raw_forces_buf: Any = (
                torch.zeros((n_tot, 3), dtype=self._dtype, device=self._device)
                if n_tot is not None
                else None
            )
            self._has_raw_forces: Any = (
                torch.zeros(n_tot, dtype=torch.bool, device=self._device)
                if n_tot is not None
                else None
            )
            self._role_mask_cache: (
                tuple[
                    tuple[Any, ...],
                    weakref.ReferenceType[Any],
                    weakref.ReferenceType[Any],
                    tuple[Any, Any, Any, Any],
                ]
                | None
            ) = None

        def reset_step_tracking(self) -> None:
            self.band_steps.zero_()
            self._has_reactant.zero_()
            self._has_product.zero_()
            self._all_endpoints_cached = False
            if self._last_raw_forces_buf is not None:
                self._last_raw_forces_buf.zero_()
                self._has_raw_forces.zero_()
            self._role_mask_cache = None

        def _get_role_masks(
            self, band_roles: Any, system_idx: Any
        ) -> tuple[Any, Any, Any, Any]:
            key = (
                getattr(band_roles, "_version", None),
                id(band_roles),
                band_roles.shape,
                getattr(system_idx, "_version", None),
                id(system_idx),
                system_idx.shape,
            )
            cached = self._role_mask_cache
            if (
                cached is not None
                and cached[0] == key
                and cached[1]() is band_roles
                and cached[2]() is system_idx
            ):
                return cached[3]
            interior_mask = band_roles == 0
            interior_sys_idx = torch.nonzero(interior_mask, as_tuple=False).reshape(-1)
            interior_atom_mask = interior_mask[system_idx]
            r_mask = band_roles == -1
            p_mask = band_roles == 1
            val = (interior_sys_idx, interior_atom_mask, r_mask, p_mask)
            try:
                self._role_mask_cache = (
                    key,
                    weakref.ref(band_roles),
                    weakref.ref(system_idx),
                    val,
                )
            except TypeError:
                self._role_mask_cache = None
            return val

        def _record_raw_forces(
            self,
            state: Any,
            raw_forces: Any,
            *,
            atom_mask: Any | None = None,
        ) -> None:
            if raw_forces is None:
                return
            atom_ids = state.atom_extras.get("scgo_atom_id")
            if atom_ids is None:
                return
            target_ids = atom_ids[atom_mask] if atom_mask is not None else atom_ids
            if self._last_raw_forces_buf is None or self._has_raw_forces is None:
                n_tot = max(
                    int(state.n_atoms),
                    int(target_ids.max().item()) + 1 if target_ids.numel() > 0 else 0,
                )
                self._last_raw_forces_buf = torch.zeros(
                    (n_tot, 3), dtype=self._dtype, device=self._device
                )
                self._has_raw_forces = torch.zeros(
                    n_tot, dtype=torch.bool, device=self._device
                )
            self._last_raw_forces_buf[target_ids] = raw_forces.detach().to(self._dtype)
            self._has_raw_forces[target_ids] = True

        def extract_raw_forces_by_sys(self, state_in: Any) -> dict[int, np.ndarray]:
            sys_ids_t = state_in.system_extras.get("scgo_sys_id")
            atom_ids_t = state_in.atom_extras.get("scgo_atom_id")
            if (
                self._last_raw_forces_buf is None
                or self._has_raw_forces is None
                or sys_ids_t is None
                or atom_ids_t is None
                or not bool(self._has_raw_forces.any().item())
            ):
                return {}
            buf_np = np.asarray(
                self._last_raw_forces_buf.detach().cpu().numpy(), dtype=np.float64
            )
            has_np = self._has_raw_forces.detach().cpu().numpy()
            atom_ids = atom_ids_t.detach().cpu().numpy()
            out: dict[int, np.ndarray] = {}
            offset = 0
            for sid, count in zip(
                sys_ids_t.detach().cpu().tolist(),
                state_in.n_atoms_per_system.detach().cpu().tolist(),
                strict=True,
            ):
                ids_slice = atom_ids[offset : offset + count]
                offset += count
                if count > 0 and bool(has_np[ids_slice].all()):
                    out[int(sid)] = buf_np[ids_slice].copy()
            return out

        def forward(self, state: Any, **kwargs: Any) -> dict[str, Any]:
            band_ids = state.system_extras.get("scgo_band_id")
            band_roles = state.system_extras.get("scgo_band_role")
            used_cached_endpoints = False
            role_masks: tuple[Any, Any, Any, Any] | None = None
            if (
                isinstance(state, OptimState)
                and band_ids is not None
                and band_roles is not None
            ):
                role_masks = self._get_role_masks(band_roles, state.system_idx)
                interior_sys_idx, interior_atom_mask, r_mask, p_mask = role_masks
                can_reuse_endpoints = interior_sys_idx.numel() > 0 and (
                    self._all_endpoints_cached
                    or bool(
                        (
                            self._has_reactant[band_ids].all()
                            & self._has_product[band_ids].all()
                        ).item()
                    )
                )
                if can_reuse_endpoints:
                    bare_state = SimState(
                        positions=state.positions,
                        masses=state.masses,
                        cell=state.cell,
                        pbc=state.pbc,
                        atomic_numbers=state.atomic_numbers,
                        system_idx=state.system_idx,
                        _constraints=[],
                        _system_extras=dict(state.system_extras),
                        _atom_extras=dict(state.atom_extras),
                    )
                    int_out = self.model(bare_state[interior_sys_idx], **kwargs)
                    int_energy = int_out["energy"].reshape(-1)
                    int_forces = int_out["forces"]
                    energy = torch.empty(
                        state.n_systems,
                        dtype=int_energy.dtype,
                        device=self._device,
                    )
                    energy[r_mask] = self._reactant_energy[band_ids[r_mask]].to(
                        energy.dtype
                    )
                    energy[p_mask] = self._product_energy[band_ids[p_mask]].to(
                        energy.dtype
                    )
                    energy[interior_sys_idx] = int_energy
                    raw_forces = torch.zeros(
                        (state.n_atoms, 3),
                        dtype=int_forces.dtype,
                        device=self._device,
                    )
                    raw_forces[interior_atom_mask] = int_forces
                    output: dict[str, Any] = {
                        "energy": energy,
                        "forces": raw_forces,
                    }
                    self._record_raw_forces(
                        state,
                        int_forces,
                        atom_mask=interior_atom_mask,
                    )
                    used_cached_endpoints = True

            if not used_cached_endpoints:
                output = self.model(state, **kwargs)
                raw_forces = output["forces"]
                self._record_raw_forces(state, raw_forces)
                if band_ids is not None and band_roles is not None:
                    e_flat = output["energy"].reshape(-1)
                    if role_masks is not None:
                        r_mask, p_mask = role_masks[2], role_masks[3]
                    else:
                        r_mask = band_roles == -1
                        p_mask = band_roles == 1
                    r_ids = band_ids[r_mask]
                    p_ids = band_ids[p_mask]
                    self._reactant_energy[r_ids] = (
                        e_flat[r_mask].detach().to(self._dtype)
                    )
                    self._has_reactant[r_ids] = True
                    self._product_energy[p_ids] = (
                        e_flat[p_mask].detach().to(self._dtype)
                    )
                    self._has_product[p_ids] = True
                    if not self._all_endpoints_cached and bool(
                        (self._has_reactant.all() & self._has_product.all()).item()
                    ):
                        self._all_endpoints_cached = True

            forces = apply_constrained_neb_forces(
                state,
                output["energy"],
                raw_forces,
                spring_constant=self.spring_constant,
                climb=self.climb,
            )
            if isinstance(state, OptimState) and band_ids is not None:
                active_bands = torch.zeros_like(self._has_reactant)
                active_bands[band_ids] = True
                self.band_steps.add_(active_bands.long())
            return {**output, "forces": forces}

    return _TrackedNEBModel


def unwrap_periodic_neb_band(
    band: Sequence[Atoms],
    *,
    n_slab: int = 0,
) -> list[Atoms]:
    """Unwrap consecutive periodic NEB images so ``pos[k] - pos[k-1]`` matches MIC."""
    out = list(band)
    if len(out) < 2:
        return out
    pbc = effective_mic_pbc(out[0], n_slab=n_slab)
    if not np.any(pbc):
        return out
    cell = np.asarray(out[0].cell.array, dtype=float)
    moiety_breaks_mic = bool(out[-1].info.get("scgo_moiety_breaks_mic"))
    unwrap_idx: list[int] | slice
    if moiety_breaks_mic:
        unwrap_idx = sorted(extract_fixatoms_indices(out[0]))
        if not unwrap_idx:
            return out
    else:
        unwrap_idx = slice(None)
    prev_pos = np.asarray(out[0].get_positions(), dtype=float)
    for k in range(1, len(out)):
        curr_pos = np.asarray(out[k].get_positions(), dtype=float)
        dr_sub = curr_pos[unwrap_idx] - prev_pos[unwrap_idx]
        dr_mic, _ = find_mic_fast(dr_sub, cell, pbc)
        if np.any(np.abs(dr_mic - dr_sub) > _NEB_UNWRAP_MIC_TOL_A):
            new_pos = curr_pos.copy()
            new_pos[unwrap_idx] = prev_pos[unwrap_idx] + dr_mic
            img_copy = copy_atoms(out[k])
            img_copy.set_positions(new_pos, apply_constraint=False)
            out[k] = img_copy
            curr_pos = new_pos
        prev_pos = curr_pos
    return out


def build_grouped_neb_state(
    relaxer: Any,
    bands: Sequence[Sequence[Atoms]],
    *,
    n_slab: int | None = None,
) -> tuple[list[Atoms], Any, list[int], list[int]]:
    """Flatten ``bands`` into one grouped ``SimState`` with band ID and role extras."""
    eff_n_slab = (
        int(getattr(relaxer, "n_slab", 0) or 0) if n_slab is None else int(n_slab)
    )
    unwrapped_bands = [
        unwrap_periodic_neb_band(band, n_slab=eff_n_slab) for band in bands
    ]
    flat_atoms = [img for band in unwrapped_bands for img in band]
    atoms_seq, state = relaxer._prepare_batch_atoms(
        flat_atoms, always_state=True, allow_point_group=False
    )
    if state.constraints:
        state.set_constrained_positions(state.positions.clone())
    band_sizes = [len(band) for band in unwrapped_bands]
    band_atoms = [sum(len(img) for img in band) for band in unwrapped_bands]
    band_ids = [b for b, size in enumerate(band_sizes) for _ in range(size)]
    band_roles = [
        -1 if idx == 0 else (1 if idx == size - 1 else 0)
        for size in band_sizes
        for idx in range(size)
    ]
    band_id_t = torch.tensor(band_ids, dtype=torch.long, device=relaxer.device)
    band_role_t = torch.tensor(band_roles, dtype=torch.long, device=relaxer.device)
    sys_id_t = torch.arange(len(flat_atoms), dtype=torch.long, device=relaxer.device)
    state.group_idx = band_id_t.clone()
    state.system_extras["scgo_band_id"] = band_id_t
    state.system_extras["scgo_band_role"] = band_role_t
    state.system_extras["scgo_sys_id"] = sys_id_t
    state.atom_extras["scgo_atom_id"] = torch.arange(
        state.n_atoms, dtype=torch.long, device=relaxer.device
    )
    return atoms_seq, state, band_sizes, band_atoms


def _coerce_band_steps(max_steps: int | Sequence[int], n_bands: int) -> list[int]:
    """Validate and normalize ``max_steps`` into a per-band list of non-negative ints."""
    from scgo.utils.validation import validate_int_bounds

    if isinstance(max_steps, (int, np.integer)) and not isinstance(max_steps, bool):
        return [validate_int_bounds("max_steps", max_steps, min_val=0)] * n_bands
    if isinstance(max_steps, (bool, str, bytes)) or not isinstance(max_steps, Sequence):
        raise SCGOValidationError(
            f"max_steps must be an int >= 0 or a sequence of ints, got {max_steps!r}"
        )
    if len(max_steps) != n_bands:
        raise SCGOValidationError(
            f"max_steps length ({len(max_steps)}) must match bands ({n_bands})"
        )
    return [
        validate_int_bounds(f"max_steps[{idx}]", ms, min_val=0)
        for idx, ms in enumerate(max_steps)
    ]


def run_neb_stage(
    relaxer: Any,
    state_in: Any,
    *,
    n_bands: int,
    band_atoms: Sequence[int],
    fmax: float,
    stage_max_steps: int,
    spring_constant: float,
    climb: bool,
    band_caps: Sequence[int] | None,
    max_concurrent_bands: int | None,
    max_batch_atoms: int | None,
) -> tuple[Any, list[int]]:
    """Execute one ``ts.optimize`` NEB pass and return ``(final_state, band_steps)``."""
    neb_model = _tracked_neb_model_cls()(
        relaxer.model,
        n_bands=n_bands,
        spring_constant=spring_constant,
        climb=climb,
        total_atoms=int(state_in.n_atoms),
    )
    band_caps_t = (
        torch.tensor(list(band_caps), dtype=torch.long, device=relaxer.device)
        if band_caps is not None
        else None
    )

    def _neb_convergence_fn(st: Any, _last_energy: Any = None) -> Any:
        sys_fmax = relaxer._ts.system_wise_max_force(st)
        conv = sys_fmax < float(fmax)
        bad_sys = ~torch.isfinite(sys_fmax)
        energy_t = getattr(st, "energy", None)
        if energy_t is not None:
            bad_sys = bad_sys | ~torch.isfinite(energy_t.reshape(-1))
        nonfinite_groups = (
            torch.zeros(st.n_groups, dtype=torch.long, device=st.device).index_add(
                0, st.group_idx, bad_sys.long()
            )
            > 0
        )
        done = conv | nonfinite_groups[st.group_idx]
        if band_caps_t is not None:
            band_ids = st.system_extras["scgo_band_id"]
            done = done | (neb_model.band_steps[band_ids] >= band_caps_t[band_ids])
        return done

    max_band_atoms = max(band_atoms) if band_atoms else 1
    explicit_atom_cap: int | None = None
    if max_batch_atoms is not None and int(max_batch_atoms) > 0:
        explicit_atom_cap = int(max_batch_atoms)
    if max_concurrent_bands is not None and int(max_concurrent_bands) > 0:
        band_atom_cap = int(max_concurrent_bands) * max_band_atoms
        explicit_atom_cap = (
            band_atom_cap
            if explicit_atom_cap is None
            else min(explicit_atom_cap, band_atom_cap)
        )

    total_neb_atoms = sum(band_atoms) if band_atoms else max_band_atoms
    probe_cap = min(relaxer._autobatcher_probe_cap(), total_neb_atoms)
    if explicit_atom_cap is not None:
        probe_cap = min(probe_cap, explicit_atom_cap)
    probe_cap = max(probe_cap, max_band_atoms)

    neb_vram = relaxer._neb_vram_state
    neb_batcher: Any
    if is_cuda_device(relaxer.device) and relaxer.autobatcher is not False:
        cached_scaler: float | None = None
        from_neb_cache = False
        if neb_vram.can_reuse_for(probe_cap, explicit_atom_cap=explicit_atom_cap):
            cached_scaler = neb_vram.max_memory_scaler
            from_neb_cache = True
        elif relaxer.max_memory_scaler is not None and explicit_atom_cap is None:
            cached_scaler = float(relaxer.max_memory_scaler)
        neb_batcher = relaxer._ts.InFlightAutoBatcher(
            model=neb_model,
            memory_scales_with=cast(Any, relaxer.memory_scales_with),
            cutoff=relaxer.cutoff,
            max_memory_scaler=cached_scaler,
            max_atoms_to_try=probe_cap,
            max_memory_padding=relaxer.max_memory_padding,
        )
        if cached_scaler is not None:
            neb_vram.apply_to_batcher(neb_batcher, from_cache=from_neb_cache)
    elif explicit_atom_cap is not None:
        neb_batcher = relaxer._ts.InFlightAutoBatcher(
            model=neb_model,
            memory_scales_with="n_atoms",
            cutoff=relaxer.cutoff,
            max_memory_scaler=float(max(explicit_atom_cap, max_band_atoms)),
            max_atoms_to_try=probe_cap,
            max_memory_padding=1.0,
        )
    else:
        neb_batcher = False

    if relaxer.optimizer in {
        relaxer._ts.Optimizer.fire,
        relaxer._ts.Optimizer.gradient_descent,
    }:
        neb_optimizer = relaxer.optimizer
    else:
        logger.warning(
            "TorchSim NEB does not support optimizer %r; overriding to FIRE.",
            relaxer.optimizer,
        )
        neb_optimizer = relaxer._ts.Optimizer.fire
    run_kw: dict[str, Any] = {}
    if relaxer.init_kwargs and neb_optimizer == relaxer._ts.Optimizer.fire:
        init_kw = {
            k: v
            for k, v in relaxer.init_kwargs.items()
            if k in {"dt_start", "alpha_start", "fire_flavor"}
        }
        if init_kw:
            run_kw["init_kwargs"] = init_kw
    if relaxer.optimizer_kwargs:
        if neb_optimizer == relaxer.optimizer:
            run_kw.update(
                {
                    k: v
                    for k, v in relaxer.optimizer_kwargs.items()
                    if k not in {"max_steps", "steps_between_swaps"}
                }
            )
        elif neb_optimizer == relaxer._ts.Optimizer.fire:
            fire_step_keys = {
                "dt_max",
                "n_min",
                "f_inc",
                "f_dec",
                "f_alpha",
                "alpha_start",
                "fire_flavor",
                "max_step",
            }
            run_kw.update(
                {
                    k: v
                    for k, v in relaxer.optimizer_kwargs.items()
                    if k in fire_step_keys
                }
            )
    sbs = 1
    if (
        band_caps is None
        and relaxer.runner_kwargs
        and "steps_between_swaps" in relaxer.runner_kwargs
    ):
        raw_sbs = max(1, int(relaxer.runner_kwargs["steps_between_swaps"]))
        stage_steps_i = int(stage_max_steps)
        sbs = math.gcd(stage_steps_i, raw_sbs) if stage_steps_i > 0 else 1
    run_kw["steps_between_swaps"] = sbs

    def _capture_neb_scaler() -> None:
        if (
            is_cuda_device(relaxer.device)
            and relaxer.autobatcher is not False
            and isinstance(neb_batcher, relaxer._ts.InFlightAutoBatcher)
        ):
            neb_vram.capture_from_batcher(
                neb_batcher,
                probe_cap=probe_cap,
            )

    def _optimize_neb_once() -> Any:
        relaxer._maybe_calibrate_batcher_vram(
            neb_batcher,
            state_in,
            neb_model,
            probe_cap=probe_cap,
        )
        _capture_neb_scaler()
        neb_model.reset_step_tracking()
        return relaxer._ts.optimize(  # type: ignore[call-arg]
            system=state_in,
            model=neb_model,
            optimizer=neb_optimizer,
            convergence_fn=_neb_convergence_fn,
            max_steps=int(stage_max_steps),
            autobatcher=neb_batcher,
            **run_kw,
        )

    try:
        final_state = relaxer._run_with_max_metric_retry(
            "neb",
            _optimize_neb_once,
            max_metric_warning=(
                "Cached/sticky max_memory_scaler too tight for NEB batch (%s); "
                "resetting batchers and re-probing GPU memory"
            ),
            batcher_override=neb_batcher,
            probe_cap_override=probe_cap,
        )
    finally:
        evict_batcher_cached_states(
            getattr(relaxer, "_optimize_batcher", None),
            getattr(relaxer, "_static_batcher", None),
            neb_batcher,
        )

    _capture_neb_scaler()
    steps_taken = [int(v) for v in neb_model.band_steps.detach().cpu().tolist()]
    final_state._scgo_last_raw_forces = neb_model.extract_raw_forces_by_sys(state_in)
    return final_state, steps_taken


def unpack_neb_band_outputs(
    *,
    out_atoms: Sequence[Atoms],
    atoms_seq: Sequence[Atoms],
    energies: Sequence[float],
    sys_fmax_list: Sequence[float],
    band_sizes: Sequence[int],
    steps_per_band: Sequence[int],
    calls_per_band: Sequence[int],
    fmax: float,
    reattach_metadata: bool,
    raw_forces_by_sys: dict[int, np.ndarray] | None = None,
) -> list[NebBandRelaxOutput]:
    """Slice flat image lists into :class:`NebBandRelaxOutput` records."""
    band_outputs: list[NebBandRelaxOutput] = []
    offset = 0
    for b, size in enumerate(band_sizes):
        band_imgs: list[Atoms] = []
        band_e: list[float] = []
        non_finite_pos = False
        non_finite_raw_forces = False
        for sys_i in range(offset, offset + size):
            img_out = out_atoms[sys_i]
            energy = float(energies[sys_i])
            if reattach_metadata:
                # Drop any NEB spring/CI forces before finalization so they are not
                # projected or tagged as PES final_fmax.
                img_out.arrays.pop("forces", None)
                _finalize_torchsim_atoms(
                    img_out,
                    atoms_seq[sys_i],
                    energy,
                    reattach_metadata=True,
                )
            pos_finite = bool(np.all(np.isfinite(img_out.get_positions())))
            if not pos_finite:
                non_finite_pos = True
            if (
                math.isfinite(energy)
                and pos_finite
                and (reattach_metadata or img_out.calc is None)
            ):
                img_forces = (
                    raw_forces_by_sys.get(sys_i)
                    if raw_forces_by_sys is not None
                    else None
                )
                # Always drop any NEB spring + CI forces from arrays before
                # attaching SinglePointCalculator with true raw PES forces.
                img_out.arrays.pop("forces", None)
                if (
                    img_forces is not None
                    and img_forces.shape == (len(img_out), 3)
                    and bool(np.all(np.isfinite(img_forces)))
                ):
                    img_out.calc = SinglePointCalculator(
                        img_out, energy=energy, forces=img_forces
                    )
                else:
                    if img_forces is not None and not bool(
                        np.all(np.isfinite(img_forces))
                    ):
                        non_finite_raw_forces = True
                    elif img_forces is not None:
                        logger.warning(
                            "NEB image %d force array shape %s != (%d, 3); "
                            "omitting forces on SinglePointCalculator.",
                            sys_i,
                            img_forces.shape,
                            len(img_out),
                        )
                    img_out.calc = SinglePointCalculator(img_out, energy=energy)
            band_imgs.append(img_out)
            band_e.append(energy)
        band_sys_fmax = sys_fmax_list[offset : offset + size]
        offset += size
        steps_b = int(steps_per_band[b])
        calls_b = int(calls_per_band[b])
        non_finite_fmax = [v for v in band_sys_fmax if not math.isfinite(v)]
        non_finite_e = [e for e in band_e if not math.isfinite(e)]
        if non_finite_fmax or non_finite_e or non_finite_pos or non_finite_raw_forces:
            if non_finite_fmax:
                bad_val = non_finite_fmax[0]
                bad_msg = (
                    f"NEB forces are non-finite (fmax={bad_val!r}); "
                    "refusing saddle finalization"
                )
            elif non_finite_e:
                bad_val = non_finite_e[0]
                bad_msg = (
                    f"NEB energies are non-finite (energy={bad_val!r}); "
                    "refusing saddle finalization"
                )
            elif non_finite_pos:
                bad_val = float("nan")
                bad_msg = "NEB positions are non-finite; refusing saddle finalization"
            else:
                bad_val = float("nan")
                bad_msg = (
                    "NEB raw PES forces are non-finite; refusing saddle finalization"
                )
            band_outputs.append(
                NebBandRelaxOutput(
                    images=band_imgs,
                    energies=band_e,
                    converged=False,
                    final_fmax=bad_val,
                    steps_taken=steps_b,
                    force_calls=calls_b,
                    failed=True,
                    error=bad_msg,
                )
            )
        else:
            band_fmax = float(max(band_sys_fmax)) if band_sys_fmax else 0.0
            converged = band_fmax < float(fmax)
            err = (
                None
                if converged
                else (
                    f"NEB did not converge after {steps_b} steps "
                    f"(final_fmax={band_fmax:.6f}, fmax={float(fmax):.6f})"
                )
            )
            band_outputs.append(
                NebBandRelaxOutput(
                    images=band_imgs,
                    energies=band_e,
                    converged=converged,
                    final_fmax=band_fmax,
                    steps_taken=steps_b,
                    force_calls=calls_b,
                    failed=False,
                    error=err,
                )
            )
    return band_outputs


def outputs_from_final_neb_state(
    relaxer: Any,
    final_state: Any,
    *,
    atoms_seq: Sequence[Atoms],
    band_sizes: Sequence[int],
    steps_per_band: Sequence[int],
    calls_per_band: Sequence[int],
    fmax: float,
    precomputed_energies: list[float] | None = None,
    precomputed_fmax: list[float] | None = None,
) -> list[NebBandRelaxOutput]:
    """Extract per-band ASE ``Atoms``, true PES energies, and NEB convergence."""
    if precomputed_energies is None:
        energies_t = getattr(final_state, "energy", None)
        if energies_t is None:
            raise SCGORuntimeError(
                "TorchSim NEB optimize did not return energy information"
            )
        energies = _to_float_list(energies_t)
    else:
        energies = precomputed_energies
    out_atoms = final_state.to_atoms()
    if len(out_atoms) != len(atoms_seq) or len(energies) != len(atoms_seq):
        raise SCGORuntimeError(
            "TorchSim NEB returned mismatched counts for atoms and energies"
        )
    # TorchSim's optimize() restores original system order before returning;
    # assert scgo_sys_id matches 0..N-1 so raw forces and energies can never misalign.
    sys_extras = getattr(final_state, "system_extras", None)
    if isinstance(sys_extras, dict) and "scgo_sys_id" in sys_extras:
        returned_ids = [int(v) for v in _to_float_list(sys_extras["scgo_sys_id"])]
        if returned_ids != list(range(len(atoms_seq))):
            raise SCGORuntimeError(
                f"TorchSim NEB returned permuted system order {returned_ids!r}; "
                "expected restored 0..N-1 order"
            )
    sys_fmax_list = (
        precomputed_fmax
        if precomputed_fmax is not None
        else _to_float_list(relaxer._ts.system_wise_max_force(final_state))
    )
    raw_forces_by_sys = getattr(final_state, "_scgo_last_raw_forces", None)
    return unpack_neb_band_outputs(
        out_atoms=out_atoms,
        atoms_seq=atoms_seq,
        energies=energies,
        sys_fmax_list=sys_fmax_list,
        band_sizes=band_sizes,
        steps_per_band=steps_per_band,
        calls_per_band=calls_per_band,
        fmax=fmax,
        reattach_metadata=True,
        raw_forces_by_sys=(
            raw_forces_by_sys if isinstance(raw_forces_by_sys, dict) else None
        ),
    )


def relax_neb_subset_once(
    relaxer: Any,
    bands: list[list[Atoms]],
    *,
    fmax: float,
    max_steps: int | Sequence[int],
    spring_constant: float,
    climb: bool,
    two_stage: bool,
    max_concurrent_bands: int | None,
    max_batch_atoms: int | None,
    n_slab: int | None = None,
) -> list[NebBandRelaxOutput]:
    """Optimize a homogeneous stage-mode subset of NEB bands."""
    atoms_seq, initial_state, band_sizes, band_atoms = build_grouped_neb_state(
        relaxer, bands, n_slab=n_slab
    )
    n_bands = len(bands)
    band_max_steps = _coerce_band_steps(max_steps, n_bands)
    max_steps_max = max(band_max_steps, default=0)
    uniform_caps = len(set(band_max_steps)) <= 1

    if max_steps_max <= 0:
        static_arg = (
            relaxer._static_batcher if relaxer._static_batcher is not None else False
        )

        def _static_once(state_arg: Any = initial_state) -> Any:
            relaxer._maybe_calibrate_batcher_vram(
                static_arg,
                state_arg,
                relaxer.model,
                probe_cap=relaxer._autobatcher_probe_cap(),
                prebuilt_state=state_arg,
            )
            return relaxer._ts.static(  # type: ignore[call-arg]
                system=state_arg,
                model=relaxer.model,
                autobatcher=static_arg,
            )

        try:
            props = relaxer._run_with_max_metric_retry(
                "single-point",
                _static_once,
                max_metric_warning=(
                    "Cached/sticky max_memory_scaler too tight for this NEB "
                    "single-point batch (%s); resetting batchers and re-probing "
                    "GPU memory"
                ),
            )
        finally:
            evict_batcher_cached_states(
                getattr(relaxer, "_optimize_batcher", None),
                getattr(relaxer, "_static_batcher", None),
                static_arg,
            )

        if len(props) != len(atoms_seq):
            raise SCGORuntimeError(
                "TorchSim static returned mismatched counts for NEB images and energies"
            )
        energy_parts: list[Any] = []
        force_parts: list[Any] = []
        for prop in props:
            e_t = prop.get("potential_energy")
            if e_t is None:
                raise SCGORuntimeError(
                    "TorchSim static single-point evaluation did not return "
                    "potential_energy for NEB"
                )
            f_t = prop.get("forces")
            if f_t is None:
                raise SCGORuntimeError(
                    "TorchSim static single-point evaluation did not return "
                    "forces for NEB"
                )
            energy_parts.append(
                e_t.detach().reshape(1).to(dtype=relaxer.dtype, device=relaxer.device)
            )
            force_parts.append(
                f_t.detach().to(dtype=relaxer.dtype, device=relaxer.device)
            )
        energy_t = torch.cat(energy_parts, dim=0)
        raw_forces_t = torch.cat(force_parts, dim=0)
        neb_f = apply_constrained_neb_forces(
            initial_state,
            energy_t,
            raw_forces_t,
            spring_constant=spring_constant,
            climb=climb,
        )
        atom_norms = torch.linalg.vector_norm(neb_f, dim=1)
        sys_fmax_t = torch.zeros(
            initial_state.n_systems, dtype=relaxer.dtype, device=relaxer.device
        ).scatter_reduce(
            0,
            initial_state.system_idx,
            atom_norms,
            reduce="amax",
            include_self=True,
        )
        sp_energies = _to_float_list(energy_t)
        sys_fmax_list = _to_float_list(sys_fmax_t)
        raw_forces_np = np.asarray(
            raw_forces_t.detach().cpu().numpy(), dtype=np.float64
        )
        sp_forces_by_sys: dict[int, np.ndarray] = {}
        atom_offset = 0
        for idx, at_ref in enumerate(atoms_seq):
            n_at = len(at_ref)
            sp_forces_by_sys[idx] = raw_forces_np[atom_offset : atom_offset + n_at]
            atom_offset += n_at
        return unpack_neb_band_outputs(
            out_atoms=initial_state.to_atoms(),
            atoms_seq=atoms_seq,
            energies=sp_energies,
            sys_fmax_list=sys_fmax_list,
            band_sizes=band_sizes,
            steps_per_band=[0] * n_bands,
            calls_per_band=[1] * n_bands,
            fmax=fmax,
            reattach_metadata=True,
            raw_forces_by_sys=sp_forces_by_sys,
        )

    if not two_stage or max_steps_max < 2:
        final_state, steps1 = run_neb_stage(
            relaxer,
            initial_state,
            n_bands=n_bands,
            band_atoms=band_atoms,
            fmax=fmax,
            stage_max_steps=max_steps_max,
            spring_constant=spring_constant,
            climb=climb,
            band_caps=None if uniform_caps else band_max_steps,
            max_concurrent_bands=max_concurrent_bands,
            max_batch_atoms=max_batch_atoms,
        )
        return outputs_from_final_neb_state(
            relaxer,
            final_state,
            atoms_seq=atoms_seq,
            band_sizes=band_sizes,
            steps_per_band=steps1,
            calls_per_band=[s + 1 for s in steps1],
            fmax=fmax,
        )

    from scgo.ts_search.neb_interpolation import (
        neb_stage1_schedule,
        neb_stage2_step_budget,
    )

    stage1_schedules = [
        neb_stage1_schedule(ms, fmax, backend="torchsim") for ms in band_max_steps
    ]
    stage1_caps = [s1_cap for s1_cap, _ in stage1_schedules]
    stage1_fmax = min(s1_fmax for _, s1_fmax in stage1_schedules)
    stage1_uniform = len(set(stage1_caps)) <= 1
    stage1_state, steps1 = run_neb_stage(
        relaxer,
        initial_state,
        n_bands=n_bands,
        band_atoms=band_atoms,
        fmax=stage1_fmax,
        stage_max_steps=max(stage1_caps),
        spring_constant=spring_constant,
        climb=False,
        band_caps=None if stage1_uniform else stage1_caps,
        max_concurrent_bands=max_concurrent_bands,
        max_batch_atoms=max_batch_atoms,
    )
    del initial_state
    calls1 = [s + 1 for s in steps1]
    s1_sys_fmax = _to_float_list(relaxer._ts.system_wise_max_force(stage1_state))
    s1_energies_t = getattr(stage1_state, "energy", None)
    s1_energies = _to_float_list(s1_energies_t) if s1_energies_t is not None else None
    s1_pos_t = getattr(stage1_state, "positions", None)
    s1_pos_all_finite = (
        True if s1_pos_t is None else bool(torch.isfinite(s1_pos_t).all().item())
    )
    s1_bad_pos_sys: set[int] = set()
    if not s1_pos_all_finite and s1_pos_t is not None:
        bad_atom_mask = ~torch.isfinite(s1_pos_t).all(dim=-1)
        sys_idx_t = getattr(stage1_state, "system_idx", None)
        if sys_idx_t is not None:
            s1_bad_pos_sys = {
                int(v) for v in sys_idx_t[bad_atom_mask].detach().cpu().tolist()
            }
    offset = 0
    s1_finite_bands: list[int] = []
    band_sys_ranges: list[tuple[int, int]] = []
    for b, size in enumerate(band_sizes):
        lo, hi = offset, offset + size
        band_sys_ranges.append((lo, hi))
        fmax_ok = all(math.isfinite(v) for v in s1_sys_fmax[lo:hi])
        e_ok = s1_energies is None or all(math.isfinite(v) for v in s1_energies[lo:hi])
        pos_ok = s1_pos_all_finite or not any(
            s in s1_bad_pos_sys for s in range(lo, hi)
        )
        if fmax_ok and e_ok and pos_ok:
            s1_finite_bands.append(b)
        offset = hi

    if not s1_finite_bands:
        return outputs_from_final_neb_state(
            relaxer,
            stage1_state,
            atoms_seq=atoms_seq,
            band_sizes=band_sizes,
            steps_per_band=steps1,
            calls_per_band=calls1,
            fmax=fmax,
            precomputed_energies=s1_energies,
            precomputed_fmax=s1_sys_fmax,
        )

    s1_all_outputs: list[NebBandRelaxOutput] | None = None
    if len(s1_finite_bands) < n_bands:
        s1_all_outputs = outputs_from_final_neb_state(
            relaxer,
            stage1_state,
            atoms_seq=atoms_seq,
            band_sizes=band_sizes,
            steps_per_band=steps1,
            calls_per_band=calls1,
            fmax=fmax,
            precomputed_energies=s1_energies,
            precomputed_fmax=s1_sys_fmax,
        )
        del stage1_state
        surviving_bands: list[list[Atoms]] = []
        for b in s1_finite_bands:
            lo, hi = band_sys_ranges[b]
            s1_imgs = s1_all_outputs[b].images
            band_imgs: list[Atoms] = []
            for k, sys_i in enumerate(range(lo, hi)):
                cur_at = copy_atoms(atoms_seq[sys_i])
                cur_at.set_positions(s1_imgs[k].get_positions(), apply_constraint=False)
                band_imgs.append(cur_at)
            surviving_bands.append(band_imgs)
        stage2_seq, stage2_in, stage2_sizes, stage2_band_atoms = (
            build_grouped_neb_state(relaxer, surviving_bands, n_slab=n_slab)
        )
    else:
        stage2_in = relaxer._ts.SimState.from_state(stage1_state)
        del stage1_state
        stage2_seq = atoms_seq
        stage2_sizes = band_sizes
        stage2_band_atoms = band_atoms

    stage2_caps = [
        neb_stage2_step_budget(band_max_steps[b], steps1[b]) for b in s1_finite_bands
    ]
    final_state, steps2 = run_neb_stage(
        relaxer,
        stage2_in,
        n_bands=len(s1_finite_bands),
        band_atoms=stage2_band_atoms,
        fmax=fmax,
        stage_max_steps=max(stage2_caps),
        spring_constant=spring_constant,
        climb=True,
        band_caps=None if len(set(stage2_caps)) <= 1 else stage2_caps,
        max_concurrent_bands=max_concurrent_bands,
        max_batch_atoms=max_batch_atoms,
    )
    total_steps = [
        steps1[b] + s2 for b, s2 in zip(s1_finite_bands, steps2, strict=True)
    ]
    total_calls = [
        calls1[b] + s2 + 1 for b, s2 in zip(s1_finite_bands, steps2, strict=True)
    ]
    stage2_outputs = outputs_from_final_neb_state(
        relaxer,
        final_state,
        atoms_seq=stage2_seq,
        band_sizes=stage2_sizes,
        steps_per_band=total_steps,
        calls_per_band=total_calls,
        fmax=fmax,
    )
    if s1_all_outputs is None:
        return stage2_outputs
    merged_outputs = list(s1_all_outputs)
    for b, sub_out in zip(s1_finite_bands, stage2_outputs, strict=True):
        merged_outputs[b] = sub_out
    return merged_outputs


def relax_neb_subset_recovering(
    relaxer: Any,
    bands: list[list[Atoms]],
    *,
    fmax: float,
    max_steps: int | Sequence[int],
    spring_constant: float,
    climb: bool,
    two_stage: bool,
    max_concurrent_bands: int | None,
    max_batch_atoms: int | None,
    same_batch_retry: bool = True,
    scaler_backoff_steps: int = OOM_SCALER_BACKOFF_STEPS,
    n_slab: int | None = None,
) -> list[NebBandRelaxOutput]:
    """Run :func:`relax_neb_subset_once` with OOM recovery and binary band splitting."""
    band_caps_list = _coerce_band_steps(max_steps, len(bands))
    items: list[tuple[list[Atoms], int]] = list(zip(bands, band_caps_list, strict=True))

    def _failed_single_band(
        item: tuple[list[Atoms], int], oom_msg: str, report: str
    ) -> list[NebBandRelaxOutput]:
        band, _cap = item
        logger.warning(
            "TorchSim NEB single band still ran out of GPU memory (%s). %s.",
            oom_msg,
            report,
        )
        return [
            NebBandRelaxOutput(
                images=[copy_atoms(img) for img in band],
                energies=[],
                converged=False,
                final_fmax=None,
                steps_taken=0,
                force_calls=0,
                failed=True,
                error=str(oom_msg),
            )
        ]

    scaler_kind = "static" if max(band_caps_list, default=0) <= 0 else "neb"
    return run_items_recovering_oom(
        items,
        run_once_fn=lambda sub_items: relax_neb_subset_once(
            relaxer,
            [b for b, _ in sub_items],
            fmax=fmax,
            max_steps=[c for _, c in sub_items],
            spring_constant=spring_constant,
            climb=climb,
            two_stage=two_stage,
            max_concurrent_bands=max_concurrent_bands,
            max_batch_atoms=max_batch_atoms,
            n_slab=n_slab,
        ),
        evict_and_release_vram=relaxer._evict_and_release_vram,
        backoff_scalers=lambda factor: relaxer._backoff_batcher_scalers(
            factor, kind=scaler_kind
        ),
        item_noun="NEB bands",
        same_batch_retry=same_batch_retry,
        scaler_backoff_steps=scaler_backoff_steps,
        on_single_item_oom=_failed_single_band,
    )


def relax_neb_bands_for_relaxer(
    relaxer: Any,
    bands: Sequence[Sequence[Atoms]],
    *,
    fmax: float,
    max_steps: int | Sequence[int],
    spring_constant: float = DEFAULT_NEB_SPRING_CONSTANT,
    climb: bool = False,
    two_stage: Sequence[bool] | bool = False,
    max_concurrent_bands: int | None = None,
    max_batch_atoms: int | None = None,
    n_slab: int | None = None,
) -> list[NebBandRelaxOutput]:
    """Validate NEB bands, partition 1-stage vs 2-stage subsets, and run with OOM recovery."""
    if not bands:
        return []
    if not (math.isfinite(fmax) and fmax > 0):
        raise SCGOValidationError(f"fmax must be finite and positive, got {fmax}")
    if not (math.isfinite(spring_constant) and spring_constant >= 0):
        raise SCGOValidationError(
            f"spring_constant must be finite and >= 0, got {spring_constant}"
        )
    band_lists = [list(b) for b in bands]
    band_max_steps = _coerce_band_steps(max_steps, len(band_lists))

    for band_i, band in enumerate(band_lists):
        if len(band) < 3:
            raise SCGOValidationError(
                f"NEB band {band_i} requires at least 3 images, got {len(band)}"
            )
        n0 = len(band[0])
        nums0 = band[0].numbers
        for img_i, img in enumerate(band[1:], start=1):
            if len(img) != n0 or not np.array_equal(img.numbers, nums0):
                raise SCGOValidationError(
                    f"NEB band {band_i} image {img_i} does not match image 0 "
                    "atom count or atomic numbers"
                )

    if isinstance(two_stage, bool):
        two_flags = [bool(two_stage and climb and ms >= 2) for ms in band_max_steps]
    else:
        if len(two_stage) != len(band_lists):
            raise SCGOValidationError(
                f"two_stage length ({len(two_stage)}) must match bands ({len(band_lists)})"
            )
        two_flags = [
            bool(flag and climb and ms >= 2)
            for flag, ms in zip(two_stage, band_max_steps, strict=True)
        ]

    # Partition by (zero_steps, is_two_stage) so max_steps==0 static bands never
    # mix with >0 optimization bands while varying positive step budgets batch together.
    outputs: list[NebBandRelaxOutput | None] = [None] * len(band_lists)
    for is_zero, is_two_stage, eff_climb in (
        (True, False, bool(climb)),
        (False, False, bool(climb)),
        (False, True, True),
    ):
        indices = [
            i
            for i, (flag, ms) in enumerate(zip(two_flags, band_max_steps, strict=True))
            if (ms <= 0) is is_zero and flag is is_two_stage
        ]
        if not indices:
            continue
        sub_outs = relax_neb_subset_recovering(
            relaxer,
            [band_lists[i] for i in indices],
            fmax=float(fmax),
            max_steps=[band_max_steps[i] for i in indices],
            spring_constant=float(spring_constant),
            climb=eff_climb,
            two_stage=is_two_stage,
            max_concurrent_bands=max_concurrent_bands,
            max_batch_atoms=max_batch_atoms,
            same_batch_retry=True,
            n_slab=n_slab,
        )
        for idx, out in zip(indices, sub_outs, strict=True):
            outputs[idx] = out

    return [cast(NebBandRelaxOutput, out) for out in outputs]
