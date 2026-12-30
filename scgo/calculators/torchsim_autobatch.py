"""TorchSim autobatcher VRAM calibration, OOM recovery, and warning filters."""

from __future__ import annotations

import logging
import math
import threading
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from ase import Atoms

from scgo.calculators.torch_device import as_torch_device, torch
from scgo.utils.cuda import clear_oom_traceback, is_cuda_oom_error, release_gpu_memory
from scgo.utils.logging import (
    drain_inductor_filelock_summary,
    get_logger,
    suppress_matching_stdout,
)
from scgo.utils.torchsim_policy import require_torchsim_autobatch

logger = get_logger(__name__)


def build_autobatcher(
    batcher_cls: Any,
    *,
    model: Any,
    memory_scales_with: Any,
    cutoff: float,
    max_memory_scaler: float | None,
    max_atoms_to_try: int,
    max_memory_padding: float,
) -> Any:
    """Construct a TorchSim AutoBatcher with consistent keyword arguments."""
    return batcher_cls(
        model=model,
        memory_scales_with=memory_scales_with,
        cutoff=cutoff,
        max_memory_scaler=max_memory_scaler,
        max_atoms_to_try=max_atoms_to_try,
        max_memory_padding=max_memory_padding,
    )


MODEL_MEMORY_ESTIMATION = "Model Memory Estimation:"

# OOM recovery backoff: shrink auto-calibrated scaler by ~22% up to 2 times
# before falling back to binary batch splitting, bounded to avoid collapsing to 0.
OOM_SCALER_BACKOFF_FACTOR: float = 0.78
OOM_SCALER_BACKOFF_STEPS: int = 2
OOM_SCALER_BACKOFF_MIN_FACTOR: float = 0.25
OOM_SCALER_BACKOFF_MAX_FACTOR: float = 0.95
# Margin above single-group floor so backoff stops cleanly without oscillating.
OOM_SCALER_FLOOR_STOP_RATIO: float = 1.001
OOM_SCALER_FLOOR_CLAMP_RATIO: float = 1.0001
# Upper bound for autobatcher probe when no workload atom cap is configured.
DEFAULT_AUTOBATCHER_PROBE_CAP_ATOMS: int = 500_000
# Target fraction of free VRAM (leaves 30% headroom for allocator fragmentation / cuBLAS).
DEFAULT_TARGET_VRAM_FRACTION: float = 0.70
MIN_TARGET_VRAM_FRACTION: float = 0.05
# Live VRAM calibration guardrails: skip 2-group slope probe if 1 group already
# uses >55% of free VRAM, floor marginal slope at 35% of 1-group cost to avoid
# over-extrapolating, and step down by 15% up to 4 times if verification OOMs.
CALIBRATION_METRIC_EPS: float = 1e-6
CALIBRATION_SINGLE_GROUP_HEADROOM: float = 0.55
CALIBRATION_MIN_MARGINAL_FRACTION: float = 0.35
CALIBRATION_VERIFY_ATTEMPTS: int = 4
CALIBRATION_OOM_STEPDOWN_FACTOR: float = 0.85
# Non-periodic bounding-box padding (Å) and Å³ -> nm³ conversion matching TorchSim's density metric.
_BBOX_NONPERIODIC_PAD_A: float = 2.0
_ANG3_PER_NM3: float = 1000.0

_TORCHSIM_WARNINGS_REGISTERED = False
_TORCHSIM_LOG_FILTER_INSTALLED = False
_TORCHSIM_QUIET_LOCK = threading.Lock()


class _UnconvergedRunnersLogFilter(logging.Filter):
    """Silence TorchSim max-steps warning logs during bounded relax/NEB passes."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not (
            "reached the maximum number of steps (" in msg
            and "without converging." in msg
        )


_UNCONVERGED_RUNNERS_LOG_FILTER = _UnconvergedRunnersLogFilter()
_UNCONVERGED_MAX_STEPS_RE = (
    r"\d+ of \d+ (?:systems|optimizer groups) reached the maximum "
    r"number of steps \(\d+\) without converging\."
)


def register_torchsim_warning_filters() -> None:
    """Suppress known upstream warp/torch-sim warnings (not actionable in SCGO)."""
    global _TORCHSIM_WARNINGS_REGISTERED, _TORCHSIM_LOG_FILTER_INSTALLED
    with _TORCHSIM_QUIET_LOCK:
        if not _TORCHSIM_WARNINGS_REGISTERED:
            warnings.filterwarnings(
                "ignore",
                message=r"The \.grad attribute of a Tensor that is not a leaf Tensor",
                category=UserWarning,
                module=r"warp\._src\.torch",
            )
            warnings.filterwarnings(
                "ignore",
                message=_UNCONVERGED_MAX_STEPS_RE,
                category=UserWarning,
            )
            _TORCHSIM_WARNINGS_REGISTERED = True
        if not _TORCHSIM_LOG_FILTER_INSTALLED:
            runners_logger = logging.getLogger("torch_sim.runners")
            if _UNCONVERGED_RUNNERS_LOG_FILTER not in runners_logger.filters:
                runners_logger.addFilter(_UNCONVERGED_RUNNERS_LOG_FILTER)
            _TORCHSIM_LOG_FILTER_INSTALLED = True


def step_down_scaler(
    curr: float, floor_opt: float | None, factor: float
) -> float | None:
    """Step down an auto-calibrated memory scaler without crossing ``floor_opt``."""
    if curr <= 0:
        return None
    if floor_opt is not None and floor_opt > 0:
        if curr <= floor_opt * OOM_SCALER_FLOOR_STOP_RATIO:
            return None
        return max(curr * factor, floor_opt * OOM_SCALER_FLOOR_CLAMP_RATIO)
    return curr * factor


@dataclass
class VramBatcherState:
    """Cached VRAM scaler metadata shared across transient NEB autobatchers."""

    max_memory_scaler: float | None = None
    scaler_cap_atoms: int | None = None
    min_group_scaler: float | None = None
    vram_clamped_groups: int | None = None
    backed_off: bool = False

    def reset(self) -> None:
        self.max_memory_scaler = None
        self.scaler_cap_atoms = None
        self.min_group_scaler = None
        self.vram_clamped_groups = None
        self.backed_off = False

    def step_down(self, factor: float) -> bool:
        if self.max_memory_scaler is None:
            return False
        reduced = step_down_scaler(
            float(self.max_memory_scaler), self.min_group_scaler, factor
        )
        if reduced is None:
            return False
        self.max_memory_scaler = reduced
        self.vram_clamped_groups = None
        self.backed_off = True
        return True

    def can_reuse_for(self, probe_cap: int, *, explicit_atom_cap: int | None) -> bool:
        if self.max_memory_scaler is None or self.scaler_cap_atoms is None:
            return False
        if self.scaler_cap_atoms < probe_cap:
            return False
        if explicit_atom_cap is not None:
            return self.scaler_cap_atoms <= max(explicit_atom_cap, probe_cap)
        return True

    def apply_to_batcher(self, batcher: Any, *, from_cache: bool) -> None:
        if self.min_group_scaler is not None:
            cast(Any, batcher)._scgo_min_group_scaler = self.min_group_scaler
        if from_cache and self.vram_clamped_groups is not None:
            cast(Any, batcher)._scgo_vram_clamped_groups = self.vram_clamped_groups

    def capture_from_batcher(
        self,
        batcher: Any,
        *,
        probe_cap: int,
    ) -> None:
        scaler = getattr(batcher, "max_memory_scaler", None)
        if scaler is None:
            return
        scaler_f = float(scaler)
        strictly_broader_cap = (
            self.scaler_cap_atoms is not None and probe_cap > self.scaler_cap_atoms
        )
        broader_cap = self.scaler_cap_atoms is None or strictly_broader_cap
        higher_scaler = not self.backed_off and (
            self.max_memory_scaler is None or scaler_f > self.max_memory_scaler
        )
        if broader_cap or higher_scaler:
            self.max_memory_scaler = scaler_f
            self.scaler_cap_atoms = (
                probe_cap
                if self.scaler_cap_atoms is None
                else max(self.scaler_cap_atoms, probe_cap)
            )
            if strictly_broader_cap:
                self.backed_off = False
            self.vram_clamped_groups = getattr(
                batcher, "_scgo_vram_clamped_groups", None
            )
            batcher_min = getattr(batcher, "_scgo_min_group_scaler", None)
            if batcher_min is not None:
                self.min_group_scaler = batcher_min


def clear_batcher_scaler(*batchers: Any) -> None:
    """Clear auto-calibrated VRAM scaler state on one or more AutoBatcher instances."""
    for batcher in batchers:
        if batcher is None or isinstance(batcher, bool):
            continue
        batcher.max_memory_scaler = None
        cast(Any, batcher)._scgo_vram_clamped_groups = None
        cast(Any, batcher)._scgo_min_group_scaler = None


def evict_batcher_cached_states(*batchers: Any) -> None:
    """Release transient GPU ``SimState`` buffers retained on AutoBatcher instances."""
    for batcher in batchers:
        if batcher is None or isinstance(batcher, bool):
            continue
        for attr in ("_batched", "_first_batch", "states_iterator"):
            if hasattr(batcher, attr):
                setattr(batcher, attr, None)
        pending = getattr(batcher, "_pending", None)
        if pending is not None and hasattr(pending, "clear"):
            pending.clear()


def count_incoming_groups(system_in: Any) -> int:
    if hasattr(system_in, "n_groups"):
        return max(1, int(system_in.n_groups))
    if isinstance(system_in, Sequence):
        return len(system_in)
    return 1


def batched_state_and_group_scalers(
    ts_mod: Any,
    dtype: Any,
    system_in: Any,
    *,
    device: Any,
    memory_scales_with: str,
    cutoff: float,
) -> tuple[Any, list[float]] | None:
    """Convert ``system_in`` to a batched ``SimState`` and compute per-group memory metrics."""
    _group_memory_scalers = require_torchsim_autobatch()._group_memory_scalers

    if hasattr(system_in, "n_groups") and hasattr(system_in, "n_atoms"):
        batched = system_in
    elif isinstance(system_in, Sequence) and len(system_in) > 0:
        batched = ts_mod.initialize_state(list(system_in), device, cast(Any, dtype))
    else:
        return None
    scalers = [
        float(s)
        for s in _group_memory_scalers(
            batched, cast(Any, memory_scales_with), float(cutoff)
        )
    ]
    return batched, scalers


def _atoms_n_atoms_x_density_scaler(atoms: Atoms) -> float:
    """Compute ``n_atoms * (n_atoms / volume_nm3)`` directly on ASE ``Atoms``."""
    n_atoms = len(atoms)
    if n_atoms == 0:
        return 0.0
    pbc = tuple(bool(x) for x in atoms.pbc)
    if all(pbc):
        volume = abs(float(np.linalg.det(atoms.cell.array))) / _ANG3_PER_NM3
    else:
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        bbox = pos.max(axis=0) - pos.min(axis=0)
        for axis_idx, periodic in enumerate(pbc):
            if not periodic:
                bbox[axis_idx] += _BBOX_NONPERIODIC_PAD_A
        volume = float(np.prod(bbox)) / _ANG3_PER_NM3
    return (
        float(n_atoms) * (float(n_atoms) / volume) if volume > 0.0 else float(n_atoms)
    )


def max_incoming_group_scaler(
    ts_mod: Any,
    dtype: Any,
    system_in: Any,
    *,
    memory_scales_with: str,
    cutoff: float,
) -> float | None:
    """Return the maximum per-group memory metric of ``system_in``, or None."""
    if memory_scales_with == "n_atoms":
        if hasattr(system_in, "n_groups") and hasattr(system_in, "n_atoms"):
            n_groups = int(system_in.n_groups)
            group_idx = getattr(system_in, "group_idx", None)
            sys_idx = getattr(system_in, "system_idx", None)
            if (
                isinstance(group_idx, torch.Tensor)
                and isinstance(sys_idx, torch.Tensor)
                and n_groups > 0
            ):
                counts = torch.bincount(group_idx[sys_idx], minlength=n_groups)
                return float(counts.max().item())
            n_per_sys = getattr(system_in, "n_atoms_per_system", None)
            if isinstance(n_per_sys, torch.Tensor) and n_per_sys.numel() > 0:
                return float(n_per_sys.max().item())
            return float(system_in.n_atoms)
        if isinstance(system_in, Sequence) and len(system_in) > 0:
            return float(max(len(a) for a in system_in))
        return None
    if (
        memory_scales_with == "n_atoms_x_density"
        and isinstance(system_in, Sequence)
        and not hasattr(system_in, "n_groups")
    ):
        if not system_in:
            return None
        if all(isinstance(a, Atoms) for a in system_in):
            return max(_atoms_n_atoms_x_density_scaler(a) for a in system_in)
    resolved = batched_state_and_group_scalers(
        ts_mod,
        dtype,
        system_in,
        device=torch.device("cpu"),
        memory_scales_with=memory_scales_with,
        cutoff=cutoff,
    )
    if resolved is None:
        return None
    _, scalers = resolved
    return max(scalers, default=None)


def calibrate_vram_with_meta(
    ts_mod: Any,
    device: Any,
    dtype: Any,
    system_in: Any,
    model: Any,
    *,
    probe_cap: int,
    memory_scales_with: str,
    cutoff: float,
    max_memory_padding: float,
    target_vram_fraction: float,
) -> tuple[float | None, int | None, float | None]:
    """Return ``(calibrated_scaler, input_clamped_groups, max_single_group_scaler)``."""
    ab_mod = require_torchsim_autobatch()
    _group_system_offsets = ab_mod._group_system_offsets
    _systems_of_groups = ab_mod._systems_of_groups

    resolved = batched_state_and_group_scalers(
        ts_mod,
        dtype,
        system_in,
        device=device,
        memory_scales_with=memory_scales_with,
        cutoff=cutoff,
    )
    if resolved is None:
        return None, None, None
    batched, group_scalers = resolved
    if not group_scalers:
        return None, None, None
    n_groups = len(group_scalers)
    max_scaler_val = max(float(max(group_scalers)), CALIBRATION_METRIC_EPS)
    eff_padding = min(1.0, max(float(max_memory_padding), CALIBRATION_METRIC_EPS))

    max_idx = int(np.argmax(group_scalers))
    offsets = _group_system_offsets(batched)
    max_group_state: Any = batched[_systems_of_groups([max_idx], offsets)]
    resolved = batched = None
    g_atoms = max(1, int(max_group_state.n_atoms))
    g_metric = max(float(group_scalers[max_idx]), CALIBRATION_METRIC_EPS)
    cap_groups = max(1, max(1, int(probe_cap)) // g_atoms)
    if n_groups <= 1:
        clamped = 1 if cap_groups > 1 else None
        return max_scaler_val, clamped, max_scaler_val
    b_max = max(1, min(n_groups, cap_groups))
    if b_max <= 1:
        return max_scaler_val, None, max_scaler_val

    dev = as_torch_device(device)

    def _measure_transient_bytes_or_oom(rep_count: int) -> int | None:
        try:
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            base_alloc = int(torch.cuda.memory_allocated(dev))
            base_reserved = int(torch.cuda.memory_reserved(dev))
            torch.cuda.reset_peak_memory_stats(dev)
            probe_state = (
                max_group_state
                if rep_count == 1
                else ts_mod.concatenate_states([max_group_state] * rep_count)
            )
            out = model(probe_state)
            torch.cuda.synchronize(dev)
            peak_alloc = int(torch.cuda.max_memory_allocated(dev))
            peak_reserved = int(torch.cuda.max_memory_reserved(dev))
            del out, probe_state
            return max(1, peak_alloc - base_alloc, peak_reserved - base_reserved)
        except (MemoryError, RuntimeError) as exc:
            if not is_cuda_oom_error(exc):
                raise
            clear_oom_traceback(exc)
            return None

    try:
        release_gpu_memory(device=dev)
        free_bytes, _total_bytes = torch.cuda.mem_get_info(dev)
        budget_bytes = float(free_bytes) * float(target_vram_fraction)

        mem_1 = _measure_transient_bytes_or_oom(1)
        if mem_1 is None:
            return max_scaler_val, None, max_scaler_val

        b_verified = 1
        delta_mem = float(mem_1)
        if b_max >= 2 and float(mem_1) < (
            CALIBRATION_SINGLE_GROUP_HEADROOM * float(free_bytes)
        ):
            mem_2 = _measure_transient_bytes_or_oom(2)
            if mem_2 is None:
                return max_scaler_val, None, max_scaler_val
            b_verified = 2
            delta_mem = max(
                float(mem_2 - mem_1),
                CALIBRATION_MIN_MARGINAL_FRACTION * float(mem_1),
                1.0,
            )

        b_opt = int(
            np.clip(
                1 + math.floor(max(0.0, budget_bytes - float(mem_1)) / delta_mem),
                1,
                b_max,
            )
        )
        b_accepted = b_verified
        if b_opt > b_verified:
            b_try = b_opt
            for _ in range(CALIBRATION_VERIFY_ATTEMPTS):
                if b_try <= b_verified:
                    b_accepted = b_verified
                    break
                mem_try = _measure_transient_bytes_or_oom(b_try)
                if mem_try is None:
                    release_gpu_memory(device=dev)
                    b_try = max(
                        b_verified,
                        min(
                            b_try - 1,
                            math.floor(b_try * CALIBRATION_OOM_STEPDOWN_FACTOR),
                        ),
                    )
                    continue
                if float(mem_try) <= budget_bytes:
                    b_accepted = b_try
                else:
                    b_accepted = max(
                        b_verified,
                        min(
                            b_try - 1,
                            math.floor(b_try * (budget_bytes / float(mem_try))),
                        ),
                    )
                break

        clamped_groups = b_max if (b_accepted >= b_max and b_max < cap_groups) else None
        calibrated_val = float(
            max(float(b_accepted) * g_metric * eff_padding, max_scaler_val)
        )
        return calibrated_val, clamped_groups, max_scaler_val
    finally:
        max_group_state = None
        if torch.cuda.is_available():
            release_gpu_memory(device=dev)


def call_torchsim_quiet(
    fn: Callable[[], Any],
    *,
    on_complete: Callable[[list[str]], None],
) -> Any:
    """Run ``fn`` suppressing Model Memory Estimation stdout and max-steps warnings."""
    register_torchsim_warning_filters()
    captured: list[str] = []
    if threading.current_thread() is threading.main_thread():
        with (
            warnings.catch_warnings(),
            suppress_matching_stdout(MODEL_MEMORY_ESTIMATION, captured=captured),
        ):
            warnings.filterwarnings(
                "ignore",
                message=_UNCONVERGED_MAX_STEPS_RE,
                category=UserWarning,
            )
            result = fn()
    else:
        result = fn()
    on_complete(captured)
    drain_inductor_filelock_summary(logger)
    return result


def run_items_recovering_oom[ItemT, ResultT, SplitMetaT](
    items: list[ItemT],
    *,
    run_once_fn: Callable[[list[ItemT]], list[ResultT]],
    evict_and_release_vram: Callable[[], str],
    backoff_scalers: Callable[[float], bool],
    item_noun: str,
    same_batch_retry: bool = True,
    scaler_backoff_steps: int = 0,
    on_single_item_oom: Callable[[ItemT, str, str], list[ResultT]],
    snapshot_split_meta: Callable[[int], SplitMetaT] | None = None,
    on_split_merge: Callable[[SplitMetaT, SplitMetaT], None] | None = None,
    is_oom_fn: Callable[[BaseException], bool] | None = None,
) -> list[ResultT]:
    """Execute ``run_once_fn(items)`` with VRAM release, scaler backoff, and binary split."""
    oom_check = is_oom_fn if is_oom_fn is not None else is_cuda_oom_error
    try:
        return run_once_fn(items)
    except (MemoryError, RuntimeError) as exc:
        if not oom_check(exc):
            raise
        oom_msg = clear_oom_traceback(exc)

    # Exit `except` before freeing GPU memory so `exc` drops frame tensor refs.
    report = evict_and_release_vram()
    recurse_kw: dict[str, Any] = {
        "run_once_fn": run_once_fn,
        "evict_and_release_vram": evict_and_release_vram,
        "backoff_scalers": backoff_scalers,
        "item_noun": item_noun,
        "on_single_item_oom": on_single_item_oom,
        "snapshot_split_meta": snapshot_split_meta,
        "on_split_merge": on_split_merge,
        "is_oom_fn": oom_check,
    }
    if same_batch_retry:
        logger.warning(
            "TorchSim batch of %d %s ran out of GPU memory (%s). "
            "%s. Retrying the same batch.",
            len(items),
            item_noun,
            oom_msg,
            report,
        )
        return run_items_recovering_oom(
            items,
            same_batch_retry=False,
            scaler_backoff_steps=scaler_backoff_steps,
            **recurse_kw,
        )
    if (
        scaler_backoff_steps > 0
        and len(items) > 1
        and backoff_scalers(OOM_SCALER_BACKOFF_FACTOR)
    ):
        logger.warning(
            "TorchSim batch of %d %s still exceeded VRAM (%s). "
            "%s. Stepping down auto-calibrated batcher scaler by %.2fx.",
            len(items),
            item_noun,
            oom_msg,
            report,
            OOM_SCALER_BACKOFF_FACTOR,
        )
        return run_items_recovering_oom(
            items,
            same_batch_retry=False,
            scaler_backoff_steps=scaler_backoff_steps - 1,
            **recurse_kw,
        )
    if len(items) == 1:
        return on_single_item_oom(items[0], oom_msg, report)
    mid = len(items) // 2
    logger.warning(
        "TorchSim batch of %d %s still does not fit after "
        "releasing GPU caches (%s). %s. Retrying as %d and %d.",
        len(items),
        item_noun,
        oom_msg,
        report,
        mid,
        len(items) - mid,
    )
    left = run_items_recovering_oom(
        items[:mid],
        same_batch_retry=False,
        scaler_backoff_steps=0,
        **recurse_kw,
    )
    left_meta = (
        snapshot_split_meta(len(left)) if snapshot_split_meta is not None else None
    )
    right = run_items_recovering_oom(
        items[mid:],
        same_batch_retry=False,
        scaler_backoff_steps=0,
        **recurse_kw,
    )
    right_meta = (
        snapshot_split_meta(len(right)) if snapshot_split_meta is not None else None
    )
    if on_split_merge is not None and left_meta is not None and right_meta is not None:
        on_split_merge(left_meta, right_meta)
    return left + right
