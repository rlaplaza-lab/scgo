"""Shared Torch device resolution for MACE / UMA / UPET / TorchSim helpers."""

from __future__ import annotations

import weakref
from typing import Any

from scgo.exceptions import SCGOConfigurationError, SCGOValidationError
from scgo.utils.cuda import parse_cuda_device

torch: Any
try:
    import torch as _torch

    torch = _torch
except ImportError:
    torch = None  # PyTorch unavailable; module still importable.


def _require_torch(label: str | None = None) -> Any:
    if torch is None:
        prefix = f"{label}: " if label else ""
        raise SCGOConfigurationError(
            f"{prefix}PyTorch is not installed. "
            "Install an MLIP extra (e.g. pip install 'scgo[mace]', "
            "'scgo[uma]', or 'scgo[upet]')."
        )
    return torch


def _mps_available() -> bool:
    mps_backend = getattr(torch.backends, "mps", None)
    return mps_backend is not None and bool(mps_backend.is_available())


def _coerce_device_str(device: object, *, label: str = "torch") -> str:
    """Coerce int/str/torch.device to a lowercase string, rejecting None/bool/<0."""
    if device is None:
        raise SCGOValidationError(
            f"Invalid {label} device None: expected str, int, or torch.device."
        )
    if isinstance(device, bool):
        raise SCGOValidationError(
            f"Invalid {label} device {device!r}: expected str, int, or torch.device, not bool."
        )
    if isinstance(device, int):
        if device < 0:
            raise SCGOValidationError(
                f"Invalid {label} device {device!r}: device index must be >= 0."
            )
        return f"cuda:{device}"
    return str(device).strip().lower()


def is_cuda_device(device: object | None) -> bool:
    """Return True if ``device`` refers to a CUDA device (case-insensitive)."""
    return device is not None and parse_cuda_device(device)[0]


def _unsupported_device_error(
    backend_name: str, device: object, *, allow_mps: bool
) -> SCGOValidationError:
    suffix = ", or mps" if allow_mps else ""
    return SCGOValidationError(
        f"{backend_name}: unsupported device {device!r} "
        f"(allow_mps={allow_mps}); use cuda, cpu{suffix}."
    )


def resolve_torch_device(
    device: str | object | None,
    *,
    allow_mps: bool,
    backend_name: str,
) -> str:
    """Resolve a Torch device string (CUDA, optional MPS, else CPU).

    Explicit unsupported devices raise :exc:`SCGOValidationError`.
    """
    _require_torch(backend_name)

    if device is None:
        if torch.cuda.is_available():
            return "cuda"
        if allow_mps and _mps_available():
            return "mps"
        return "cpu"

    try:
        selected = _coerce_device_str(device, label=backend_name)
    except SCGOValidationError as exc:
        raise _unsupported_device_error(
            backend_name, device, allow_mps=allow_mps
        ) from exc

    if selected in ("cpu", "cpu:0"):
        return "cpu"
    if selected in ("mps", "mps:0") and allow_mps:
        if not _mps_available():
            raise SCGOConfigurationError(
                f"{backend_name}: requested device {selected!r}, "
                "but MPS is not available."
            )
        return selected
    is_cuda, cuda_idx = parse_cuda_device(selected)
    if is_cuda and not any(ch.isspace() for ch in selected):
        if not torch.cuda.is_available():
            raise SCGOConfigurationError(
                f"{backend_name}: requested device {selected!r}, "
                "but CUDA is not available."
            )
        if cuda_idx is not None:
            count = int(torch.cuda.device_count())
            if cuda_idx >= count:
                raise SCGOConfigurationError(
                    f"{backend_name}: requested device {selected!r}, "
                    f"but only {count} CUDA device(s) available."
                )
        return selected

    raise _unsupported_device_error(backend_name, selected, allow_mps=allow_mps)


def normalize_torch_dtype_name(dtype: object, *, label: str = "torch") -> str:
    """Validate and normalize a dtype or string to ``'float32'`` or ``'float64'``."""
    name = str(dtype).removeprefix("torch.").strip().lower()
    if name not in {"float32", "float64"}:
        raise SCGOValidationError(
            f"Unsupported {label} dtype {dtype!r}; expected float32 or float64."
        )
    return name


def resolve_torch_dtype(dtype: object, *, label: str = "torch") -> Any:
    """Resolve a torch dtype or ``'float32'``/``'float64'`` string to a ``torch.dtype``."""
    _require_torch(label)
    return getattr(torch, normalize_torch_dtype_name(dtype, label=label))


def as_torch_device(device: Any) -> Any:
    """Coerce ``device`` (string, int, or ``torch.device``) into a ``torch.device``."""
    _require_torch()
    if isinstance(device, torch.device):
        return device
    normalized = _coerce_device_str(device)
    try:
        return torch.device(normalized)
    except (RuntimeError, ValueError) as exc:
        raise SCGOValidationError(f"Invalid torch device {device!r}: {exc}") from exc


def canonical_cuda_device_key(device: Any) -> str:
    """Return a canonical device key string matching :func:`devices_equivalent`."""
    resolved = as_torch_device(device)
    if resolved.type == "cuda" and resolved.index is None:
        cur = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return f"cuda:{cur}"
    if resolved.type in ("cpu", "mps") and resolved.index in (None, 0):
        return resolved.type
    return str(resolved)


def resolve_calculator_torch_device(
    calculator: Any,
    fallback: Any,
    *,
    allow_mps: bool,
    backend_name: str,
) -> Any:
    """Resolve a ``torch.device`` from ``calculator.device`` or ``fallback.device``."""
    device_raw = getattr(calculator, "device", None)
    if device_raw is None:
        device_raw = getattr(fallback, "device", None)
    return as_torch_device(
        resolve_torch_device(device_raw, allow_mps=allow_mps, backend_name=backend_name)
    )


def devices_equivalent(dev_a: Any, dev_b: Any) -> bool:
    """True when two Torch devices refer to the same logical device (``cuda`` == ``cuda:<cur>``)."""
    return canonical_cuda_device_key(dev_a) == canonical_cuda_device_key(dev_b)


def normalize_pbc_tensor(raw_pbc: Any, n_systems: int, device: Any) -> Any:
    """Normalize scalar/1D/2D ``pbc`` into a ``(n_systems, 3)`` boolean tensor."""
    _require_torch("normalize_pbc_tensor")
    pbc = torch.as_tensor(raw_pbc, dtype=torch.bool, device=device)
    if pbc.ndim == 0 or (pbc.ndim == 1 and pbc.numel() == 1):
        return pbc.reshape(1, 1).expand(n_systems, 3)
    if pbc.ndim == 1:
        if pbc.numel() == 3:
            return pbc.unsqueeze(0).expand(n_systems, 3)
        raise SCGOValidationError(
            f"1D pbc tensor must have length 1 or 3, got shape {tuple(pbc.shape)}."
        )
    if pbc.ndim == 2:
        if pbc.shape[1] != 3 or pbc.shape[0] not in (1, n_systems):
            raise SCGOValidationError(
                f"2D pbc tensor must have shape (1, 3) or ({n_systems}, 3), "
                f"got {tuple(pbc.shape)}."
            )
        if pbc.shape[0] == 1 and n_systems != 1:
            return pbc.expand(n_systems, 3)
        return pbc
    raise SCGOValidationError(
        f"pbc tensor must be 0D, 1D, or 2D, got shape {tuple(pbc.shape)}."
    )


def _try_weakref(obj: Any) -> weakref.ReferenceType[Any] | None:
    try:
        return weakref.ref(obj)
    except TypeError:
        return None


class _TensorVersionCache:
    """Single-slot cache keyed by metadata plus weakref identity checks on tensors."""

    __slots__ = ("_key", "_refs", "_val", "_has_val")

    def __init__(self) -> None:
        self._key: tuple[Any, ...] | None = None
        self._refs: tuple[weakref.ReferenceType[Any] | None, ...] = ()
        self._val: Any = None
        self._has_val: bool = False

    def clear(self) -> None:
        self._key = None
        self._refs = ()
        self._val = None
        self._has_val = False

    def get(self, key: tuple[Any, ...], objs: tuple[Any, ...]) -> tuple[bool, Any]:
        if not self._has_val or self._key != key or len(self._refs) != len(objs):
            return False, None
        for ref, obj in zip(self._refs, objs, strict=True):
            if obj is None:
                if ref is not None:
                    return False, None
            elif ref is None or ref() is not obj:
                return False, None
        return True, self._val

    def put(self, key: tuple[Any, ...], objs: tuple[Any, ...], val: Any) -> Any:
        self._key = key
        self._refs = tuple(_try_weakref(o) if o is not None else None for o in objs)
        self._val = val
        self._has_val = True
        return val

    def __deepcopy__(self, memo: dict[int, Any]) -> _TensorVersionCache:
        _ = memo
        return _TensorVersionCache()
