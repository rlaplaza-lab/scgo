"""Shared Torch device resolution for MACE / UMA / UPET / TorchSim helpers."""

from __future__ import annotations

from typing import Any

from scgo.exceptions import SCGOConfigurationError, SCGOValidationError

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


def _normalize_device_str(device: str | object) -> str:
    return str(device).strip().lower()


def _has_valid_index(device_str: str, prefix: str) -> bool:
    if not device_str.startswith(f"{prefix}:"):
        return False
    suffix = device_str[len(prefix) + 1 :]
    return suffix.isascii() and suffix.isdigit()


def _is_supported(device_str: str, *, allow_mps: bool) -> bool:
    if device_str == "cpu":
        return True
    if device_str in ("mps", "mps:0"):
        return allow_mps
    return device_str == "cuda" or _has_valid_index(device_str, "cuda")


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
        mps_backend = getattr(torch.backends, "mps", None)
        if allow_mps and mps_backend is not None and mps_backend.is_available():
            return "mps"
        return "cpu"

    selected = _normalize_device_str(device)
    if _is_supported(selected, allow_mps=allow_mps):
        if selected == "cuda" or selected.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise SCGOConfigurationError(
                    f"{backend_name}: requested device {selected!r}, "
                    "but CUDA is not available."
                )
            if selected.startswith("cuda:"):
                idx = int(selected.split(":", 1)[1])
                count = int(torch.cuda.device_count())
                if idx >= count:
                    raise SCGOConfigurationError(
                        f"{backend_name}: requested device {selected!r}, "
                        f"but only {count} CUDA device(s) available."
                    )
        elif selected in ("mps", "mps:0"):
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is None or not mps_backend.is_available():
                raise SCGOConfigurationError(
                    f"{backend_name}: requested device {selected!r}, "
                    "but MPS is not available."
                )
        return selected

    raise SCGOValidationError(
        f"{backend_name}: unsupported device {selected!r} "
        f"(allow_mps={allow_mps}); use cuda, cpu"
        + (", or mps" if allow_mps else "")
        + "."
    )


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
    if isinstance(dtype, torch.dtype) and dtype in (torch.float32, torch.float64):
        return dtype
    name = normalize_torch_dtype_name(dtype, label=label)
    return torch.float64 if name == "float64" else torch.float32


def as_torch_device(device: Any) -> Any:
    """Coerce ``device`` (string, int, or ``torch.device``) into a ``torch.device``."""
    _require_torch()
    if isinstance(device, bool):
        raise SCGOValidationError(
            f"Invalid torch device {device!r}: expected str, int, or torch.device, not bool."
        )
    if isinstance(device, torch.device):
        return device
    return torch.device(device if isinstance(device, int) else str(device))


def canonical_cuda_device_key(device: Any) -> str:
    """Return a canonical device key string matching :func:`devices_equivalent`."""
    resolved = as_torch_device(device)
    if resolved.type == "cuda" and resolved.index is None and torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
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
    a, b = as_torch_device(dev_a), as_torch_device(dev_b)
    if a.type != b.type:
        return False
    if a.type == "cuda":
        cur = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return (cur if a.index is None else a.index) == (
            cur if b.index is None else b.index
        )
    return (
        (a.index or 0) == (b.index or 0)
        if a.type in ("cpu", "mps")
        else a.index == b.index
    )


def normalize_pbc_tensor(raw_pbc: Any, n_systems: int, device: Any) -> Any:
    """Normalize scalar/1D/2D ``pbc`` into a ``(n_systems, 3)`` boolean tensor."""
    _require_torch("normalize_pbc_tensor")
    pbc = torch.as_tensor(raw_pbc, dtype=torch.bool, device=device)
    if pbc.ndim == 0:
        return pbc.reshape(1, 1).expand(n_systems, 3)
    if pbc.ndim == 1:
        if pbc.numel() == 1:
            return pbc.reshape(1, 1).expand(n_systems, 3)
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
