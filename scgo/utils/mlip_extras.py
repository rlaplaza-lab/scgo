"""Optional MLIP install extras (MACE vs UMA vs UPET) — detect conflicts."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import os
import re
import sys
import threading
from collections.abc import Iterator

from scgo.exceptions import SCGOConfigurationError
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

# SCGO MLIP extras: (extra_key, unique_module, distributions, display_label).
# ``torch_sim`` is shared by all three extras, so only these names discriminate.
_MLIP_STACKS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("mace", "mace", ("mace-torch",), "MACE (scgo[mace])"),
    ("uma", "fairchem.core", ("fairchem-core",), "UMA/fairchem (scgo[uma])"),
    ("upet", "upet", ("upet",), "UPET (scgo[upet])"),
)


def missing_mlip_extra_msg(pkg: str, extra: str) -> str:
    """Build a consistent missing-dependency error message for an MLIP extra."""
    others = " or ".join(f"[{key}]" for key, *_ in _MLIP_STACKS if key != extra)
    return (
        f"{pkg} is not installed. Install with: pip install 'scgo[{extra}]' "
        f"(do not combine with the {others} extras in the same environment)."
    )


_TORCH_WEIGHTS_ONLY_ENV_KEYS: tuple[str, ...] = (
    "TORCH_FORCE_WEIGHTS_ONLY_LOAD",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD",
)
_TORCH_WEIGHTS_ONLY_ENV_LOCK = threading.RLock()
_TORCH_WEIGHTS_ONLY_ENV_COUNT = 0
_TORCH_WEIGHTS_ONLY_ENV_SAVED: dict[str, str] = {}
_VERSION_SUFFIX_RE = re.compile(r"-v\d.*$")


@contextlib.contextmanager
def suppress_torch_force_no_weights_only_load_env() -> Iterator[None]:
    """Temporarily clear torch weights_only env overrides and restore on exit.

    Thread-safe and reentrant (reference-counted under a lock): the first active
    caller pops the env vars and the last exiting caller restores them.

    The real PyTorch variable is ``TORCH_FORCE_WEIGHTS_ONLY_LOAD`` (set ``"0"``
    to disable the >=2.6 default); the misnamed ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD``
    is also cleared for consistency. SCGO scopes ``weights_only=False`` via
    ``torch_load_weights_only_false`` in ``scgo.calculators.mace_helpers``.
    """
    global _TORCH_WEIGHTS_ONLY_ENV_COUNT, _TORCH_WEIGHTS_ONLY_ENV_SAVED
    with _TORCH_WEIGHTS_ONLY_ENV_LOCK:
        if _TORCH_WEIGHTS_ONLY_ENV_COUNT == 0:
            _TORCH_WEIGHTS_ONLY_ENV_SAVED = {
                key: os.environ.pop(key)
                for key in _TORCH_WEIGHTS_ONLY_ENV_KEYS
                if key in os.environ
            }
        else:
            for key in _TORCH_WEIGHTS_ONLY_ENV_KEYS:
                if key in os.environ:
                    _TORCH_WEIGHTS_ONLY_ENV_SAVED.setdefault(key, os.environ.pop(key))
        _TORCH_WEIGHTS_ONLY_ENV_COUNT += 1
    try:
        yield
    finally:
        with _TORCH_WEIGHTS_ONLY_ENV_LOCK:
            _TORCH_WEIGHTS_ONLY_ENV_COUNT = max(0, _TORCH_WEIGHTS_ONLY_ENV_COUNT - 1)
            if _TORCH_WEIGHTS_ONLY_ENV_COUNT == 0:
                saved = _TORCH_WEIGHTS_ONLY_ENV_SAVED
                _TORCH_WEIGHTS_ONLY_ENV_SAVED = {}
                for key, value in saved.items():
                    os.environ[key] = value


def is_module_available(name: str) -> bool:
    """Return True when ``importlib.util.find_spec(name)`` finds a module."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


TORCHSIM_MIN_VERSION = "0.7.0"


def package_version_at_least(dist_name: str, minimum: str) -> bool | None:
    """Return True/False comparing installed ``dist_name`` to ``minimum``, or None if unknown."""
    from packaging.version import InvalidVersion, Version

    try:
        raw = importlib.metadata.version(dist_name)
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return None
    if not isinstance(raw, str):
        return None
    try:
        return Version(raw) >= Version(minimum)
    except InvalidVersion:
        return None


def ensure_torchsim_version(minimum: str = TORCHSIM_MIN_VERSION) -> None:
    """Raise :class:`SCGOConfigurationError` if installed ``torch_sim`` is below ``minimum``."""
    mod = sys.modules.get("torch_sim")
    if mod is not None and getattr(mod, "__file__", None) is None:
        return
    if package_version_at_least("torch-sim-atomistic", minimum) is False:
        ver = importlib.metadata.version("torch-sim-atomistic")
        raise SCGOConfigurationError(
            f"SCGO requires torch-sim-atomistic>={minimum} (found {ver}). "
            f"Upgrade with: pip install 'torch-sim-atomistic=={minimum}'."
        )


def _distribution_available(name: str) -> bool:
    """Return True when ``name`` is an installed distribution in this env."""
    try:
        importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        # Editable / partially written metadata should never break detection.
        logger.debug("Could not read distribution metadata for %s: %s", name, exc)
        return False
    return True


def installed_mlip_stacks() -> tuple[bool, bool, bool]:
    """Return (mace_stack_present, uma_stack_present, upet_stack_present).

    A stack counts as present only when its identifying distribution is
    installed *and* its unique identifying module is importable.
    """
    mace, uma, upet = (
        any(_distribution_available(dist) for dist in distributions)
        and is_module_available(module)
        for _, module, distributions, _ in _MLIP_STACKS
    )
    return mace, uma, upet


def infer_model_name_from_calculator(
    calculator: object,
    *,
    prefixes: tuple[str, ...] = (),
    strip_version_suffix: bool = False,
) -> str | None:
    """Return ``model_name``, else a ``name`` with a matching prefix stripped."""
    model_name = getattr(calculator, "model_name", None)
    if isinstance(model_name, str) and model_name:
        return model_name
    name = getattr(calculator, "name", None)
    if not isinstance(name, str) or not name:
        return None
    for prefix in prefixes:
        if name.startswith(prefix):
            suffix = name.removeprefix(prefix)
            if strip_version_suffix and suffix:
                suffix = _VERSION_SUFFIX_RE.sub("", suffix)
            return suffix or None
    return None


def ensure_mace_uma_not_both_installed() -> None:
    """Fail if more than one MLIP stack is importable (unsupported mixed env)."""
    installed = [
        label
        for present, (*_, label) in zip(
            installed_mlip_stacks(), _MLIP_STACKS, strict=True
        )
        if present
    ]
    if len(installed) <= 1:
        return
    msg = (
        f"Multiple MLIP stacks are importable: {', '.join(installed)}. "
        "Install exactly one extra: pip install 'scgo[mace]', 'scgo[uma]', "
        "or 'scgo[upet]' in separate environments to avoid dependency conflicts."
    )
    raise SCGOConfigurationError(msg)
