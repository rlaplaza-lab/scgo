"""Optional MLIP install extras (MACE vs UMA vs UPET) — detect conflicts."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import os
import re
import threading
from collections.abc import Iterator

from scgo.exceptions import SCGOConfigurationError
from scgo.utils.logging import get_logger

logger = get_logger(__name__)

# SCGO MLIP extras and the importable module that *uniquely* identifies each
# extra's stack. ``torch_sim`` is shared by all three extras, so it must not be
# used for discrimination — only these names are unique to a single extra.
_MLIP_EXTRA_MODULES: dict[str, str] = {
    "mace": "mace",
    "uma": "fairchem.core",
    "upet": "upet",
}

# Distributions that uniquely identify each MLIP stack. Probing these directly
# is what tells us whether a stack is *really* installed in this environment.
_MLIP_EXTRA_DISTRIBUTIONS: dict[str, tuple[str, ...]] = {
    "mace": ("mace-torch",),
    "uma": ("fairchem-core",),
    "upet": ("upet",),
}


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


def package_version_at_least(dist_name: str, minimum: str) -> bool | None:
    """Return True/False comparing installed ``dist_name`` to ``minimum``, or None if unknown."""
    try:
        raw = importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    try:
        from packaging.version import InvalidVersion, Version

        return Version(raw) >= Version(minimum)
    except (ImportError, InvalidVersion):
        return None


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


def _installed_scgo_extras() -> set[str]:
    """Return the set of MLIP extras whose real stack is installed.

    Detection probes the *actual* MLIP distributions (``mace-torch``,
    ``fairchem-core``, ``upet``) instead of parsing SCGO's own
    ``Requires-Dist`` metadata. The metadata route lists every declared extra
    regardless of what is installed (making detection a no-op) and can be
    missing or unreadable for editable installs.
    """
    found: set[str] = set()
    for extra, distributions in _MLIP_EXTRA_DISTRIBUTIONS.items():
        if any(_distribution_available(dist) for dist in distributions):
            found.add(extra)
    return found


def installed_mlip_stacks() -> tuple[bool, bool, bool]:
    """Return (mace_stack_present, uma_stack_present, upet_stack_present).

    A stack counts as present only when its identifying distribution is
    installed *and* its unique identifying module is importable.
    """
    installed_extras = _installed_scgo_extras()
    mace = "mace" in installed_extras and is_module_available(
        _MLIP_EXTRA_MODULES["mace"]
    )
    uma = "uma" in installed_extras and is_module_available(_MLIP_EXTRA_MODULES["uma"])
    upet = "upet" in installed_extras and is_module_available(
        _MLIP_EXTRA_MODULES["upet"]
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
    mace, uma, upet = installed_mlip_stacks()
    installed: list[str] = []
    if mace:
        installed.append("MACE (scgo[mace])")
    if uma:
        installed.append("UMA/fairchem (scgo[uma])")
    if upet:
        installed.append("UPET (scgo[upet])")
    if len(installed) <= 1:
        return
    msg = (
        f"Multiple MLIP stacks are importable: {', '.join(installed)}. "
        "Install exactly one extra: pip install 'scgo[mace]', 'scgo[uma]', "
        "or 'scgo[upet]' in separate environments to avoid dependency conflicts."
    )
    raise SCGOConfigurationError(msg)
