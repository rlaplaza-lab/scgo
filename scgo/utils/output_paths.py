"""Campaign output directory layout for global optimization and TS search.

Every runner resolves a single **campaign root**. GO artifacts live in
``{root}/{path_key}_searches/`` and TS artifacts in
``{root}/{path_key}_ts_results/`` as siblings.
"""

from __future__ import annotations

import glob
from collections import Counter
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

from scgo.constants import normalize_calculator_name
from scgo.exceptions import SCGOValidationError
from scgo.utils.logging import get_logger
from scgo.utils.validation import validate_safe_path_segment as _validate_path_segment

logger = get_logger(__name__)
_ROOT_SUFFIXES: tuple[str, ...] = ("_searches", "_ts_results")


def _resolve_child_under(base: Path, child_name: str, label: str) -> Path:
    """Join ``child_name`` under resolved ``base`` and verify no escape."""
    base_resolved = base.expanduser().resolve()
    resolved = (base_resolved / child_name).resolve()
    if not resolved.is_relative_to(base_resolved):
        raise SCGOValidationError(
            f"{label} resolves outside base directory {base_resolved}: {resolved}"
        )
    return resolved


def check_unique_campaign_keys(keys: Sequence[str], campaign_name: str) -> None:
    """Raise ``SCGOValidationError`` if ``keys`` contains duplicates."""
    counts = Counter(keys)
    if len(counts) != len(keys):
        dupes = [k for k, c in counts.items() if c > 1]
        raise SCGOValidationError(
            f"Duplicate campaign path_key(s) in {campaign_name}: {dupes}. "
            "Each campaign item must resolve to a unique path key."
        )


def _iter_matching_xyz_files(
    directory: str | Path, pattern_prefix: str, suffix_glob: str
) -> list[Path]:
    """Return non-directory ``{pattern_prefix}{suffix_glob}`` paths under ``directory``."""
    base = Path(directory)
    if not base.is_dir():
        return []
    pattern = f"{glob.escape(pattern_prefix)}{suffix_glob}"
    return [p for p in base.glob(pattern) if not p.is_dir()]


def has_matching_xyz_files(
    directory: str | Path, pattern_prefix: str, suffix_glob: str
) -> bool:
    """Return True if any non-directory ``{pattern_prefix}{suffix_glob}`` file exists."""
    return bool(_iter_matching_xyz_files(directory, pattern_prefix, suffix_glob))


def prune_stale_xyz_files(
    directory: str | Path,
    pattern_prefix: str,
    suffix_glob: str,
    *,
    keep: Collection[Path],
) -> int:
    """Remove stale ``{pattern_prefix}{suffix_glob}`` files in ``directory`` not in ``keep``.

    Callers must pass ``keep`` explicitly (e.g. ``keep=set()`` to prune all
    matching files) so accidental full-directory wipes cannot happen via a
    default argument.

    Best-effort housekeeping: per-file ``OSError`` (e.g. NFS busy files or
    permissions) is logged at ``WARNING`` and skipped so a completed search is
    never aborted after optimization. Returns the number of removed files.
    """
    paths = _iter_matching_xyz_files(directory, pattern_prefix, suffix_glob)
    if not paths:
        return 0
    keep_resolved = {p.resolve() for p in keep}
    removed = 0
    for path in paths:
        if path.resolve() not in keep_resolved:
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError as exc:
                logger.warning("Failed to prune stale XYZ file %s: %s", path, exc)
    if removed:
        logger.debug("Pruned %d stale XYZ file(s) under %s", removed, Path(directory))
    return removed


def formula_searches_dir(root: str | Path, formula: str) -> Path:
    """Return ``{root}/{path_key}_searches`` (``formula`` is the path key)."""
    safe_formula = _validate_path_segment(formula, "formula")
    return _resolve_child_under(Path(root), f"{safe_formula}_searches", "formula")


def formula_ts_results_dir(root: str | Path, formula: str) -> Path:
    """Return ``{root}/{path_key}_ts_results`` (``formula`` is the path key)."""
    safe_formula = _validate_path_segment(formula, "formula")
    return _resolve_child_under(Path(root), f"{safe_formula}_ts_results", "formula")


def calculator_slug_from_go_params(go_params: dict[str, Any] | None) -> str:
    """Return the lowercase calculator slug used in default campaign-root names."""
    c = normalize_calculator_name((go_params or {}).get("calculator", "MACE"))
    return c.lower() or "calc"


def resolve_campaign_root_from_args(
    output_dir: str | Path | None,
    *,
    output_root: str | Path | None = None,
    output_stem: str | None = None,
    path_key: str,
    calc_slug: str | None = None,
) -> Path:
    """Resolve the single campaign root shared by every runner.

    Resolution order:

    - ``output_dir`` given: a ``*_searches`` / ``*_ts_results`` path resolves to
      its parent; anything else is the campaign root itself.
    - ``output_root`` or ``output_stem`` given: build the ``go_ts``-style default
      ``{output_root or ./scgo_runs}/{output_stem or path_key}_{calc_slug}``.
    - neither: the current working directory.
    """
    safe_path_key = _validate_path_segment(path_key, "path_key")
    safe_stem = (
        _validate_path_segment(output_stem, "output_stem")
        if output_stem is not None
        else None
    )
    safe_slug = (
        _validate_path_segment(calc_slug, "calc_slug")
        if calc_slug is not None
        else None
    )
    if output_dir is not None:
        candidate = Path(output_dir).expanduser().resolve()
        if candidate.name.endswith(_ROOT_SUFFIXES):
            return candidate.parent
        return candidate
    if output_root is not None or safe_stem is not None:
        base = (
            Path(output_root).expanduser().resolve()
            if output_root is not None
            else (Path.cwd() / "scgo_runs").resolve()
        )
        stem = safe_stem if safe_stem is not None else safe_path_key
        slug = (
            safe_slug
            if safe_slug is not None
            else _validate_path_segment(
                calculator_slug_from_go_params(None), "calc_slug"
            )
        )
        return _resolve_child_under(base, f"{stem}_{slug}", "campaign_root")
    return Path.cwd().resolve()


def resolve_ts_campaign_paths(
    output_dir: str | Path | None,
    path_key_formula: str,
    *,
    searches_dir: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    """Return ``(campaign_root, minima_dir, ts_results_root)`` for TS search.

    ``path_key_formula`` is the component-aware path key used for sibling
    ``{key}_searches`` and ``{key}_ts_results`` directory names
    (nanoparticle, adsorbate fragments, and surface name; slab chemical
    symbols are never included).
    """
    explicit_searches = (
        Path(searches_dir).expanduser().resolve() if searches_dir is not None else None
    )
    if explicit_searches is not None:
        if output_dir is not None:
            campaign_root = resolve_campaign_root_from_args(
                output_dir, path_key=path_key_formula
            )
        else:
            _validate_path_segment(path_key_formula, "path_key")
            campaign_root = explicit_searches.parent
        minima_dir = explicit_searches
    else:
        campaign_root = resolve_campaign_root_from_args(
            output_dir, path_key=path_key_formula
        )
        candidate = (
            Path(output_dir).expanduser().resolve() if output_dir is not None else None
        )
        if candidate is not None and candidate.name.endswith("_searches"):
            minima_dir = candidate
        else:
            minima_dir = formula_searches_dir(campaign_root, path_key_formula)

    ts_results_root = formula_ts_results_dir(campaign_root, path_key_formula)
    return campaign_root, minima_dir, ts_results_root


def resolve_go_searches_dir(
    output_dir: str | Path | None,
    formula: str,
) -> Path:
    """Return the GO ``{path_key}_searches/`` directory for ``run_go``.

    Follows the single campaign-root model shared by every runner:

    - ``output_dir`` omitted: ``{cwd}/{path_key}_searches``.
    - ``output_dir`` ending in ``_searches``: used directly as the searches dir.
    - ``output_dir`` ending in ``_ts_results``: uses sibling ``{parent}/{path_key}_searches``.
    - Any other ``output_dir``: treated as the campaign root, returning
      ``{output_dir}/{path_key}_searches``.
    """
    _validate_path_segment(formula, "formula")
    if output_dir is None:
        return formula_searches_dir(Path.cwd().resolve(), formula)
    candidate = Path(output_dir).expanduser().resolve()
    if candidate.name.endswith("_searches"):
        return candidate
    if candidate.name.endswith("_ts_results"):
        return formula_searches_dir(candidate.parent, formula)
    return formula_searches_dir(candidate, formula)


def resolve_run_path_key(
    composition: list[str],
    *,
    system_type: Any | None = None,
    adsorbate_definition: Any | None = None,
    surface_config: Any | None = None,
    params: dict[str, Any] | None = None,
) -> str:
    """Resolve component-aware path key for searches / TS / campaign dirs."""
    from scgo.surface.config import SurfaceSystemConfig
    from scgo.system_types import (
        extract_adsorbate_definition_from_params,
        get_system_policy,
    )
    from scgo.utils.helpers import get_system_path_key

    resolved_system_type = system_type
    if resolved_system_type is None and params is not None:
        raw_st = params.get("system_type")
        if raw_st is not None:
            resolved_system_type = get_system_policy(raw_st).system_type

    ads_def = adsorbate_definition
    if ads_def is None and params is not None:
        ads_def = extract_adsorbate_definition_from_params(params)
    sc = surface_config
    if sc is None and params is not None:
        raw_sc = params.get("surface_config")
        if isinstance(raw_sc, SurfaceSystemConfig):
            sc = raw_sc
    if sc is not None and resolved_system_type is None:
        raise SCGOValidationError(
            "surface_config was provided without system_type; pass system_type "
            "explicitly or include it in params."
        )
    surface_name = (
        sc.name
        if (
            resolved_system_type is not None
            and sc is not None
            and get_system_policy(resolved_system_type).uses_surface
        )
        else None
    )
    return get_system_path_key(
        composition,
        adsorbate_definition=ads_def,
        surface_name=surface_name,
    )
