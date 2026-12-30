"""Shared helper for batch site-type tallies."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from threading import Lock
from typing import Any


def record_site_type(
    counts: dict[str, int] | None,
    site_type: object,
    lock: Lock | None = None,
) -> None:
    """Increment ``counts[site_type]`` for any non-empty string site label."""
    if counts is None or not isinstance(site_type, str) or not site_type:
        return
    with lock if lock is not None else nullcontext():
        counts[site_type] = counts.get(site_type, 0) + 1


def record_site_types(
    counts: dict[str, int] | None,
    site_types: Iterable[object] | None,
    lock: Lock | None = None,
) -> None:
    """Tally every non-empty string site label in ``site_types`` into ``counts``."""
    if counts is None or site_types is None:
        return
    with lock if lock is not None else nullcontext():
        for st in site_types:
            if isinstance(st, str) and st:
                counts[st] = counts.get(st, 0) + 1


def record_atoms_site_types(
    counts: dict[str, int] | None,
    atoms: Any,
    lock: Lock | None = None,
) -> None:
    """Tally all placed fragment site types recorded on ``atoms``."""
    if counts is None or atoms is None:
        return
    from scgo.metadata.atoms import get_tag

    raw_list = get_tag(atoms, "adsorbate_site_types_json")
    if isinstance(raw_list, (list, tuple)) and raw_list:
        record_site_types(counts, raw_list, lock=lock)
    else:
        record_site_type(counts, get_tag(atoms, "adsorbate_site_type"), lock=lock)


def stamp_site_metadata(
    atoms: Any,
    *,
    site_type: str | None = None,
    site_types: Iterable[str] | None = None,
    placement_metadata: dict[str, str] | None = None,
) -> None:
    """Stamp adsorbate placement site-type metadata onto ``atoms`` (and optional dict)."""
    from scgo.metadata.atoms import pop_tags, set_tags

    types_list = [str(s) for s in site_types] if site_types else []
    primary = site_type or (types_list[-1] if types_list else None)
    if primary is None:
        return
    tag_updates: dict[str, Any] = {"adsorbate_site_type": primary}
    if types_list:
        tag_updates["adsorbate_site_types_json"] = types_list
    else:
        pop_tags(atoms, "adsorbate_site_types_json")
    set_tags(atoms, **tag_updates)
    if placement_metadata is not None:
        placement_metadata["site_type"] = primary
        if types_list:
            placement_metadata["site_types"] = ",".join(types_list)
        else:
            placement_metadata.pop("site_types", None)
