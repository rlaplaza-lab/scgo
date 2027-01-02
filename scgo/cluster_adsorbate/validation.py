"""Structure validation for core + adsorbate (connectivity and clashes)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import Atoms
from scipy.sparse.csgraph import connected_components

from scgo.cluster_adsorbate.helpers import resolve_adsorbate_slice_layout
from scgo.exceptions import SCGOValidationError
from scgo.initialization.atomic_radii import covalent_radii_array
from scgo.initialization.initialization_config import CONNECTIVITY_FACTOR
from scgo.system_types.connectivity_factor import (
    ConnectivityFactorInput,
    NormalizedConnectivityFactor,
    bond_threshold_cross_matrix,
    normalize_connectivity_factor,
)
from scgo.utils.geometry_math import pairwise_distances


def validate_adsorbate_fragment_integrity(
    atoms: Atoms,
    *,
    n_slab: int,
    n_core_mobile: int,
    adsorbate_fragment_lengths: Sequence[int],
    connectivity_factor: ConnectivityFactorInput
    | NormalizedConnectivityFactor = CONNECTIVITY_FACTOR,
    use_mic: bool = False,
    forbid_inter_fragment_bonds: bool = True,
    pbc: np.ndarray | None = None,
    precomputed_distances: np.ndarray | None = None,
    precomputed_bond_thresholds: np.ndarray | None = None,
) -> tuple[bool, str]:
    """Validate that adsorbate fragments preserve their chemical identities.

    Enforces two-way integrity:

    1. Each fragment remains internally connected (no dissociation).
    2. No new bonds form between atoms that belong to different fragments
       (when ``forbid_inter_fragment_bonds`` is True; skipped in gas-phase
       adsorbate-only clusters where fragments must bind to each other).
    """
    if not adsorbate_fragment_lengths:
        return True, ""

    try:
        ads_start, parsed_lengths = resolve_adsorbate_slice_layout(
            len(atoms),
            n_slab=n_slab,
            n_core=n_core_mobile,
            raw_fragment_lengths=adsorbate_fragment_lengths,
        )
    except SCGOValidationError as exc:
        return False, str(exc)

    ads_mobile_len = sum(parsed_lengths)
    ads_positions = atoms.get_positions()[ads_start : ads_start + ads_mobile_len]
    if precomputed_distances is not None:
        full_ads_dist = np.asarray(precomputed_distances, dtype=float)
    elif ads_mobile_len >= 2:
        eff_pbc = atoms.pbc if pbc is None else pbc
        full_ads_dist = pairwise_distances(
            ads_positions, cell=atoms.cell, pbc=eff_pbc, use_mic=use_mic
        )
    else:
        full_ads_dist = np.zeros((ads_mobile_len, ads_mobile_len), dtype=float)
    if precomputed_bond_thresholds is not None:
        full_ads_thresh = np.asarray(precomputed_bond_thresholds, dtype=float)
    elif ads_mobile_len >= 2:
        all_symbols = atoms.get_chemical_symbols()
        ads_symbols = all_symbols[ads_start : ads_start + ads_mobile_len]
        cf = normalize_connectivity_factor(connectivity_factor)
        ads_radii = covalent_radii_array(ads_symbols)
        full_ads_thresh = bond_threshold_cross_matrix(
            ads_radii, ads_symbols, ads_radii, ads_symbols, cf
        )
    else:
        full_ads_thresh = np.zeros((ads_mobile_len, ads_mobile_len), dtype=float)

    frag_slices: list[tuple[int, int]] = []
    offset = 0
    for frag_idx, frag_len in enumerate(parsed_lengths):
        start_loc = offset
        stop_loc = offset + frag_len
        frag_slices.append((start_loc, stop_loc))
        offset = stop_loc
        if frag_len <= 1:
            continue
        sub_d = full_ads_dist[start_loc:stop_loc, start_loc:stop_loc]
        sub_t = full_ads_thresh[start_loc:stop_loc, start_loc:stop_loc]
        n_components, _ = connected_components(
            sub_d <= sub_t, directed=False, return_labels=True
        )
        if int(n_components) > 1:
            return (
                False,
                "Adsorbate fragment integrity check failed: "
                f"fragment {frag_idx} (size={frag_len}) split into {n_components} "
                "components.",
            )

    if not forbid_inter_fragment_bonds or len(frag_slices) < 2:
        return True, ""

    for i, (si, ei) in enumerate(frag_slices):
        for j in range(i + 1, len(frag_slices)):
            sj, ej = frag_slices[j]
            sub_d = full_ads_dist[si:ei, sj:ej]
            sub_t = full_ads_thresh[si:ei, sj:ej]
            violations = np.argwhere(sub_d <= sub_t)
            if violations.size == 0:
                continue
            local_i, local_j = (int(x) for x in violations[0])
            idx_i, idx_j = ads_start + si + local_i, ads_start + sj + local_j
            threshold = float(sub_t[local_i, local_j])
            return (
                False,
                "Adsorbate fragment integrity check failed: "
                f"fragment {i} bonded to fragment {j} "
                f"(atoms {idx_i}-{idx_j}, "
                f"distance={float(sub_d[local_i, local_j]):.3f} Å, "
                f"threshold={threshold:.3f} Å).",
            )

    return True, ""
