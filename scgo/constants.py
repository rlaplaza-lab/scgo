"""Constants used across SCGO."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any


def is_auto_sentinel(value: Any, *, include_none: bool = False) -> bool:
    """Return True when ``value`` is the ``'auto'`` string sentinel (or ``None`` if requested)."""
    if value is None:
        return bool(include_none)
    return isinstance(value, str) and value.strip().lower() == "auto"


def normalize_calculator_name(name: object) -> str:
    """Normalize a calculator family name to stripped uppercase."""
    return str(name).strip().upper()


def get_composition_counts(composition: Sequence[str]) -> Counter[str]:
    """Return element counts for a composition."""
    return Counter(composition)


PENALTY_ENERGY: float = 1.0e6
"""Penalty energy (eV) for failed optimizations."""


def is_penalty_energy(energy: float) -> bool:
    """Return True when *energy* is non-finite or at the penalty-energy sentinel scale."""
    return not math.isfinite(energy) or energy >= 0.5 * PENALTY_ENERGY


MIN_ATOMIC_DISTANCE_WARNING: float = 0.5
"""Minimum atomic distance (Å) for warnings."""

CLOSE_CONTACT_RADIUS_SCALE: float = 0.5
"""Default covalent-radii sum scale for close-contact warning checks."""

DEFAULT_CLUSTER_INIT_VACUUM_A: float = 8.0
"""Default vacuum padding (Å) around gas/cluster-adsorbate initialization cells."""

DEFAULT_FREQ_REF_MASS_AMU: float = 20.0
"""Reference atomic mass (amu) anchoring mass-scaled imaginary-frequency cutoffs."""

DEFAULT_MIN_SADDLE_PROMINENCE_EV: float = 0.05
"""Default minimum NEB interior saddle prominence above endpoints (eV)."""

MAX_SPURIOUS_NEB_BARRIER_EV: float = 8.0
"""Default upper bound on plausible gas-phase NEB barrier heights (eV)."""

MAX_SPURIOUS_SURFACE_NEB_BARRIER_EV: float = 12.0
"""Default upper bound on plausible surface NEB barrier heights (eV)."""

DEFAULT_MAX_HIERARCHICAL_ATTEMPTS: int = 200
"""Default placement attempt cap for hierarchical cluster+adsorbate initialization."""

DEFAULT_SLAB_RATTLE_STRENGTH_A: float = 0.35
"""Reference slab rattle amplitude (Å at Pt bond scale) for bare surface initialization."""

DEFAULT_SLAB_ADSORBATE_RATTLE_STRENGTH_A: float = 0.25
"""Reference slab rattle amplitude (Å at Pt bond scale) for surface+adsorbate initialization."""

DEFAULT_VDW_STACKING_SCALE: float = 1.25
"""Default Alvarez vdW sum scale for layered-substrate physisorption stacking cutoffs."""

AUTO_ENERGY_TOL_MIN_EV: float = 0.015
"""Lower clamp (eV) for ``energy_tolerance='auto'``."""

AUTO_ENERGY_TOL_MAX_EV: float = 0.12
"""Upper clamp (eV) for ``energy_tolerance='auto'``."""

AUTO_ENERGY_TOL_BASE_EV: float = 0.012
"""Baseline residual energy offset (eV) for ``energy_tolerance='auto'``."""

AUTO_ENERGY_TOL_FMAX_COEFF: float = 0.40
"""Quadratic ``N_mobile * fmax**2`` coefficient for ``energy_tolerance='auto'``."""

DEFAULT_COMPARATOR_TOL: float = 0.05
"""Cumulative structure-comparator difference tolerance (normalized, unitless)."""

DEFAULT_REFERENCE_BOND_DIAMETER_A: float = 2.72
"""Reference covalent bond diameter (Å, ``2 * r_cov(Pt)``) anchoring relative distance gates."""

DEFAULT_PAIR_COR_MAX: float = 0.7
"""Reference max single interatomic-distance difference (Å) at Pt bond scale."""

DEFAULT_PAIR_COR_BOND_FRACTION: float = (
    DEFAULT_PAIR_COR_MAX / DEFAULT_REFERENCE_BOND_DIAMETER_A
)
"""Dimensionless ``pair_cor_max / d_cov`` ratio (~0.257) for general GO uniqueness."""

DEFAULT_TS_PAIR_COR_BOND_FRACTION: float = 0.1 / DEFAULT_REFERENCE_BOND_DIAMETER_A
"""Dimensionless ``pair_cor_max / d_cov`` ratio (~0.0368) for TS near-dupe gating."""

DEFAULT_CROSS_WEIGHT: float = 1.0
"""Default weight on cross-block distance terms in block-aware uniqueness."""

DEFAULT_SUPPORTED_SLAB_WEIGHT: float = 0.2
"""Default mobile-slab weight for supported-deposit (``surface_cluster*``) types.

Relaxed support layers barely move relative to globally optimized deposits, so
their near-constant distances must not dominate deposit/adsorbate uniqueness.
Set ``comparator_component_weights={"mobile_slab": 0.0}`` to exclude them.
"""

SUPPORTED_CLUSTER_PAIR_COR_MAX: float = 0.45
"""Reference max-distance gate (Å) for supported-deposit (``surface_cluster*``) types."""

SUPPORTED_CLUSTER_PAIR_COR_BOND_FRACTION: float = (
    SUPPORTED_CLUSTER_PAIR_COR_MAX / DEFAULT_REFERENCE_BOND_DIAMETER_A
)
"""Dimensionless ``pair_cor_max / d_cov`` ratio (~0.165) for supported-deposit uniqueness."""

DEFAULT_FMAX_THRESHOLD: float = 0.05
"""Default local-relaxation / Hessian-validation force threshold (eV/Å)."""

MIN_FMAX_FLOOR_EV_A: float = 1e-4
"""Lower clamp (eV/Å) on ``fmax`` when scaling auto tolerances and step budgets."""

DEFAULT_IMAG_FREQ_THRESHOLD: float = 50.0
"""Default imaginary-frequency magnitude cutoff for Hessian validation (cm^-1)."""

DEFAULT_NEB_TANGENT_METHOD: str = "improvedtangent"
"""ASE :class:`ase.mep.neb.NEB` tangent method used by default.

Prefer ``improvedtangent`` over ``aseneb``: ASE's current default (MR !3952)
avoids image clustering around the saddle that ``aseneb`` often produces.
Pass ``method=`` / ``neb_tangent_method=`` explicitly whenever constructing
an ASE ``NEB`` so newer ASE versions do not warn about the old default.
"""

VALID_NEB_TANGENT_METHODS: frozenset[str] = frozenset(
    {"aseneb", "eb", "improvedtangent", "spline", "string"}
)
"""Valid ASE NEB tangent methods accepted by ``neb_tangent_method``."""

DEFAULT_NEB_SPRING_CONSTANT: float = 0.1
"""Default NEB elastic spring constant (eV/Å²) when not auto-scaled."""

DEFAULT_NEB_SURFACE_MAX_LATTICE_SHIFT: int = 1
"""Default periodic in-plane lattice shift radius (±cells) for surface NEB alignment."""

NEB_RIGID_FRAGMENT_TOLERANCE_A: float = 0.05
"""Endpoint distance agreement (Å) for treating an adsorbate fragment as rigid.

Used by rigid-pose interpolation and FixBondLengths restore. Distinct from the
diagnostic :data:`DEFAULT_NEB_INTERPOLATION_BOND_TOLERANCE_A` (0.5 Å), which
only warns when interior images stretch frozen bonds.
"""

DEFAULT_NEB_INTERPOLATION_BOND_TOLERANCE_A: float = 0.5
"""Diagnostic tolerance (Å) for warning when interpolated NEB images stretch frozen bonds."""

DEFAULT_BINDING_PENETRATION_TOLERANCE_A: float = 0.1
"""Default normal-axis tolerance (Å) for adsorbate/deposit slab penetration checks."""

DEFAULT_ADSORBATE_MOVE_SCALE: float = 0.6
"""Default mutation displacement scale factor for adsorbate-bearing systems."""

HESSIAN_MAX_MOBILE: int = 12
"""Default max mobile atoms for finite-difference TS Hessian verification."""

DEFAULT_FD_HESSIAN_DELTA_A: float = 0.002
"""Default central finite-difference displacement (Å) for Hessian evaluation."""

SIMPLE_CUBIC_PACKING_FRACTION: float = 0.52
"""Simple-cubic hard-sphere packing fraction used for cluster volume estimates."""

DEFAULT_ENERGY_GAP_SURFACE_EV: float = 4.0
"""Default pair-selection energy-gap threshold (eV) for bare surface slab searches."""

DEFAULT_ENERGY_GAP_ADSORBATE_EV: float = 0.75
"""Default pair-selection energy-gap threshold (eV) for adsorbate-bearing systems."""

DEFAULT_ENERGY_GAP_CLUSTER_EV: float = 2.0
"""Default pair-selection energy-gap threshold (eV) for bare cluster searches."""

DEFAULT_MIN_TS_MODE_TANGENT_OVERLAP: float = 0.25
"""Minimum |<v_0, tau>| overlap for first-order saddle verification when tangent overlap is available."""

SURFACE_GA_MIN_LOCAL_RELAX_STEPS: int = 400
"""Minimum local-relaxation steps for GA with ``surface_config`` (slab adsorption)."""

DEFAULT_LOCAL_RELAX_STEPS: int = 250
"""Fallback local-relaxation step cap when explicit steps are omitted."""

DEFAULT_SYMMETRY_TOL: float = 1e-3
"""Default Cartesian/character point-group symmetry tolerance."""

DEFAULT_SYMMETRY_RMSD_MAX: float = 0.05
"""Default max symmetrization RMSD (Å) for symmetry-constrained moves."""

ORBIT_OFF_DIAG_MIN_A: float = 0.25
"""Minimum Cartesian floor (Å) before point-group projection treats an orbit as off-manifold."""


def orbit_off_manifold_threshold(tol: float) -> float:
    """Return the off-manifold distance cutoff (Å) for a given symmetry tolerance."""
    return max(10.0 * float(tol), ORBIT_OFF_DIAG_MIN_A)


DEFAULT_UNIFIED_CACHE_MAX_SIZE: int = 4096
"""Default maximum entry count for :class:`scgo.utils.cache.UnifiedCache`."""

DEFAULT_GA_MUTATION_PROBABILITY: float = 0.4
"""Default GA per-offspring mutation probability."""

DEFAULT_GA_OFFSPRING_FRACTION: float = 0.5
"""Default GA offspring count as a fraction of population size."""

DEFAULT_GA_STAGNATION_TRIGGER: int = 4
"""Default GA stagnant generations before ramping mutation rate."""

DEFAULT_GA_STAGNATION_FULL_TRIGGER: int = 8
"""Default GA stagnant generations before full burst mutation rate."""

DEFAULT_GA_AGGRESSIVE_BURST_MULTIPLIER: float = 1.8
"""Default GA mutation-rate multiplier under stagnation burst."""

DEFAULT_GA_MAX_MUTATION_PROBABILITY: float = 0.65
"""Default upper cap on adaptive GA mutation probability."""

DEFAULT_GA_FREEZE_CORE_MIN_MUTATION_PROB: float = DEFAULT_GA_MAX_MUTATION_PROBABILITY
"""Minimum GA mutation probability for ``freeze_core_geometry=True`` runs (aligned with cap)."""

DEFAULT_GA_REPOS_MIN_MUTATION_PROB: float = 0.55
"""Minimum GA mutation probability for ``go_target_mode='adsorbate_repositioning'`` runs."""

DEFAULT_GA_EARLY_STOPPING_NITER: int = 10
"""Default GA stagnant-generation patience for early stopping."""

DEFAULT_BH_MOVE_FRACTION: float = 0.3
"""Default fraction of mobile atoms perturbed per Basin Hopping step."""

DEFAULT_DIVERSITY_MAX_REFERENCES: int = 100
"""Default reference-pool cap for diversity-aware scoring."""

DEFAULT_DIVERSITY_UPDATE_INTERVAL: int = 5
"""Default generation/step interval between diversity pool refreshes."""

DEFAULT_UMA_MODEL: str = "uma-s-1p2p1"
"""Default fairchem UMA checkpoint (``calculator_kwargs['model_name']``)."""

DEFAULT_UMA_TASK: str = "oc25"
"""Default UMA task. OC25 labels already include RPBE+D3."""

DEFAULT_UPET_MODEL: str = "pet-mad-s"
"""Default UPET model identifier (``calculator_kwargs['model_name']``)."""

DEFAULT_UPET_VERSION: str = "1.6.0"
"""Default UPET checkpoint version."""
