"""Shared test constants and configurations.

This module centralizes test configuration values to avoid duplication
across test files and make it easier to adjust test parameters globally.
"""

import os

# Random seed configurations for reproducibility testing
REPRODUCIBILITY_SEEDS = [42, 123, 456, 789, 1001, 2022, 3033, 4044, 5055, 6066]

# Strict floating-point tolerances for deterministic reproducibility assertions
REPRODUCIBILITY_RTOL = 1e-10
REPRODUCIBILITY_ATOL = 1e-12

# Cluster size configurations
SMALL_SIZES = [4]
MEDIUM_SIZES = [15]
LARGE_SIZES = [40]

# Composition configurations
MIXED_COMPOSITIONS = {
    "PtAu": lambda n: ["Pt", "Au"] * (n // 2) + ["Pt"] * (n % 2),
    "PtPd": lambda n: ["Pt", "Pd"] * (n // 2) + ["Pt"] * (n % 2),
    "AuPdPt": lambda n: (["Au", "Pd", "Pt"] * ((n // 3) + 1))[:n],
}

# Initialization modes
INITIALIZATION_MODES = ["random_spherical", "seed+growth", "template", "smart"]

# Batch testing configurations
BATCH_TEST_SAMPLES = int(os.environ.get("SCGO_BATCH_TEST_SAMPLES", "25"))
BATCH_TEST_SAMPLES_SLOW = 15  # For slow batch tests
UNIQUENESS_THRESHOLD = 0.8  # Minimum uniqueness ratio (80%)

# Diversity testing thresholds
DIVERSITY_THRESHOLD_MIN = 0.6  # Minimum diversity threshold
DIVERSITY_THRESHOLD_DEFAULT = 0.7  # Default diversity threshold
DIVERSITY_TEST_SAMPLES_MEDIUM = 15
DIVERSITY_TEST_SAMPLES_LARGE = 20

# RNG seed range for random sampling
RNG_SEED_RANGE = (0, 100000)

# Geometry parameters (pinned literals guarded against production drift in
# tests/param_presets/test_param_presets.py).
MIN_DISTANCE_FACTOR_DEFAULT = 0.4
BLMIN_RATIO_DEFAULT = 0.7

# EMT reference physics (shared across physics assertion helpers)
EMT_PT2_BOND_ANG = 2.26
EMT_H2_BARRIER_EV = (2.0, 5.0)
# Nearest-neighbour distance band as a fraction of the sum of covalent radii
# (EMT Pt3 relaxed NN scaled ratio is ~1.20).
NN_DISTANCE_BAND = (0.9, 1.25)

# Per-atom force tolerance a converged TS must satisfy. Pin the literal so a
# production loosen of ``TS_NEB_FMAX`` fails loudly (see drift test in
# tests/param_presets/test_param_presets.py). Matches DEFAULT_FMAX_THRESHOLD
# (0.05 eV/A) so converged saddles eliminate spurious perpendicular negative modes.
TS_FMAX_CONVERGED = 0.05
ADSORPTION_HEIGHT_TOLERANCE_ANG = 0.1
PT_O_DISTANCE_ANG = (1.8, 2.4)
# EMT barrier band for Pt4 tetrahedron <-> planar isomerization (eV).
PT4_EMT_BARRIER_EV = (0.5, 3.0)
# Generic MLIP barrier bands (eV). Not EMT accuracy references: they enforce
# physical saddle bounds (strictly positive >= 5 meV matching
# ``test_ts_all_system_types.py``, upper ceiling matching
# ``neb_max_spurious_barrier``). Gas and adsorbate regimes cap at 8.0 eV;
# covalent bare-surface and supported-cluster rearrangements cap at 12.0 eV.
MLIP_BARRIER_EV = (0.005, 8.0)
MLIP_SURFACE_REARRANGEMENT_BARRIER_EV = (0.005, 12.0)


TEST_VACUUM_GAS = 5.0
TEST_VACUUM_SLAB = 6.0
PT2_DIMER_POSITIONS = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]
PT3_TRIANGLE_POSITIONS = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]]
