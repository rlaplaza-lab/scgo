"""Parallel NEB batch runner that batches GPU force evaluations."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from ase.optimize import FIRE

from scgo.calculators import torchsim_helpers as _tsh
from scgo.constants import DEFAULT_FMAX_THRESHOLD
from scgo.exceptions import SCGOValidationError
from scgo.ts_search.force_batch import forces_from_torchsim_batch
from scgo.utils.cuda import is_cuda_oom_error
from scgo.utils.logging import get_logger, log_debug_v, log_info_v
from scgo.utils.phase_logging import log_neb_search_summaries
from scgo.utils.run_helpers import cleanup_torch_cuda
from scgo.utils.ts_runner_kwargs import NebRunConfig

from .neb_endpoints import apply_endpoint_constraints_to_band, prepare_neb_endpoints
from .neb_surface import (
    K_UPDATE_EVERY,
    ensure_symmetry_copy_energy,
    refresh_surface_neb_springs,
)
from .transition_state import (
    TorchSimNEB,
    _detach_calc,
    _finalize_neb_result,
    _image_has_cached_forces,
    _image_potential_energy,
    attach_singlepoint_from_relax_output,
    evaluate_neb_image_energies,
    interpolate_path,
    make_ts_result_from_config,
    neb_max_atom_force,
    neb_stage2_step_budget,
    neb_uses_two_stage_climb,
    record_pair_result,
    resume_completed_pair,
    save_neb_result,
    validate_initial_neb_energy_profile,
    validate_initial_neb_path,
)

if TYPE_CHECKING:
    from scgo.calculators.torchsim_helpers import TorchSimBatchRelaxer

_MISSING_PAIR_RESULT = "Parallel NEB produced a missing pair result"

logger = get_logger(__name__)


def normalize_parallel_neb_band_cap(parallel_neb_max_bands: int | None) -> int | None:
    """Return a positive int band cap, or ``None`` when disabled."""
    if parallel_neb_max_bands is not None and int(parallel_neb_max_bands) > 0:
        return int(parallel_neb_max_bands)
    return None


def _neb_image_dedup_key(atoms: Atoms) -> tuple:
    """Hashable key for deduplicating NEB images across bands.

    Positions alone are not enough: surface bands enable ``neb_surface_cell_remap``
    and ``neb_surface_lattice_rotation``, which legitimately produce identical
    Cartesian positions in *different* cells. Cell and PBC are part of the key so
    such images never collide and receive a neighbor's energy/forces.
    """
    return (
        tuple(atoms.get_chemical_symbols()),
        tuple(np.round(atoms.get_positions().ravel(), 6)),
        tuple(np.round(np.asarray(atoms.get_cell()).ravel(), 6)),
        tuple(bool(p) for p in atoms.get_pbc()),
    )


def _band_atom_cost(neb: TorchSimNEB) -> int:
    """Atoms in one fused force batch for this band (``n_images * n_atoms``)."""
    images = neb.images
    if not images:
        return 0
    return len(images) * len(images[0])


def chunk_band_indices_by_atom_budget(
    indices: list[int],
    costs: list[int],
    max_batch_atoms: int | None,
) -> list[list[int]]:
    """Greedily bin ``indices`` so each chunk's summed atom cost fits the budget.

    ``costs`` is indexed by band index (parallel to ``neb_instances``). Input
    order is preserved, so chunking is deterministic. A single band exceeding the
    budget still gets its own chunk (never dropped). ``max_batch_atoms`` of
    ``None`` or ``<= 0`` disables budgeting and returns one chunk.
    """
    if not indices:
        return []
    if max_batch_atoms is None or int(max_batch_atoms) <= 0:
        return [list(indices)]
    budget = int(max_batch_atoms)
    chunks: list[list[int]] = []
    current: list[int] = []
    current_atoms = 0
    for idx in indices:
        cost = int(costs[idx])
        if current and current_atoms + cost > budget:
            chunks.append(current)
            current = []
            current_atoms = 0
        current.append(idx)
        current_atoms += cost
    if current:
        chunks.append(current)
    return chunks


def _apply_band_cap(chunks: list[list[int]], band_cap: int | None) -> list[list[int]]:
    """Further split atom-budget chunks so none exceeds *band_cap* bands."""
    if band_cap is None:
        return chunks
    capped: list[list[int]] = []
    for chunk in chunks:
        capped.extend(chunk[k : k + band_cap] for k in range(0, len(chunk), band_cap))
    return capped


def _oom_half_budget_sub_chunks(
    chunk: list[int],
    band_costs: list[int],
    exc: BaseException,
    *,
    label: str,
) -> list[list[int]]:
    """Log CUDA OOM, free GPU memory, and re-bin ``chunk`` at half its atom cost."""
    logger.warning(
        "%s hit CUDA OOM for %d band(s) (%s); retrying once at half the chunk atom cost",
        label,
        len(chunk),
        exc,
    )
    cleanup_torch_cuda(logger=logger)
    chunk_atoms = sum(band_costs[i] for i in chunk)
    retry_budget = max(1, chunk_atoms // 2)
    return chunk_band_indices_by_atom_budget(chunk, band_costs, retry_budget)


def _stage1_band_climb_eligible(summary: dict[str, Any]) -> bool:
    """True when stage-1 should climb: steps>0 and ``failed`` is explicitly False."""
    if int(summary.get("steps_taken") or 0) <= 0:
        return False
    return not bool(summary.get("failed", True))


def _evaluate_bands_in_chunks(
    bands: list[list[Atoms]],
    relaxer: Any,
    *,
    atom_budget: int | None,
    band_cap: int | None,
) -> list[list[float]]:
    """Batched single-point energies per band, chunked to fit GPU memory.

    ``bands`` is a list of image lists (one per band). Returns per-band energy
    lists in the same order as the input. Each fused
    :func:`evaluate_neb_image_energies` call is bounded by ``atom_budget`` (the
    summed ``n_images * n_atoms`` cost) and ``band_cap`` (max bands per batch),
    mirroring the chunking used for the optimization pass. On CUDA OOM a chunk is
    re-binned at half its atom cost and retried once (``cleanup_torch_cuda`` runs
    between attempts).

    This replaces a single ``evaluate_neb_image_energies(all_images)`` over every
    image of every band, which bypassed the atom budget and OOM recovery and
    could silently OOM the whole pre-screen for large ``setup_pairs`` lists.
    """
    if not bands:
        return []
    band_costs = [len(imgs) * len(imgs[0]) if imgs else 0 for imgs in bands]

    def _chunk(indices: list[int], budget: int | None) -> list[list[int]]:
        chunks = chunk_band_indices_by_atom_budget(indices, band_costs, budget)
        return _apply_band_cap(chunks, band_cap)

    results: list[list[float] | None] = [None] * len(bands)

    def _run_chunk(chunk: list[int]) -> None:
        chunk_images = [img for band_i in chunk for img in bands[band_i]]
        energies = evaluate_neb_image_energies(chunk_images, relaxer)
        offset = 0
        for band_i in chunk:
            n = len(bands[band_i])
            results[band_i] = [float(e) for e in energies[offset : offset + n]]
            offset += n

    for chunk in _chunk(list(range(len(bands))), atom_budget):
        try:
            _run_chunk(chunk)
        except (RuntimeError, MemoryError) as exc:
            if not is_cuda_oom_error(exc):
                raise
            for sub_chunk in _oom_half_budget_sub_chunks(
                chunk, band_costs, exc, label="Pre-screen energy eval"
            ):
                _run_chunk(sub_chunk)

    if not all(r is not None for r in results):
        missing = [i for i, r in enumerate(results) if r is None]
        raise SCGOValidationError(
            f"Parallel NEB returned incomplete results; missing bands: {missing}"
        )
    return results  # type: ignore[return-value]


class ParallelNEBBatch:
    """Coordinate multiple TorchSimNEB instances and run batched evaluations."""

    def __init__(
        self,
        neb_instances: list[TorchSimNEB],
        relaxer: TorchSimBatchRelaxer,
        max_total_steps: int = 1000,
        optimizer: type = FIRE,
    ):
        """Initialize with NEBs, relaxer, max steps, and ASE optimizer (default FIRE)."""
        self.neb_instances = neb_instances
        self.relaxer = relaxer
        self.max_total_steps = max_total_steps
        self.optimizer_cls = optimizer

        self.active_nebs = list(range(len(neb_instances)))
        self.converged_nebs: dict[int, bool] = {}
        self.failed_nebs: dict[int, str] = {}
        self.step_count = 0

        # The batch runner owns ``force_calls`` for these bands (B2): it counts
        # one call per batched relax_batch a band participates in, so the bands
        # must not also self-count inside ``TorchSimNEB.get_forces``.
        for neb in neb_instances:
            if hasattr(neb, "_force_calls_counted_externally"):
                neb._force_calls_counted_externally = True

        # Per-NEB optimizer instances (created lazily). Uses ASE optimizers
        # (default: FIRE) so stepping respects NEB forces / spring terms.
        self._optimizers: dict[int, Any] = {}

    def _step_optimizer(self, neb_idx: int) -> None:
        """Advance one band's optimizer using the just-computed batched forces.

        ``optimizer.step()`` is called with no arguments: the ASE
        ``Dynamics.step()`` API takes none, and ``FIRE.step`` keeps ``f=None``
        only for backwards compatibility. Called that way ``FIRE.step()`` falls
        back to ``optimizable.get_gradient().reshape(-1, 3)``, and
        ``NEBOptimizable.get_gradient`` is ``neb.get_forces().ravel()`` (NEB
        forces are already the descent direction, no sign flip), so the value is
        identical to the forces this batch just computed (checked against ASE
        3.26).

        Crucially this does *not* cost an extra TorchSim call: every image still
        carries the SinglePoint results attached moments ago, so
        ``TorchSimNEB.get_forces`` takes its cached-forces fast path instead of
        dispatching an unbatched per-band ``relax_batch``.
        """
        optimizer = self._optimizers.get(neb_idx)
        if optimizer is None:
            optimizer = self.optimizer_cls(
                self.neb_instances[neb_idx], logfile=None, trajectory=None
            )
            self._optimizers[neb_idx] = optimizer
        optimizer.step()

    def _refresh_active_surface_springs(self) -> None:
        """Recompute surface springs from the energies just evaluated."""
        for neb_idx in self.active_nebs:
            neb = self.neb_instances[neb_idx]
            k_min = getattr(neb, "_scgo_k_min", None)
            if not isinstance(k_min, (int, float)):
                continue
            refresh_surface_neb_springs(neb, k_min=float(k_min))

    def run_optimization(
        self,
        fmax: float = DEFAULT_FMAX_THRESHOLD,
        max_steps: int = 500,
        max_steps_per_band: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Optimize NEBs using batched evaluations; return per-NEB summaries.

        ``max_steps_per_band`` is one cap per band. The loop runs to the
        longest cap; a band that reaches its own cap stops without failing.

        Raises:
            RuntimeError: (or ``torch.cuda.OutOfMemoryError``) when a batched
                force evaluation runs out of GPU memory. CUDA OOM is *not*
                converted into per-band error dicts: the caller
                (``run_parallel_neb_search``) re-bins the chunk at half its
                own atom cost and retries. Non-OOM ``RuntimeError``/``ValueError``
                still mark the active bands failed and end the loop, because
                those indicate bad input rather than GPU pressure.
        """
        if not self.neb_instances:
            logger.error("No NEB instances provided to run_optimization")
            return []

        results: list[dict[str, Any]] = [
            {
                "converged": False,
                "steps_taken": 0,
                "final_fmax": None,
                "error": None,
                "force_calls": None,
                "failed": False,
            }
            for _ in self.neb_instances
        ]

        step_cap = min(self.max_total_steps, int(max_steps))
        band_caps: list[int] | None = None
        if max_steps_per_band is not None:
            band_caps = [int(cap) for cap in max_steps_per_band]
            if len(band_caps) != len(self.neb_instances):
                raise SCGOValidationError(
                    f"max_steps_per_band length ({len(band_caps)}) must match "
                    f"number of NEB instances ({len(self.neb_instances)})"
                )
            self.active_nebs = [i for i in self.active_nebs if band_caps[i] > 0]
        while self.active_nebs and self.step_count < step_cap:
            unique_images: list[Atoms] = []
            unique_index: dict[tuple, int] = {}
            neb_image_map: list[tuple[int, int, int]] = []
            batch_participants: list[int] = []
            # After step 0, endpoints keep cached SinglePoint energy/forces.
            evaluate_endpoints = self.step_count == 0

            for neb_idx in self.active_nebs:
                neb = self.neb_instances[neb_idx]
                n_img = len(neb.images)
                participates = False
                for img_idx, atoms in enumerate(neb.images):
                    is_endpoint = img_idx == 0 or img_idx == n_img - 1
                    if is_endpoint and not evaluate_endpoints:
                        continue
                    key = _neb_image_dedup_key(atoms)
                    if key not in unique_index:
                        unique_index[key] = len(unique_images)
                        unique_images.append(atoms)
                    unique_slot = unique_index[key]
                    neb_image_map.append((neb_idx, img_idx, unique_slot))
                    participates = True
                if participates:
                    batch_participants.append(neb_idx)

            if not unique_images:
                break

            logger.debug(
                "Step %d: Evaluating %d unique images (%d total slots) from %d active NEBs%s",
                self.step_count,
                len(unique_images),
                len(neb_image_map),
                len(self.active_nebs),
                "" if evaluate_endpoints else " (interiors only)",
            )

            # Reuse energy-screen forces at step 0 when present.
            reuse_cached = evaluate_endpoints and all(
                _image_has_cached_forces(img) for img in unique_images
            )

            if not reuse_cached:
                try:
                    unique_results = self.relaxer.relax_batch(unique_images, steps=0)
                except (RuntimeError, ValueError) as e:
                    if is_cuda_oom_error(e):
                        # Propagate GPU pressure so ``_run_chunk_with_oom_retry`` can
                        # re-bin this chunk at half its atom cost. Swallowing it here
                        # (the historical behavior) made that safety net unreachable
                        # and silently produced zero transition states.
                        logger.warning(
                            "Batched force evaluation hit CUDA OOM at step %d "
                            "(%d image(s), %d band(s)); propagating for re-binning: %s",
                            self.step_count,
                            len(unique_images),
                            len(self.active_nebs),
                            e,
                        )
                        raise
                    kind = (
                        "Invalid input"
                        if isinstance(e, ValueError)
                        else "Batched force evaluation"
                    )
                    logger.error("%s failed: %s", kind, e)
                    for neb_idx in self.active_nebs:
                        self.failed_nebs[neb_idx] = str(e)
                        results[neb_idx]["error"] = str(e)
                    break

                for neb_idx, img_idx, unique_slot in neb_image_map:
                    energy, relaxed_atoms = unique_results[unique_slot]
                    atoms = self.neb_instances[neb_idx].images[img_idx]
                    attach_singlepoint_from_relax_output(
                        atoms, energy, relaxed_atoms, require_forces=True
                    )

            # Count one PES eval per participating band (includes screen reuse).
            for neb_idx in batch_participants:
                self.neb_instances[neb_idx]._force_calls += 1

            if self.step_count % K_UPDATE_EVERY == 0:
                self._refresh_active_surface_springs()

            still_active: list[int] = []
            for neb_idx in self.active_nebs:
                neb = self.neb_instances[neb_idx]
                try:
                    neb_forces = neb.get_forces()
                    max_force = neb_max_atom_force(neb_forces)

                    results[neb_idx]["final_fmax"] = max_force
                    results[neb_idx]["steps_taken"] = self.step_count + 1

                    if not np.isfinite(max_force):
                        msg = (
                            "NEB forces are non-finite "
                            f"(fmax={max_force!r}); refusing optimizer step"
                        )
                        results[neb_idx]["converged"] = False
                        self.failed_nebs[neb_idx] = msg
                        results[neb_idx]["error"] = msg
                        logger.debug("NEB %d step failed: %s", neb_idx, msg)
                        continue
                    if max_force < fmax:
                        results[neb_idx]["converged"] = True
                        self.converged_nebs[neb_idx] = True
                        logger.debug(
                            "NEB %d finished: converged, fmax=%.6f",
                            neb_idx,
                            max_force,
                        )
                    else:
                        self._step_optimizer(neb_idx)
                        taken = self.step_count + 1
                        band_limit = (
                            band_caps[neb_idx] if band_caps is not None else step_cap
                        )
                        if taken < band_limit:
                            still_active.append(neb_idx)
                except (RuntimeError, ValueError) as e:
                    if is_cuda_oom_error(e):
                        # Same contract as the batched eval above: OOM belongs to
                        # the chunk-level retry, not to per-band bookkeeping.
                        raise
                    logger.debug("NEB %d step failed: %s", neb_idx, e)
                    self.failed_nebs[neb_idx] = str(e)
                    results[neb_idx]["error"] = str(e)

            self.active_nebs = still_active
            self.step_count += 1

            if not self.active_nebs:
                break

        for neb_idx in range(len(self.neb_instances)):
            # Record the hard-failure flag so ``_stage1_band_climb_eligible`` can
            # key off it directly instead of sniffing the error string.
            results[neb_idx]["failed"] = neb_idx in self.failed_nebs
            if neb_idx not in self.converged_nebs and neb_idx not in self.failed_nebs:
                steps = results[neb_idx]["steps_taken"] or 0
                results[neb_idx]["error"] = (
                    f"NEB did not converge after {steps} steps"
                    if steps
                    else "NEB not processed"
                )

        # Final FIRE.step() invalidates SinglePoint caches on moved images.
        # Refresh PES at the final geometries so barrier finalize can read energies.
        self._refresh_pes_after_optimization(results)
        self._sync_fmax_at_final_geometry(results, fmax)

        logger.debug(
            "Parallel NEB batch complete: %d steps, %d converged, %d failed",
            self.step_count,
            len(self.converged_nebs),
            len(self.failed_nebs),
        )

        return results

    def _refresh_pes_after_optimization(self, results: list[dict[str, Any]]) -> None:
        """Re-evaluate stale non-failed NEB images; propagate OOM and mark other errors failed."""
        unique_images: list[Atoms] = []
        unique_index: dict[tuple, int] = {}
        neb_image_map: list[tuple[int, int, int]] = []

        for neb_idx, neb in enumerate(self.neb_instances):
            if neb_idx in self.failed_nebs or neb_idx in self.converged_nebs:
                continue
            for img_idx, atoms in enumerate(neb.images):
                if _image_has_cached_forces(atoms):
                    continue
                key = _neb_image_dedup_key(atoms)
                if key not in unique_index:
                    unique_index[key] = len(unique_images)
                    unique_images.append(atoms)
                neb_image_map.append((neb_idx, img_idx, unique_index[key]))

        if not unique_images:
            return

        try:
            unique_results = self.relaxer.relax_batch(unique_images, steps=0)
        except (RuntimeError, ValueError) as e:
            if is_cuda_oom_error(e):
                raise
            msg = f"Final NEB PES refresh failed: {e}"
            logger.warning("%s; marking remaining bands as failed", msg)
            for neb_idx in range(len(self.neb_instances)):
                if neb_idx in self.failed_nebs or neb_idx in self.converged_nebs:
                    continue
                self.failed_nebs[neb_idx] = msg
                results[neb_idx]["failed"] = True
                results[neb_idx]["converged"] = False
                results[neb_idx]["error"] = msg
            return

        for neb_idx, img_idx, unique_slot in neb_image_map:
            energy, relaxed_atoms = unique_results[unique_slot]
            atoms = self.neb_instances[neb_idx].images[img_idx]
            attach_singlepoint_from_relax_output(
                atoms, energy, relaxed_atoms, require_forces=True
            )

    def _sync_fmax_at_final_geometry(
        self, results: list[dict[str, Any]], fmax: float
    ) -> None:
        """Record the NEB force on the geometry left by the last FIRE step."""

        def _fail(neb_idx: int, msg: str) -> None:
            self.failed_nebs[neb_idx] = msg
            results[neb_idx]["failed"] = True
            results[neb_idx]["converged"] = False
            results[neb_idx]["error"] = msg

        for neb_idx, neb in enumerate(self.neb_instances):
            if neb_idx in self.failed_nebs or neb_idx in self.converged_nebs:
                continue
            if int(results[neb_idx].get("steps_taken") or 0) <= 0:
                continue
            try:
                max_force = neb_max_atom_force(neb.get_forces())
            except (RuntimeError, ValueError) as exc:
                if is_cuda_oom_error(exc):
                    raise
                _fail(neb_idx, f"Final NEB force evaluation failed: {exc}")
                continue
            results[neb_idx]["final_fmax"] = max_force
            if not np.isfinite(max_force):
                _fail(
                    neb_idx,
                    "NEB forces are non-finite "
                    f"(fmax={max_force!r}); refusing optimizer step",
                )
                continue
            if max_force < fmax:
                results[neb_idx]["converged"] = True
                results[neb_idx]["error"] = None
                self.converged_nebs[neb_idx] = True


def run_parallel_neb_search(
    pairs: list[tuple[int, int]],
    minima: list[tuple[float, Atoms]],
    *,
    neb_cfg: NebRunConfig,
    run_dir: Path,
    rng: np.random.Generator | None,
    parallel_neb_max_bands: int | None = None,
    relaxer: Any | None = None,
    verbosity: int = 1,
    prebuilt_bands: dict[tuple[int, int], list[Atoms]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run all pairs through ParallelNEBBatch. Returns (results, timing meta).

    Bands are chunked so each fused force batch fits GPU memory
    (``cleanup_torch_cuda`` runs between chunks). Both bounds always apply:

    * bands are greedily binned so the summed ``n_images * n_atoms`` per batch
      stays within ``neb_cfg.parallel_neb_max_batch_atoms`` (``None`` = no atom
      budget);
    * ``parallel_neb_max_bands`` (>0) additionally caps how many bands share a
      batch. Surface presets pass ``4``.

    A chunk that hits CUDA OOM is re-binned at half its own atom cost and retried
    once (after ``cleanup_torch_cuda``); only the sub-chunks that still OOM have
    their bands marked failed.

    ``relaxer`` lets the caller reuse a single :class:`TorchSimBatchRelaxer`
    (e.g. the one built for the IDPP screen) instead of constructing a fresh
    model load. When ``None``, a relaxer is built from ``neb_cfg.torchsim_params``.

    ``prebuilt_bands`` maps ``(i, j)`` to IDPP-screen images with cached forces so
    those pairs skip a second ``interpolate_path`` and energy screen.
    """
    t_parallel0 = perf_counter()
    torchsim_params = neb_cfg.torchsim_params or {}
    # Reuse the caller-provided relaxer (e.g. the shared IDPP-screen relaxer)
    # instead of constructing a second model load.
    if relaxer is None:
        relaxer = _tsh.TorchSimBatchRelaxer(**torchsim_params)
    neb_steps_i = int(neb_cfg.neb_steps)
    system_type = neb_cfg.system_type

    neb_instances: list[TorchSimNEB] = []
    # Parallel to neb_instances: (pair_index_in_results, i, j)
    neb_meta: list[tuple[int, int, int]] = []
    # Per-band two-stage flag (endpoint-max IDPP → climb from step 0).
    neb_two_stage: list[bool] = []
    pair_results: list[dict[str, Any] | None] = [None] * len(pairs)

    def _make_pair_ts_result(
        pair_id: str,
        *,
        react_e: float,
        prod_e: float,
        error: str | None = None,
    ) -> dict[str, Any]:
        return make_ts_result_from_config(
            neb_cfg,
            pair_id=pair_id,
            use_torchsim=True,
            use_parallel_neb=True,
            reactant_energy=react_e,
            product_energy=prod_e,
            error=error,
        )

    def _record_skipped_pair(
        pair_ord: int,
        pair_id: str,
        i: int,
        j: int,
        react_e: float,
        prod_e: float,
        error: str,
    ) -> None:
        skipped = _make_pair_ts_result(
            pair_id, react_e=react_e, prod_e=prod_e, error=error
        )
        skipped["status"] = "skipped"
        record_pair_result(
            skipped,
            minima,
            i,
            j,
            pair_dir=run_dir / f"pair_{pair_id}",
            pair_id=pair_id,
            system_type=system_type,
            verbosity=verbosity,
            save_fn=save_neb_result,
        )
        pair_results[pair_ord] = skipped

    # Build NEB instances for every valid pair first; defer the per-band single-point
    # energy eval so all bands can be fused into one relax_batch(steps=0) call below.
    setup_pairs: list[tuple[int, str, int, int, float, float, list[Any]]] = []
    for pair_ord, (i, j) in enumerate(pairs):
        pair_id = f"{i}_{j}"
        pair_dir = run_dir / f"pair_{pair_id}"
        resumed = resume_completed_pair(
            pair_dir, pair_id, minima, i, j, system_type=system_type
        )
        if resumed is not None:
            log_debug_v(
                logger,
                "Skipping pair %s (resumed success)",
                pair_id,
                verbosity=verbosity,
            )
            pair_results[pair_ord] = resumed
            continue

        react_e = float(minima[i][0])
        prod_e = float(minima[j][0])
        try:
            react_ep, prod_ep = prepare_neb_endpoints(
                minima[i][1],
                minima[j][1],
                neb_cfg,
            )
        except (ValueError, SCGOValidationError) as e:
            _record_skipped_pair(pair_ord, pair_id, i, j, react_e, prod_e, str(e))
            continue

        prebuilt = None if prebuilt_bands is None else prebuilt_bands.get((i, j))
        if prebuilt is not None:
            images = list(prebuilt)
            apply_endpoint_constraints_to_band(images, react_ep, prod_ep)
        else:
            images = interpolate_path(
                react_ep,
                prod_ep,
                n_images=neb_cfg.neb_n_images,
                method=neb_cfg.neb_interpolation_method,
                mic=neb_cfg.neb_interpolation_mic,
                align_endpoints=neb_cfg.neb_align_endpoints,
                perturb_sigma=neb_cfg.neb_perturb_sigma,
                rng=rng,
                system_type=system_type,
                n_slab=neb_cfg.n_slab,
                n_core_mobile=neb_cfg.n_core_mobile,
                n_adsorbate_mobile=neb_cfg.n_adsorbate_mobile,
                adsorbate_fragment_lengths=neb_cfg.adsorbate_fragment_lengths,
                neb_surface_cell_remap=neb_cfg.neb_surface_cell_remap,
                neb_surface_lattice_rotation=neb_cfg.neb_surface_lattice_rotation,
                neb_surface_max_lattice_shift=neb_cfg.neb_surface_max_lattice_shift,
                neb_interpolation_bond_tolerance_a=(
                    neb_cfg.neb_interpolation_bond_tolerance_a
                ),
                connectivity_factor=neb_cfg.connectivity_factor,
                allow_symmetry_copies=True,
                verbosity=verbosity,
            )
        try:
            validate_initial_neb_path(
                images,
                n_slab=neb_cfg.n_slab,
                mic=neb_cfg.neb_interpolation_mic,
                max_endpoint_mismatch=neb_cfg.max_endpoint_mismatch,
                clash_distance=neb_cfg.neb_prescreen_clash_distance,
            )
        except SCGOValidationError as e:
            _record_skipped_pair(pair_ord, pair_id, i, j, react_e, prod_e, str(e))
            continue
        setup_pairs.append((pair_ord, pair_id, i, j, react_e, prod_e, images))

    # Batched single-point energy pre-screen across all valid bands, chunked to
    # fit GPU memory (per-band, input order preserved). Only needed when the
    # ``max_endpoint_mismatch`` energy-profile gate is enabled. Chunking mirrors
    # the optimization pass so a large ``setup_pairs`` list cannot OOM the screen
    # without recovery. Bands that already carry cached forces (IDPP screen)
    # are excluded from the fused eval.
    if setup_pairs and neb_cfg.max_endpoint_mismatch is not None:
        need_eval_indices: list[int] = []
        band_energy_lists: list[list[float] | None] = [None] * len(setup_pairs)
        for setup_i, (_ord, _pid, _i, _j, _re, _pe, imgs) in enumerate(setup_pairs):
            if all(_image_has_cached_forces(img) for img in imgs):
                band_energy_lists[setup_i] = [
                    float(_image_potential_energy(img)) for img in imgs
                ]
            else:
                need_eval_indices.append(setup_i)
        if need_eval_indices:
            prescreen_band_cap = normalize_parallel_neb_band_cap(parallel_neb_max_bands)
            evaluated = _evaluate_bands_in_chunks(
                [setup_pairs[i][6] for i in need_eval_indices],
                relaxer,
                atom_budget=neb_cfg.parallel_neb_max_batch_atoms,
                band_cap=prescreen_band_cap,
            )
            for local_i, setup_i in enumerate(need_eval_indices):
                band_energy_lists[setup_i] = evaluated[local_i]
    else:
        band_energy_lists = []

    # Symmetry veto even when the full-band energy screen is off.
    product_sp_by_setup: dict[int, float] = {}
    sym_need_product: list[int] = []
    for setup_i, (_ord, _pid, _i, _j, _re, _pe, imgs) in enumerate(setup_pairs):
        if not imgs[-1].info.get("scgo_symmetry_copy"):
            continue
        if band_energy_lists and band_energy_lists[setup_i] is not None:
            band_e = band_energy_lists[setup_i]
            assert band_e is not None
            product_sp_by_setup[setup_i] = float(band_e[-1])
        elif _image_has_cached_forces(imgs[-1]):
            product_sp_by_setup[setup_i] = float(_image_potential_energy(imgs[-1]))
        else:
            sym_need_product.append(setup_i)
    if sym_need_product:
        ep_costs = [len(setup_pairs[i][6][-1]) for i in range(len(setup_pairs))]
        sym_chunks = chunk_band_indices_by_atom_budget(
            sym_need_product,
            ep_costs,
            neb_cfg.parallel_neb_max_batch_atoms,
        )
        for sym_chunk in sym_chunks:
            ep_atoms = [setup_pairs[i][6][-1] for i in sym_chunk]
            ep_results = relaxer.relax_batch(ep_atoms, steps=0)
            for setup_i, ep_img, (ep_energy, ep_relaxed) in zip(
                sym_chunk, ep_atoms, ep_results, strict=True
            ):
                attach_singlepoint_from_relax_output(
                    ep_img, ep_energy, ep_relaxed, require_forces=False
                )
                product_sp_by_setup[setup_i] = float(ep_energy)

    for setup_i, (pair_ord, pair_id, i, j, react_e, prod_e, images) in enumerate(
        setup_pairs
    ):
        band_energies: list[float] | None = None
        try:
            if setup_i in product_sp_by_setup:
                ensure_symmetry_copy_energy(
                    product_sp_by_setup[setup_i],
                    prod_e,
                    used_symmetry_copy=True,
                )
            if band_energy_lists:
                band_energies = band_energy_lists[setup_i]
                if band_energies is not None:
                    validate_initial_neb_energy_profile(
                        band_energies,
                        reference_reactant_energy=react_e,
                        reference_product_energy=prod_e,
                        min_saddle_prominence=neb_cfg.min_saddle_prominence,
                        max_spurious_barrier=neb_cfg.neb_max_spurious_barrier,
                    )
        except SCGOValidationError as e:
            _record_skipped_pair(pair_ord, pair_id, i, j, react_e, prod_e, str(e))
            continue
        pair_two_stage = neb_uses_two_stage_climb(
            neb_cfg.neb_climb, neb_steps_i, initial_energies=band_energies
        )
        neb = TorchSimNEB(
            images,
            relaxer,
            k=neb_cfg.neb_spring_constant,
            climb=bool(neb_cfg.neb_climb) and not pair_two_stage,
            method=neb_cfg.neb_tangent_method,
        )
        neb._scgo_n_slab = int(neb_cfg.n_slab)
        neb._scgo_k_min = float(neb_cfg.neb_spring_constant)
        neb_instances.append(neb)
        neb_two_stage.append(pair_two_stage)
        if band_energies is not None:
            react_e = float(band_energies[0])
            prod_e = float(band_energies[-1])
        result = _make_pair_ts_result(pair_id, react_e=react_e, prod_e=prod_e)
        result["system_type"] = system_type
        pair_results[pair_ord] = result
        neb_meta.append((pair_ord, i, j))

    def _finalize_and_persist_band(neb_idx: int) -> None:
        """Finalize one optimized band and write pair artifacts immediately."""
        pair_ord, i, j = neb_meta[neb_idx]
        neb = neb_instances[neb_idx]
        summary = batch_results[neb_idx]
        result = pair_results[pair_ord]
        if result is None:
            raise SCGOValidationError(_MISSING_PAIR_RESULT)
        result["neb_converged"] = bool(summary.get("converged", False))
        result["error"] = summary.get("error")
        result["final_fmax"] = summary.get("final_fmax")
        result["force_calls"] = neb.get_force_calls()
        result["steps_taken"] = summary.get("steps_taken")

        # Batch failures (e.g. CUDA OOM) leave only GO endpoint energies on the
        # band; finalize would overwrite the real error with endpoint-as-TS.
        error_text = str(result.get("error") or "")
        batch_never_ran = bool(
            error_text
            and (result.get("force_calls") or 0) == 0
            and not result.get("steps_taken")
        )
        # Non-finite NEB forces (nan/inf fmax) or hard optimization failures
        # mean the band's geometry and energies are meaningless even though
        # steps were taken, so finalize must not turn them into a reported saddle.
        forces_non_finite = "non-finite" in error_text.lower()
        hard_failed = bool(summary.get("failed", False))
        band_unusable = batch_never_ran or forces_non_finite or hard_failed
        if band_unusable:
            result["status"] = "failed"
            result["neb_converged"] = False
            reason = (
                "non-finite forces"
                if forces_non_finite
                else ("no steps taken" if batch_never_ran else "hard failure")
            )
            logger.warning(
                "Parallel NEB band unusable for pair %s (%s): %s",
                result.get("pair_id"),
                reason,
                error_text,
            )
        else:
            try:

                def _force_fn(displaced: list[Atoms]) -> list[np.ndarray]:
                    return forces_from_torchsim_batch(
                        relaxer,
                        displaced,
                        max_batch_atoms=neb_cfg.parallel_neb_max_batch_atoms,
                    )

                _finalize_neb_result(
                    result,
                    neb.images,
                    logger=logger,
                    max_spurious_barrier=neb_cfg.neb_max_spurious_barrier,
                    n_slab=neb_cfg.n_slab,
                    connectivity_factor=neb_cfg.connectivity_factor,
                    force_fn=_force_fn,
                )
            except (RuntimeError, SCGOValidationError) as e:
                result["status"] = "failed"
                result["neb_converged"] = False
                result["error"] = str(e)
                _detach_calc(result.get("transition_state"))

        if result["neb_converged"] and result.get("status") != "success":
            result["neb_converged"] = False
            logger.warning(
                "Parallel NEB converged but no usable TS for pair %s; marking failed",
                result.get("pair_id"),
            )

        pair_id = str(result["pair_id"])
        record_pair_result(
            result,
            minima,
            i,
            j,
            pair_dir=run_dir / f"pair_{pair_id}",
            pair_id=pair_id,
            system_type=system_type,
            verbosity=verbosity,
            save_fn=save_neb_result,
        )

    if neb_instances:
        t_batch0 = perf_counter()
        batch_results = [
            {
                "converged": False,
                "final_fmax": None,
                "steps_taken": 0,
                "error": None,
            }
            for _ in neb_instances
        ]
        band_cap = normalize_parallel_neb_band_cap(parallel_neb_max_bands)
        band_costs = [_band_atom_cost(neb) for neb in neb_instances]
        atom_budget = neb_cfg.parallel_neb_max_batch_atoms
        if band_cap is not None and band_cap < len(neb_instances):
            log_info_v(
                logger,
                "Parallel NEB concurrency capped at %d band(s) "
                "(%d total; explicit parallel_neb_max_bands override)",
                band_cap,
                len(neb_instances),
                verbosity=verbosity,
            )
        if atom_budget is not None and int(atom_budget) > 0:
            log_info_v(
                logger,
                "Parallel NEB chunking by atom budget: %d atoms/force-batch "
                "(%d band(s), costs %s)",
                int(atom_budget),
                len(neb_instances),
                band_costs,
                verbosity=verbosity,
            )

        def _chunk_indices(
            indices: list[int], *, budget: int | None = None
        ) -> list[list[int]]:
            """Chunk band indices honoring *both* the atom budget and band cap.

            ``parallel_neb_max_bands`` used to override the atom budget entirely,
            so a band cap that still exceeded GPU capacity produced one oversized
            fused force batch. Chunking at ``min(band_cap, atom_budget)`` keeps the
            scgo-side bound honest even when the memory scaler is unavailable.
            """
            if not indices:
                return []
            chunks = chunk_band_indices_by_atom_budget(
                indices, band_costs, budget if budget is not None else atom_budget
            )
            return _apply_band_cap(chunks, band_cap)

        def _run_chunk_with_oom_retry(
            chunk: list[int],
            *,
            max_total_steps: int,
            max_steps: int,
            max_steps_per_band: dict[int, int] | None = None,
        ) -> list[dict[str, Any]]:
            """Run one chunk; on CUDA OOM re-bin at half its atom cost and retry.

            Returns per-band summaries in ``chunk`` order. Bands that still fail
            after the retry carry the OOM error text with ``steps_taken=0`` so the
            caller's ``batch_never_ran`` guard can skip :func:`_finalize_neb_result`
            for them downstream.
            """
            try:
                return _run_chunk(
                    chunk,
                    max_total_steps,
                    max_steps,
                    max_steps_per_band=max_steps_per_band,
                )
            except (RuntimeError, MemoryError) as exc:
                if not is_cuda_oom_error(exc):
                    raise
                sub_chunks = _oom_half_budget_sub_chunks(
                    chunk, band_costs, exc, label="Parallel NEB chunk"
                )
            summaries: dict[int, dict[str, Any]] = {}
            for sub_chunk in sub_chunks:
                try:
                    sub_results = _run_chunk(
                        sub_chunk,
                        max_total_steps,
                        max_steps,
                        max_steps_per_band=max_steps_per_band,
                    )
                except (RuntimeError, MemoryError) as exc:
                    if not is_cuda_oom_error(exc):
                        raise
                    logger.error(
                        "Parallel NEB retry still OOM for %d band(s): %s",
                        len(sub_chunk),
                        exc,
                    )
                    cleanup_torch_cuda(logger=logger)
                    sub_results = [
                        {
                            "converged": False,
                            "final_fmax": None,
                            "steps_taken": 0,
                            "error": str(exc),
                            "failed": True,
                        }
                        for _ in sub_chunk
                    ]
                for local_i, band_i in enumerate(sub_chunk):
                    summaries[band_i] = sub_results[local_i]
            return [summaries[i] for i in chunk]

        def _run_chunk(
            chunk: list[int],
            max_total_steps: int,
            max_steps: int,
            max_steps_per_band: dict[int, int] | None = None,
        ) -> list[dict[str, Any]]:
            chunk_nebs = [neb_instances[i] for i in chunk]
            batch = ParallelNEBBatch(
                chunk_nebs, relaxer, max_total_steps=max_total_steps
            )
            run_kwargs: dict[str, Any] = {
                "fmax": neb_cfg.neb_fmax,
                "max_steps": max_steps,
            }
            if max_steps_per_band is not None:
                run_kwargs["max_steps_per_band"] = [
                    int(max_steps_per_band[i]) for i in chunk
                ]
            try:
                return batch.run_optimization(**run_kwargs)
            finally:
                del batch
                cleanup_torch_cuda(logger=logger)

        # Single-stage climb bands (typical endpoint-max IDPP adsorbate paths).
        single_idx = [i for i, ts in enumerate(neb_two_stage) if not ts]
        two_idx = [i for i, ts in enumerate(neb_two_stage) if ts]
        # Chunk each stage list independently so two-stage bands (which need a
        # separate climb pass) never share a force batch with single-stage bands.
        for chunk in _chunk_indices(single_idx):
            chunk_results = _run_chunk_with_oom_retry(
                chunk, max_total_steps=neb_steps_i, max_steps=neb_steps_i
            )
            for local_i, neb_i in enumerate(chunk):
                batch_results[neb_i] = chunk_results[local_i]
            for neb_i in chunk:
                _finalize_and_persist_band(neb_i)
        for chunk in _chunk_indices(two_idx):
            # Interior-max IDPP: relax without climb, then climb (always).
            chunk_nebs = [neb_instances[i] for i in chunk]
            stage1_cap = neb_steps_i // 2
            stage1_results = _run_chunk_with_oom_retry(
                chunk, max_total_steps=stage1_cap, max_steps=stage1_cap
            )
            for neb in chunk_nebs:
                neb.climb = True
            climb_local = [
                i
                for i, summary in enumerate(stage1_results)
                if _stage1_band_climb_eligible(summary)
            ]
            if climb_local:
                # Per-band remainder, same formula as the serial climb stage.
                stage2_budget = {
                    chunk[i]: neb_stage2_step_budget(
                        neb_steps_i,
                        int(stage1_results[i].get("steps_taken") or 0),
                    )
                    for i in climb_local
                }
                stage2_steps = max(stage2_budget.values())
                stage2_chunk = [chunk[i] for i in climb_local]
                stage2_results = _run_chunk_with_oom_retry(
                    stage2_chunk,
                    max_total_steps=stage2_steps,
                    max_steps=stage2_steps,
                    max_steps_per_band=stage2_budget,
                )
                for local_i, s1_i in enumerate(climb_local):
                    s2 = stage2_results[local_i]
                    s1 = stage1_results[s1_i]
                    steps1 = int(s1.get("steps_taken") or 0)
                    steps2 = int(s2.get("steps_taken") or 0)
                    stage1_results[s1_i] = {
                        "converged": bool(s2.get("converged", False)),
                        "final_fmax": s2.get("final_fmax", s1.get("final_fmax")),
                        "steps_taken": steps1 + steps2,
                        "error": s2.get("error"),
                        "failed": bool(s2.get("failed", False)),
                    }
            for local_i, neb_i in enumerate(chunk):
                batch_results[neb_i] = stage1_results[local_i]
            for neb_i in chunk:
                _finalize_and_persist_band(neb_i)
        neb_batch_s = perf_counter() - t_batch0
    else:
        batch_results = []
        neb_batch_s = 0.0

    wall_total = perf_counter() - t_parallel0
    n_active = max(1, len(neb_instances))
    neb_each = neb_batch_s / n_active
    wall_each = wall_total / max(1, len(pairs))

    # Timings are averages; pair metadata was already written per chunk.
    for pair_ord, _i, _j in neb_meta:
        pair_res = pair_results[pair_ord]
        if pair_res is None:
            raise SCGOValidationError(_MISSING_PAIR_RESULT)
        pair_res["timings_s"] = {
            "kind": "neb",
            "total_wall_avg_s": wall_each,
            "neb_optimization_avg_s": neb_each,
            "cpu_non_relax_avg_s": max(0.0, wall_each - neb_each),
        }

    meta = {
        "neb_batch_optimization_s": neb_batch_s,
        "parallel_wall_s": wall_total,
    }
    if not all(r is not None for r in pair_results):
        raise SCGOValidationError(_MISSING_PAIR_RESULT)
    results: list[dict[str, Any]] = [r for r in pair_results if r is not None]
    log_neb_search_summaries(logger, results, verbosity=verbosity, run_dir=str(run_dir))
    return results, meta
