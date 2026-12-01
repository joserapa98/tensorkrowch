"""
This script contains:

    Classes:
        * ALSBackend
        * ALSSweepDriver

    Functions:
        * _relative_objective_change
        * _report_als_result
"""

from dataclasses import replace
from time import perf_counter
from typing import Optional, Protocol, Sequence, Tuple, TYPE_CHECKING

import torch

from tensorkrowch.decompositions.als.convergence import ConvergencePolicy
from tensorkrowch.decompositions.als.problem import ALSProblem
from tensorkrowch.decompositions.als.solvers import (NonFiniteLocalSystemError,
                                                     NonFiniteSolutionError)
from tensorkrowch.decompositions.metrics import (DecompositionMetrics,
                                                 ErrorRecord,
                                                 LocalSolveRecord,
                                                 SweepRecord)
from tensorkrowch.decompositions.observers import (DecompositionEvent,
                                                   DecompositionObserver)


if TYPE_CHECKING:
    from tensorkrowch.decompositions.results import TensorDecomposition


class ALSBackend(Protocol):  # MARK: ALSBackend
    """Topology-specific operations consumed by ``ALSSweepDriver``."""

    @property
    def n_sites(self) -> int:
        """Number of sites in the decomposition."""

    @property
    def trainable_sites(self) -> Sequence[int]:
        """Sites that may be changed by local solves."""

    @property
    def cores(self) -> Sequence[torch.Tensor]:
        """Current cores."""

    def prepare_sweep(self,
                      order: Sequence[int],
                      sweep: int) -> Tuple[Optional[int], bool]:
        """Prepares caches/samples and reports generation plus refresh."""

    def update_site(self,
                    site: int,
                    sweep: int,
                    return_record: bool) -> Optional[LocalSolveRecord]:
        """Solves and applies one complete atomic local update."""

    def skip_site(self, site: int) -> None:
        """Advances caches through a fixed ``site``."""

    def measure_objective(self,
                          problem: ALSProblem) -> Tuple[
            torch.Tensor, torch.Tensor]:
        """Measures the current state on the complete or validation objective."""

    def snapshot(self) -> Sequence[torch.Tensor]:
        """Copies the current state for optional best-state retention."""

    def restore(self, cores: Sequence[torch.Tensor]) -> None:
        """Restores a previously captured state."""


def _relative_objective_change(previous: SweepRecord,
                               current_absolute: torch.Tensor,
                               current_relative: Optional[
                                   torch.Tensor]) -> Optional[torch.Tensor]:
    """Computes relative change between complete comparable objectives."""
    if previous.abs_error is not None:
        old = previous.abs_error
        new = current_absolute
    elif (previous.rel_error is not None) and \
            (current_relative is not None) and \
            torch.isfinite(previous.rel_error) and \
            torch.isfinite(current_relative):
        old = previous.rel_error
        new = current_relative
    else:
        return None
    scale = torch.maximum(old.abs(), new.abs())
    return abs(old - new) / torch.where(scale > 0, scale, 1)


class ALSSweepDriver:  # MARK: ALSSweepDriver
    """
    Runs directional sweeps without topology-specific contractions.

    The backend owns environment construction and local solves. This driver
    chooses sweep directions, requests complete site updates, measures
    complete-sweep objectives, applies convergence and emits structured events.
    Best-state retention includes the initialization. When measured, the
    objective error of the returned approximation is stored in
    ``metrics.errors``.
    """

    @staticmethod
    def _measure_error(backend: ALSBackend, problem: ALSProblem) -> ErrorRecord:
        """Measures one state using the backend's shared objective."""
        absolute, relative = backend.measure_objective(problem)
        for name, value in (('absolute', absolute), ('relative', relative)):
            if not isinstance(value, torch.Tensor) or (value.numel() != 1):
                raise TypeError(f'Backend objective {name} error should be '
                                'a scalar tensor')
        return ErrorRecord(kind='final', absolute=absolute, relative=relative)

    def _finish(self, cores: Sequence[torch.Tensor],
                metrics: DecompositionMetrics, converged: bool,
                stop_reason: str, n_sweeps: int) -> 'ALSSweepDriver':
        """Retains the final run state on the driver itself."""
        self.cores = tuple(cores)
        self.metrics = metrics
        self.converged = converged
        self.stop_reason = stop_reason
        self.n_sweeps = n_sweeps
        return self

    def fit(self,
            problem: ALSProblem,
            backend: ALSBackend,
            convergence: Optional[ConvergencePolicy] = None,
            observer: Optional[DecompositionObserver] = None,
            collect_metrics: bool = False,
            phase: str = 'ALS',
            *,
            sweep_direction: str = 'forward',
            generator: Optional[torch.Generator] = None) -> 'ALSSweepDriver':
        """
        Runs ALS until a normalized stopping reason is reached.

        ``sweep_direction="forward"`` visits sites in increasing order on
        every sweep. ``"alternating"`` reverses that order on odd sweeps.
        Each directional pass counts once toward ``max_sweeps``.

        Parameters
        ----------
        problem : ALSProblem
            Target values, residual weights and fixed-objective semantics.
        backend : ALSBackend
            Owns the cores, local solves and environment updates. Each local
            solution replaces the active core before moving its gauge.
        convergence : ConvergencePolicy, optional
            Complete-sweep stopping criteria. Defaults to ten sweeps.
        observer : DecompositionObserver, optional
            Receives structured progress events. Its lifecycle belongs to the
            calling decomposition, which closes it after finalizing results.
        collect_metrics : bool
            Whether to retain local solve and sweep records. Defaults to False.
        phase : str
            Label attached to progress events. Defaults to ``"ALS"``.
        sweep_direction : {``"forward"``, ``"alternating"``}
            Internal traversal selected by the decomposition: alternating
            directions for TT and forward passes for TR.
        generator : torch.Generator, optional
            Base seed for the independent evaluation stream in sampled fits.
            Its state is not advanced.

        Returns
        -------
        ALSSweepDriver
            Final cores, optional metrics, completed sweep count and stopping
            reason. Stagnation alone does not certify a small residual.
        """
        if not isinstance(sweep_direction, str):
            raise TypeError('`sweep_direction` should be str type')
        if sweep_direction not in ('forward', 'alternating'):
            raise ValueError(
                "`sweep_direction` should be 'forward' or 'alternating'")
        if not isinstance(problem, ALSProblem):
            raise TypeError('`problem` should be ALSProblem type')
        if convergence is None:
            convergence = ConvergencePolicy()
        elif not isinstance(convergence, ConvergencePolicy):
            raise TypeError('`convergence` should be ConvergencePolicy type')
        if observer is not None:
            if not callable(getattr(observer, 'emit', None)) or \
                    not callable(getattr(observer, 'close', None)):
                raise TypeError(
                    '`observer` should implement `emit` and `close`')
        if not isinstance(collect_metrics, bool):
            raise TypeError('`collect_metrics` should be bool type')
        if isinstance(backend.n_sites, bool) or \
                (not isinstance(backend.n_sites, int)) or \
                (backend.n_sites < 1):
            raise ValueError('Backend `n_sites` should be a positive integer')

        if problem.sampled:
            problem.prepare_evaluation(convergence.error_samples, generator)
        convergence.validate_objective(problem.has_fixed_objective)
        trainable_sites = tuple(backend.trainable_sites)
        if any(isinstance(site, bool) or
               (not isinstance(site, int)) or
               (site < 0) or (site >= backend.n_sites)
               for site in trainable_sites):
            raise ValueError('Backend trainable sites are invalid')
        if len(set(trainable_sites)) != len(trainable_sites):
            raise ValueError('Backend trainable sites should be unique')

        metrics = DecompositionMetrics()
        fixed_objective = problem.has_fixed_objective
        need_objective = fixed_objective and (
            problem.sampled or collect_metrics or
            convergence.requires_fixed_objective or
            (convergence.callback is not None) or
            (observer is not None))
        need_sweep_record = collect_metrics or need_objective or \
            (convergence.callback is not None) or (observer is not None)
        need_local_records = collect_metrics or (observer is not None)

        final_error = None
        if need_objective and (convergence.keep_best or not trainable_sites):
            final_error = self._measure_error(backend, problem)
        if not trainable_sites:
            if final_error is not None:
                metrics.errors.append(final_error)
            return self._finish(tuple(backend.cores), metrics, True,
                                'all_cores_fixed', 0)

        previous_record = None
        stable_sweeps = 0
        best_error = None
        best_cores = None
        if convergence.keep_best and torch.isfinite(final_error.absolute) \
                and not torch.isnan(final_error.relative):
            best_error = final_error
            best_cores = tuple(backend.snapshot())
        stop_reason = None
        completed_sweeps = 0

        for sweep in range(convergence.max_sweeps):
            order = tuple(range(backend.n_sites))
            reverse = (sweep_direction == 'alternating') and (sweep % 2 == 1)
            if reverse:
                order = tuple(reversed(order))
            start = perf_counter() if need_sweep_record else None
            generation, refreshed = backend.prepare_sweep(order, sweep)
            if observer is not None:
                observer.emit(DecompositionEvent(
                    name='sweep_start',
                    phase=phase,
                    sweep=sweep,
                    values={
                        'direction': 'reverse' if reverse else 'forward',
                        'sample_generation': generation,
                    }))
                if refreshed:
                    observer.emit(DecompositionEvent(
                        name='sample_refresh',
                        phase=f'{phase} sampling',
                        sweep=sweep,
                        values={'sample_generation': generation}))

            for site in order:
                if site not in trainable_sites:
                    backend.skip_site(site)
                    continue
                try:
                    local_record = backend.update_site(
                        site=site,
                        sweep=sweep,
                        return_record=need_local_records)
                except NonFiniteLocalSystemError:
                    stop_reason = 'nonfinite_local_system'
                    break
                except NonFiniteSolutionError:
                    stop_reason = 'nonfinite_solution'
                    break
                if collect_metrics and (local_record is not None):
                    metrics.local_solves.append(local_record)
                if observer is not None:
                    values = {'total_sites': backend.n_sites}
                    if local_record is not None:
                        values.update({
                            'abs_residual':
                                local_record.abs_residual,
                            'rel_residual':
                                local_record.rel_residual,
                        })
                    observer.emit(DecompositionEvent(
                        name='site_complete',
                        phase=f'{phase} local solve',
                        level=2,
                        site=site,
                        sweep=sweep,
                        values=values))

            if stop_reason is not None:
                if need_objective:
                    final_error = self._measure_error(backend, problem)
                elapsed = None if start is None else perf_counter() - start
                record = SweepRecord(
                    sweep=sweep,
                    elapsed=elapsed,
                    sample_generation=generation,
                    stop_reason=stop_reason)
                if collect_metrics:
                    metrics.sweeps.append(record)
                break

            completed_sweeps = sweep + 1
            if not need_sweep_record:
                if completed_sweeps == convergence.max_sweeps:
                    stop_reason = 'max_sweeps'
                    break
                continue

            abs_error = None
            rel_error = None
            if need_objective:
                final_error = self._measure_error(backend, problem)
                abs_error = final_error.absolute
                rel_error = final_error.relative
                if (not torch.isfinite(abs_error)) or torch.isnan(rel_error):
                    stop_reason = 'nonfinite_solution'

            rel_change = None
            if (previous_record is not None) and \
                    (abs_error is not None):
                rel_change = _relative_objective_change(
                    previous_record, abs_error, rel_error)
            elapsed = None if start is None else perf_counter() - start
            record = SweepRecord(
                sweep=sweep,
                abs_error=abs_error,
                rel_error=rel_error,
                rel_change=rel_change,
                elapsed=elapsed,
                sample_generation=generation)

            if (stop_reason is None) and (convergence.callback is not None):
                if convergence.callback(record, tuple(backend.cores)):
                    stop_reason = 'callback'
            if stop_reason is None:
                stop_reason, stable_sweeps = convergence.stopping_reason(
                    record, stable_sweeps)
            if stop_reason is not None:
                record = replace(record, stop_reason=stop_reason)

            if convergence.keep_best and torch.isfinite(abs_error) and \
                    not torch.isnan(rel_error):
                if (best_error is None) or (abs_error < best_error.absolute):
                    best_error = final_error
                    best_cores = tuple(backend.snapshot())

            if collect_metrics:
                metrics.sweeps.append(record)
            if observer is not None:
                observer.emit(DecompositionEvent(
                    name='sweep_complete',
                    phase=phase,
                    sweep=sweep,
                    elapsed=elapsed,
                    values={
                        'absolute_error': abs_error,
                        'relative_error': rel_error,
                        'error_estimated': problem.evaluation_info[
                            'estimated'],
                        'relative_change': rel_change,
                        'sample_generation': generation,
                        'stop_reason': stop_reason,
                    }))
            previous_record = record
            if stop_reason is not None:
                break

        if stop_reason is None:
            stop_reason = 'max_sweeps'
        if convergence.keep_best and (best_cores is not None):
            backend.restore(best_cores)
            final_error = best_error
        if final_error is not None:
            metrics.errors.append(final_error)

        converged = stop_reason not in (
            'max_sweeps',
            'nonfinite_local_system',
            'nonfinite_solution',
        )
        result = self._finish(
            cores=tuple(backend.cores),
            metrics=metrics,
            converged=converged,
            stop_reason=stop_reason,
            n_sweeps=completed_sweeps)
        return result


def _report_als_result(result: 'TensorDecomposition',
                       observer: DecompositionObserver,
                       phase: str,
                       *,
                       cores: Optional[Sequence[torch.Tensor]] = None) -> None:
    """Reports the final approximation after its cores have been finalized."""
    values = {
        'rank': result.rank,
        'n_sweeps': result.metadata['n_sweeps'],
        'converged': result.metadata['converged'],
        'stop_reason': result.metadata['stop_reason'],
        'error_estimated': result.metadata.get(
            'error_evaluation', {}).get('estimated', False),
    }
    if result.metrics.sweeps:
        values['elapsed'] = sum(record.elapsed or 0
                                for record in result.metrics.sweeps)
    if result.metrics.errors:
        record = result.metrics.errors[-1]
        values.update(absolute_error=record.absolute,
                      relative_error=record.relative)
    observer.emit(DecompositionEvent(
        name='summary', phase=phase, values=values))
    for site, core in enumerate(result.cores if cores is None else cores):
        observer.emit(DecompositionEvent(
            name='core', phase=phase, level=3, site=site,
            values={'shape': tuple(core.shape), 'tensor': core}))
    observer.close(result.metrics)


__all__ = [
    'ALSBackend',
    'ALSSweepDriver',
]
