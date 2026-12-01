"""
Alternating least squares for open tensor grids.
"""

from dataclasses import asdict
from math import isfinite, prod, sqrt
from typing import Optional, Sequence, Tuple, Union

import opt_einsum
import torch
from opt_einsum.contract import ContractExpression

from tensorkrowch.formats.formats2d import TensorGrid, _Grid

from tensorkrowch.decompositions._utils import (_grid_source,
                                               _unravel_indices)
from tensorkrowch.decompositions.als.convergence import ConvergencePolicy
from tensorkrowch.decompositions.als.driver import (ALSSweepDriver,
                                                    _report_als_result)
from tensorkrowch.decompositions.als.problem import ALSProblem
from tensorkrowch.decompositions.als.sampling import (SamplingPolicy,
                                                      _uniform_indices)
from tensorkrowch.decompositions.als.solvers import LeastSquaresSolver
from tensorkrowch.decompositions.metrics import LocalSolveRecord
from tensorkrowch.decompositions.observers import (DecompositionEvent,
                                                   _normalize_verbosity,
                                                   _resolve_observer)
from tensorkrowch.decompositions.results import TGDecomposition
from tensorkrowch.decompositions.sources import BaseSource, ConfigurationBatch


_RankGrid = Tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]
_InitialGrid = Union[TensorGrid, Sequence[Sequence[torch.Tensor]]]
_FixedGrid = Sequence[Sequence[Optional[torch.Tensor]]]


class _TGALSBackend:  # MARK: _TGALSBackend
    """Owns core updates and contracts exact or selected grid environments."""

    def __init__(self,
                 grid: _Grid,
                 cores: Sequence[torch.Tensor],
                 fixed_sites: Sequence[int],
                 problem: ALSProblem,
                 target: Optional[torch.Tensor],
                 sampler: Optional[SamplingPolicy],
                 solver: LeastSquaresSolver,
                 generator: Optional[torch.Generator]) -> None:
        self._grid = grid
        self._cores = list(cores)
        self._trainable_sites = tuple(site for site in range(len(cores))
                                      if site not in fixed_sites)
        self._problem = problem
        self._target = target
        self._sampler = sampler
        self._solver = solver
        self._generator = generator
        self._generation = None
        self._indices = None
        self._fibers = {}
        self._expressions = {}

        self._labels = tuple(tuple(grid.labels(site)) for site in grid.sites)
        self._batch_label = 1 + max(max(labels) for labels in self._labels)

    @property
    def n_sites(self) -> int:
        """Number of sites in the grid."""
        return len(self._cores)

    @property
    def trainable_sites(self) -> Sequence[int]:
        """Sites eligible for a solve in row-major order."""
        return self._trainable_sites

    @property
    def cores(self) -> Sequence[torch.Tensor]:
        """Current cores in row-major order."""
        return self._cores

    def _contraction(self,
                     site: Optional[int],
                     sampled: bool) -> Tuple[ContractExpression, int]:
        """Caches the contraction path for this set of open indices."""
        key = site, sampled
        if key not in self._expressions:
            labels = []
            shapes = []
            for current, (core, axes) in enumerate(
                    zip(self._cores, self._labels)):
                if current == site:
                    continue
                if sampled:
                    axes = (self._batch_label, *axes[1:])
                    shape = (1, *core.shape[1:])
                else:
                    shape = core.shape
                labels.append(axes)
                shapes.append(shape)

            if sampled:
                output = [self._batch_label]
            else:
                output = [axes[0] for current, axes in enumerate(self._labels)
                          if current != site]
            if site is not None:
                output.extend(self._labels[site][1:])

            subscripts = [opt_einsum.get_symbol(axis) for axis in
                          range(self._batch_label + 1)]
            inputs = [''.join(subscripts[axis] for axis in axes)
                      for axes in labels]
            equation = ','.join(inputs) + '->' + ''.join(
                subscripts[axis] for axis in output)

            path, info = opt_einsum.contract_path(
                equation, *shapes, shapes=True, optimize='greedy')
            expression = opt_einsum.contract_expression(
                equation, *shapes, optimize=path)
            width = max(int(info.largest_intermediate),
                        *(prod(shape) for shape in shapes))
            self._expressions[key] = expression, width
        return self._expressions[key]

    def _contract(self,
                  site: Optional[int] = None,
                  indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Contracts target entries or leaves the active virtual axes open."""
        sites = [current for current in range(self.n_sites)
                 if current != site]
        if not sites:
            shape = () if indices is None else (indices.shape[0],)
            return self._cores[0].new_ones(shape)

        expression, width = self._contraction(site, indices is not None)
        if indices is None:
            return expression(*(self._cores[i] for i in sites),
                              backend='torch')

        # Bound intermediate sizes without changing the selected samples.
        batch_size = max(1, 2 ** 22 // width)
        values = [expression(
            *(self._cores[i].index_select(0, rows[:, i]) for i in sites),
            backend='torch') for rows in indices.split(batch_size)]
        return values[0] if len(values) == 1 else torch.cat(values)

    def _sample_fibers(self, site: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Queries fibers and caches values within a sample generation."""
        if site in self._fibers:
            return self._fibers[site]

        source = self._problem.source
        dims = self._problem.in_dim
        count = self._sampler.n_samples
        indices = self._indices
        external = dims[:site] + dims[site + 1:]
        n_rows = prod(external)
        if count >= n_rows:
            # Use every distinct environment when the budget covers it.
            rows = _unravel_indices(
                torch.arange(n_rows, device=source.device), external)
            indices = torch.cat((rows[:, :site], rows.new_zeros((n_rows, 1)),
                                 rows[:, site:]), dim=1)
        elif indices is None:
            indices = _uniform_indices(dims, count, source.device,
                                       self._generator)

        target = source.fiber(ConfigurationBatch(indices), site)
        if target.shape != (indices.shape[0], dims[site]):
            raise ValueError('`source` should return one scalar per entry')
        if self._sampler.n_reuse_sweeps:
            self._fibers[site] = indices, target
        return indices, target

    def prepare_sweep(self,
                      order: Sequence[int],
                      sweep: int) -> Tuple[Optional[int], bool]:
        """Prepares independent or shared sampling for the next sweep."""
        if self._sampler is None:
            return None, False
        generation = self._sampler.generation(sweep)
        refreshed = generation != self._generation
        if refreshed:
            self._generation = generation
            self._fibers.clear()
            count = self._sampler.n_samples
            if (self._sampler.n_reuse_sweeps and
                    (count < prod(self._problem.in_dim))):
                self._indices = _uniform_indices(
                    self._problem.in_dim, count,
                    self._cores[0].device, self._generator)
        return generation, refreshed

    def update_site(self,
                    site: int,
                    sweep: int,
                    return_record: bool) -> Optional[LocalSolveRecord]:
        """Fits all physical slices of the active core in one local solve."""
        core = self._cores[site]
        if self._sampler is None:
            target = self._target.movedim(site, -1).reshape(
                -1, core.shape[0]).to(core.dtype)
            environment = self._contract(site)
        else:
            indices, target = self._sample_fibers(site)
            environment = self._contract(site, indices)

            # Weight sampled systems as estimates of the full squared loss.
            n_rows = prod(self._problem.in_dim) // core.shape[0]
            weight = sqrt(n_rows / indices.shape[0])
            target = target.to(core.dtype) * weight
            environment = environment * weight

        design = environment.reshape(target.shape[0], prod(core.shape[1:]))
        solution, record = self._solver.solve(
            design, target, site=self._grid.sites[site],
            sweep=sweep, return_record=return_record)
        self._cores[site] = solution.mT.reshape(core.shape)
        return record

    def skip_site(self, site: int) -> None:
        """Leaves a fixed core in place."""
        return None

    def measure_objective(self,
                          problem: ALSProblem) -> Tuple[
                              torch.Tensor, torch.Tensor]:
        """Measures the dense or independent sampled objective."""
        if self._sampler is None:
            approximation = self._contract()
            return problem._objective_error(approximation, self._target)
        approximation = self._contract(indices=problem._evaluation_indices)
        return problem.evaluation_error(approximation)

    def snapshot(self) -> Sequence[torch.Tensor]:
        """Copies the current cores for optional best-state selection."""
        return tuple(core.clone() for core in self._cores)

    def restore(self, cores: Sequence[torch.Tensor]) -> None:
        """Restores a previous state in row-major order."""
        self._cores = list(cores)


class TGALS:  # MARK: TGALS
    """
    Fits an open tensor grid by alternating one-site least squares.

    Each local design contracts the other cores, leaving the active virtual
    ranks open. A single design matrix serves all the physical slices of the
    active core. Exact fits use all entries. Uniform sampled fits select
    external configurations and query only their complete active fibers.

    Parameters
    ----------
    source : torch.Tensor, TensorGrid or BaseSource
        Scalar discrete tensor in row-major order. Wrap indexed callables
        with :class:`~tensorkrowch.decompositions.CallableTensorSource`.
    shape : tuple[int, int], optional
        Number of rows and columns. Required unless ``source`` is a
        :class:`~tensorkrowch.formats.TensorGrid`.
    out_device : str or torch.device or None, optional
        Device where finalized cores are stored. Defaults to ``'cpu'``.
        ``None`` keeps cores on the source device.

    Examples
    --------
    >>> target = torch.ones(2, 3, dtype=torch.float64)
    >>> result = tk.decompositions.TGALS(target, shape=(1, 2)).fit(rank=1)
    >>> torch.allclose(result.contract_dense(), target)
    True
    """

    def __init__(self,
                 source: Union[torch.Tensor, TensorGrid, BaseSource],
                 *,
                 shape: Optional[Tuple[int, int]] = None,
                 out_device: Optional[
                     Union[str, torch.device]] = 'cpu') -> None:
        self._source, self._grid = _grid_source(source, shape)
        self._out_device = None if out_device is None else torch.device(
            out_device)

    @property
    def source(self) -> BaseSource:
        """Scalar discrete source evaluated in row-major site order."""
        return self._source

    @property
    def shape(self) -> Tuple[int, int]:
        """Number of rows and columns in the approximation."""
        return self._grid.shape

    @property
    def in_dim(self) -> Tuple[int, ...]:
        """Physical dimensions of the source in row-major order."""
        return self._source.in_dim

    @property
    def out_device(self) -> Optional[torch.device]:
        """Device where finalized cores are stored."""
        return self._out_device

    def _fixed_cores(self,
                     fixed_cores: Optional[_FixedGrid]) -> Tuple[
                         Optional[torch.Tensor], ...]:
        """Validates and flattens the optional grid of fixed core values."""
        if fixed_cores is None:
            return (None,) * self._grid.n_sites
        if isinstance(fixed_cores, (str, bytes)) or \
                not isinstance(fixed_cores, Sequence):
            raise TypeError(
                '`fixed_cores` should be a grid of tensors or None')
        if len(fixed_cores) != self.shape[0]:
            raise ValueError('`fixed_cores` should have the grid shape')
        for row in fixed_cores:
            if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
                raise TypeError('`fixed_cores` should contain rows of cores')
            if len(row) != self.shape[1]:
                raise ValueError('`fixed_cores` should have the grid shape')
        flat = tuple(core for row in fixed_cores for core in row)
        if any((core is not None) and not isinstance(core, torch.Tensor)
               for core in flat):
            raise TypeError('`fixed_cores` entries should be tensors or None')
        return flat

    def _initial_cores(self,
                       rank: Optional[Union[int, _RankGrid]],
                       initial_cores: Optional[_InitialGrid],
                       fixed: Sequence[Optional[torch.Tensor]],
                       init_damping: float,
                       reference: torch.Tensor,
                       generator: Optional[torch.Generator]) -> Tuple[
                           torch.Tensor, ...]:
        """Prepares trainable cores while retaining fixed core values."""
        ranks = None if rank is None else self._grid.ranks(rank)
        initial = None
        if initial_cores is not None:
            initial = (initial_cores if isinstance(initial_cores, TensorGrid)
                       else TensorGrid(initial_cores))
            if (initial.shape != self.shape) or (
                    tuple(dim for row in initial.in_dim for dim in row)
                    != self.in_dim):
                raise ValueError(
                    '`initial_cores` should match the grid and source sizes')
            if (ranks is not None) and (ranks != initial.rank):
                raise ValueError('`initial_cores` should have the given ranks')
            ranks = initial.rank
        elif ranks is None:
            raise ValueError('`rank` is required without `initial_cores`')

        dtype = reference.dtype
        for core in fixed:
            if core is not None:
                if not (core.is_floating_point() or core.is_complex()):
                    raise TypeError(
                        '`fixed_cores` should have floating or complex dtype')
                dtype = torch.promote_types(dtype, core.dtype)
        if initial is not None:
            dtype = torch.promote_types(dtype, initial.dtype)

        device = reference.device
        shapes = [self._grid.core_shape(site, dim, ranks)
                  for site, dim in zip(self._grid.sites, self.in_dim)]
        for core, shape in zip(fixed, shapes):
            if (core is not None) and (core.shape != shape):
                raise ValueError(
                    '`fixed_cores` should match physical and virtual sizes')

        if initial is None:
            cores = [torch.randn(
                shape, dtype=dtype, device=device, generator=generator)
                if core is None else core.to(
                    device=device, dtype=dtype, copy=True)
                for shape, core in zip(shapes, fixed)]
        else:
            effective = (core for row in initial._effective_cores()
                         for core in row)
            cores = [(start if core is None else core).to(
                device=device, dtype=dtype, copy=True)
                for start, core in zip(effective, fixed)]

        if init_damping:
            # Each free endpoint contributes one factor to the contraction.
            for source, source_axis, target, target_axis in \
                    self._grid.connections:
                if (fixed[source] is None) and (fixed[target] is None):
                    dimension = cores[source].shape[source_axis]
                    weights = torch.arange(
                        1, dimension + 1, dtype=cores[source].real.dtype,
                        device=device).pow(-init_damping)
                    for site, axis in ((source, source_axis),
                                       (target, target_axis)):
                        shape = [1] * cores[site].ndim
                        shape[axis] = dimension
                        cores[site] = cores[site] * weights.reshape(shape)
        return tuple(cores)

    def fit(self,
            rank: Optional[Union[int, _RankGrid]] = None,
            *,
            initial_cores: Optional[_InitialGrid] = None,
            fixed_cores: Optional[_FixedGrid] = None,
            init_damping: float = 0.,
            sampler: Optional[SamplingPolicy] = None,
            solver: Optional[LeastSquaresSolver] = None,
            convergence: Optional[ConvergencePolicy] = None,
            generator: Optional[torch.Generator] = None,
            collect_metrics: bool = False,
            verbose: Union[bool, int] = 0) -> TGDecomposition:
        r"""
        Fits a grid by row-major sweeps, reversing order on odd sweeps.

        A supplied initialization is copied. Otherwise, each free core is
        drawn from a standard normal distribution at the specified ranks.
        Positive ``init_damping`` multiplies components along each link
        between free cores by :math:`j^{-\alpha}` at both endpoints, with
        :math:`j=1,\ldots,r` and :math:`\alpha` the damping exponent.

        Parameters
        ----------
        rank : int or tuple of two sequences of sequences of int, optional
            Shared rank or horizontal and vertical rank grids. Required
            without ``initial_cores``; otherwise, ranks must match it.
        initial_cores : TensorGrid or nested sequence of tensors, optional
            Initial grid with matching physical dimensions and ranks.
        fixed_cores : sequence of sequences of torch.Tensor or None, optional
            One entry per site. Tensor entries override the corresponding
            initialization and the fit retains their values.
        init_damping : float, optional
            Finite non-negative exponent for random cores. Defaults to zero.
            With ``initial_cores`` the exponent must be zero.
        sampler : SamplingPolicy, optional
            Uniform fiber sampling, with optional reuse across sweeps.
            If the budget covers every configuration outside an active
            site, its external rows are enumerated once per draw.
            ``None`` fits the complete tensor. Sampled contractions select
            physical slices before contracting (``zipup=False``).
        solver : LeastSquaresSolver, optional
            Local least-squares solver. Defaults to the shared unregularized
            solver.
        convergence : ConvergencePolicy, optional
            Sweep and stopping policy. Defaults to ten sweeps. Sampled fits
            prepare an independent set of evaluation entries.
        generator : torch.Generator, optional
            Generator for initialization and sampling on the source device.
        collect_metrics : bool, optional
            Whether to retain local solve and sweep metrics. Defaults to
            ``False``.
        verbose : bool or int, optional
            Console verbosity from 0 (silent) to 3 (most detailed).

        Returns
        -------
        TGDecomposition
            Grid approximation with fit metadata and optional metrics.
        """
        if isinstance(init_damping, bool) or not isinstance(
                init_damping, (int, float)):
            raise TypeError('`init_damping` should be a number')
        if not isfinite(init_damping) or (init_damping < 0):
            raise ValueError(
                '`init_damping` should be finite and non-negative')
        if (initial_cores is not None) and init_damping:
            raise ValueError('`init_damping` requires random initialization')
        if (generator is not None) and not isinstance(
                generator, torch.Generator):
            raise TypeError('`generator` should be a torch.Generator or None')
        if not isinstance(collect_metrics, bool):
            raise TypeError('`collect_metrics` should be bool type')
        if sampler is not None:
            if not isinstance(sampler, SamplingPolicy):
                raise TypeError('`sampler` should be a SamplingPolicy or None')
            if (sampler.method != 'uniform') or sampler.zipup:
                raise ValueError(
                    'TG-ALS requires uniform sampling with `zipup=False`')
        if solver is None:
            solver = LeastSquaresSolver()
        elif not isinstance(solver, LeastSquaresSolver):
            raise TypeError('`solver` should be LeastSquaresSolver type')
        if convergence is None:
            convergence = ConvergencePolicy()
        elif not isinstance(convergence, ConvergencePolicy):
            raise TypeError('`convergence` should be ConvergencePolicy type')
        verbosity = _normalize_verbosity(verbose)

        fixed = self._fixed_cores(fixed_cores)
        fixed_sites = tuple(site for site, core in enumerate(fixed)
                            if core is not None)
        sampled = sampler is not None
        problem = ALSProblem(source=self._source, sampled=sampled)
        if sampled:
            target = None
            dtype = self._source.dtype
            if dtype is None:
                indices = torch.zeros(
                    (1, self._grid.n_sites), dtype=torch.long,
                    device=self._source.device)
                reference = self._source.evaluate(ConfigurationBatch(indices))
                if reference.shape != (1,):
                    raise ValueError(
                        '`source` should return one scalar per entry')
            else:
                reference = torch.empty(
                    (), dtype=dtype, device=self._source.device)
        else:
            target = self._source.contract_dense()
            if target.shape != self.in_dim:
                raise ValueError('`source` should return one scalar per entry')
            if not torch.isfinite(target).all():
                raise ValueError('`source` should contain only finite values')
            reference = target
        if not (reference.is_floating_point() or reference.is_complex()):
            raise TypeError('`source` should have floating or complex values')
        if (generator is not None) and (
                torch.device(generator.device) != reference.device):
            raise ValueError('`generator` should share the source device')

        cores = self._initial_cores(
            rank, initial_cores, fixed, init_damping, reference, generator)
        backend = _TGALSBackend(self._grid, cores, fixed_sites, problem,
                                target, sampler, solver, generator)

        phase = 'TG-ALS'
        observer = _resolve_observer(verbosity, None) if verbosity else None
        sampling = 'uniform' if sampled else 'exact'
        if observer is not None:
            observer.emit(DecompositionEvent(
                name='start', phase=phase, values={
                    'sites': len(cores), 'in_dim': self.in_dim,
                    'sampling': sampling,
                    'max_sweeps': convergence.max_sweeps,
                    'sweep_direction': 'alternating',
                }))
        fitted = ALSSweepDriver().fit(
            problem, backend, convergence, observer=observer,
            collect_metrics=collect_metrics or bool(verbosity), phase=phase,
            sweep_direction='alternating', generator=generator)

        cores = fitted.cores
        if self._out_device is not None:
            cores = tuple(core.to(self._out_device) for core in cores)
        result = TGDecomposition(
            self._grid.rows(cores), metrics=fitted.metrics, metadata={
                'algorithm': 'tg_als',
                'initialization': ('random' if initial_cores is None else
                                   'cores'),
                'init_damping': float(init_damping),
                'converged': fitted.converged,
                'keep_best': convergence.keep_best,
                'stop_reason': fitted.stop_reason,
                'n_sweeps': fitted.n_sweeps,
                'sweep_direction': 'alternating',
                'fixed_sites': [self._grid.sites[site]
                                for site in fixed_sites],
                'sampling': sampling,
                'n_samples': sampler.n_samples if sampled else None,
                'sampler': asdict(sampler) if sampled else None,
                'error_evaluation': problem.evaluation_info,
            })
        if observer is not None:
            _report_als_result(result, observer, phase, cores=cores)
        return result


def tg_als(source: Union[torch.Tensor, TensorGrid, BaseSource],
           rank: Optional[Union[int, _RankGrid]] = None,
           *,
           shape: Optional[Tuple[int, int]] = None,
           out_device: Optional[Union[str, torch.device]] = 'cpu',
           **kwargs) -> TGDecomposition:
    """
    Fits an open tensor grid by alternating least squares.

    Parameters
    ----------
    source : torch.Tensor, TensorGrid or BaseSource
        Scalar discrete tensor in row-major order.
    rank : int or tuple of two sequences of sequences of int, optional
        Shared rank or horizontal and vertical rank grids.
    shape : tuple[int, int], optional
        Number of rows and columns. Required unless ``source`` is a tensor
        grid.
    out_device : str or torch.device or None, optional
        Device for finalized cores. Defaults to ``'cpu'``. ``None`` retains
        the source device.
    **kwargs
        Additional arguments for :meth:`TGALS.fit`.

    Returns
    -------
    TGDecomposition
        Grid approximation with fit metadata and optional metrics.

    Examples
    --------
    >>> tensor = torch.ones(2, 2, dtype=torch.float64)
    >>> result = tk.decompositions.tg_als(tensor, rank=1, shape=(1, 2))
    >>> torch.allclose(result.contract_dense(), tensor)
    True
    """
    engine = TGALS(source, shape=shape, out_device=out_device)
    return engine.fit(rank, **kwargs)


__all__ = ['TGALS', 'tg_als']
