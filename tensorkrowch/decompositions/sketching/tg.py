"""Recursive sketching with serial boundary propagation on a tensor grid."""

from dataclasses import dataclass, replace
from math import prod
from typing import Any, Callable, List, Mapping, Optional, Protocol
from typing import Sequence, Tuple, Union

import torch
from torch.nn.functional import pad

from tensorkrowch.formats.formats1d import _canonicalize_cores
from tensorkrowch.formats.formats2d import TensorGrid, _Grid
from tensorkrowch.utils import truncated_svd

from tensorkrowch.decompositions._runtime import Device, _RuntimePolicy
from tensorkrowch.decompositions._utils import (_grid_source,
                                               _normalize_positive_int)
from tensorkrowch.decompositions.als.sampling import SamplingPolicy
from tensorkrowch.decompositions.als.tg import TGALS
from tensorkrowch.decompositions.metrics import ErrorRecord, TruncationRecord
from tensorkrowch.decompositions.observers import _resolve_observer
from tensorkrowch.decompositions.results import TGDecomposition
from tensorkrowch.decompositions.sketching.base import _SketchingFitContext
from tensorkrowch.decompositions.sketching.phi import PhiOperator
from tensorkrowch.decompositions.sketching.regions import (
    RegionSketch, SiteRegion, _SamplePool)
from tensorkrowch.decompositions.sketching.specs import (
    _OutputSpec, _SketchingFitSpec)
from tensorkrowch.decompositions.sources import (BaseSource,
                                                 CallableTensorSource,
                                                 ConfigurationBatch)
from tensorkrowch.decompositions.sources.base import _discrete_indices


_Site = Tuple[int, int]
_Rank = Tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]
_FixedCores = Sequence[Sequence[Optional[torch.Tensor]]]
_Context = Optional[Mapping[str, Any]]


class GridOpener(Protocol):  # MARK: GridOpener
    """Solves a local grid while retaining supplied boundary cores."""

    def open(self, target: PhiOperator, rank: _Rank, *,
             shape: _Site, fixed_cores: Optional[_FixedCores] = None,
             context: _Context = None) -> TensorGrid:
        """
        Fits a local grid in the original target axis order.

        Parameters
        ----------
        target : PhiOperator
            Scalar target indexed by one axis per local site, in row order.
            Strategies can query selected entries or fibers, or materialize
            the complete local tensor.
        rank : tuple of sequences
            Prescribed horizontal and vertical ranks of the local grid.
        shape : tuple[int, int]
            Local number of rows and columns.
        fixed_cores : sequence of sequences, optional
            One entry per local site. ``None`` marks a free core.
        context : mapping, optional
            Per-opening execution settings and metadata. In TGRSS, includes
            the global ``site``, regional ``layout`` (with ``'A'`` for the
            center), ``incoming`` boundary directions, ``sketch_samples``,
            ``generator``, ``batch_size`` and ``collect_metrics``.

        Returns
        -------
        TensorGrid
            Local cores on the source device, with any factors absorbed and
            fixed cores preserved. A
            :class:`~tensorkrowch.decompositions.TGDecomposition` may carry
            local fit diagnostics.
        """


class ALSGridOpener:  # MARK: ALSGridOpener
    """
    Opens local grids with :class:`~tensorkrowch.decompositions.TGALS`.

    Parameters
    ----------
    fit_options : mapping, optional
        Options for :meth:`~tensorkrowch.decompositions.TGALS.fit`. The
        ``sampler`` controls the sample budget when fitting by fibers.
    max_elements : int, optional
        Upper limit on the number of entries in a materialized local tensor.
        Defaults to ``65536``. A sampling policy selects the fiber path when
        its sample count is smaller than the number of entries.

    Examples
    --------
    >>> opener = tk.decompositions.ALSGridOpener({'init_damping': 0.5})
    >>> opener.fit_options['init_damping']
    0.5
    """

    def __init__(self,
                 fit_options: Optional[Mapping[str, Any]] = None, *,
                 max_elements: int = 65536) -> None:
        if fit_options is None:
            fit_options = {}
        if not isinstance(fit_options, Mapping):
            raise TypeError('`fit_options` should be a mapping or None')
        reserved = {'rank', 'fixed_cores', 'initial_cores', 'generator',
                    'collect_metrics'}
        overlap = reserved.intersection(fit_options)
        if overlap:
            raise ValueError(
                f'`fit_options` should not override {sorted(overlap)}')

        self.fit_options = dict(fit_options)
        self.max_elements = _normalize_positive_int(
            max_elements, 'max_elements')

    def open(self, target: PhiOperator, rank: _Rank, *,
             shape: _Site, fixed_cores: Optional[_FixedCores] = None,
             context: _Context = None) -> TGDecomposition:
        """Fits using the exact or sampled TGALS workflow."""
        context = {} if context is None else context
        options = self.fit_options.copy()
        sampler = options.pop('sampler', None)
        if sampler is not None and not isinstance(sampler, SamplingPolicy):
            raise TypeError('`sampler` should be SamplingPolicy type or None')

        size = prod(target.shape)
        batch_size = context.get('batch_size', 4096)
        if (size <= self.max_elements) and (
                (sampler is None) or (size <= sampler.n_samples)):
            source = target.materialize(batch_size=batch_size)
            sampler = None
        else:
            if sampler is None:
                samples = max(1, self.max_elements // max(target.shape))
                sampler = SamplingPolicy(samples, n_reuse_sweeps=4)
            source = CallableTensorSource(
                target.evaluate, in_dim=target.shape,
                device=target.source.device, dtype=target.source.dtype,
                batch_size=batch_size)

        return TGALS(source, shape=shape, out_device=None).fit(
            rank, fixed_cores=fixed_cores,
            initial_cores=context.get('initial_cores'),
            sampler=sampler, generator=context.get('generator'),
            collect_metrics=context.get('collect_metrics', False),
            **options)


class CallableGridOpener:  # MARK: CallableGridOpener
    """
    Adapts a callable to the grid-opening protocol.

    Parameters
    ----------
    opener : callable
        Receives the arguments of :meth:`GridOpener.open` and returns a
        :class:`~tensorkrowch.formats.TensorGrid`, optionally with fit records.
    """

    def __init__(self, opener: Callable[..., TensorGrid]) -> None:
        if not callable(opener):
            raise TypeError('`opener` should be callable')
        self.opener = opener

    def open(self, target: PhiOperator, rank: _Rank, *,
             shape: _Site, fixed_cores: Optional[_FixedCores] = None,
             context: _Context = None) -> TensorGrid:
        """Delegates the local factorization to the supplied callable."""
        return self.opener(target, rank, shape=shape, fixed_cores=fixed_cores,
                           context=context)


@dataclass(frozen=True)
class _GridProblem:
    """Stores regional coordinates and corresponding ranks for one site."""

    site: _Site
    layout: Tuple[Tuple[str, ...], ...]
    center: _Site
    grid: _Grid
    components: tuple
    rank: _Rank


@dataclass(frozen=True)
class _Boundary:
    """Identifies fixed positions on one side of a local grid."""

    direction: str
    cores: Mapping[_Site, torch.Tensor]


def _compress_boundary(cores: List[torch.Tensor],
                       ranks: Sequence[int],
                       axis: int,
                       site: int,
                       records: Optional[List[TruncationRecord]]
                       ) -> List[torch.Tensor]:
    """Rounds a padded boundary chain with per-cut target ranks."""
    if not ranks:
        return cores

    # Group physical and radial legs as the physical mode of a TT.
    order = (2, 0, 1, 3, 4) if axis == 1 else (1, 0, 2, 4, 3)
    inverse = tuple(order.index(i) for i in range(len(order)))
    grouped = [core.permute(order) for core in cores]
    chain = [core.flatten(1, -2) for core in grouped]
    if tuple(core.shape[-1] for core in chain[:-1]) == tuple(ranks):
        return cores

    chain, _ = _canonicalize_cores(chain, orth_center=0, renormalize=False)
    for index, rank in enumerate(ranks):
        core = chain[index]
        matrix = core.reshape(-1, core.shape[-1])
        decomposition = truncated_svd(
            matrix, rank=rank, return_info=records is not None)
        u, s, vh = decomposition[:3]
        if records is not None:
            record = TruncationRecord.from_svd_info(
                decomposition[3], site=site)
            records.append(replace(record, phase='boundary'))

        # Keep the specified interface even if the matrix has fewer modes.
        missing = rank - s.shape[-1]
        remainder = s.unsqueeze(-1) * vh
        chain[index] = pad(u, (0, missing)).reshape(*core.shape[:-1], rank)
        chain[index + 1] = torch.einsum(
            'ab,bpr->apr', pad(remainder, (0, 0, 0, missing)),
            chain[index + 1])

    return [
        core.reshape(core.shape[0], *group.shape[1:-1], core.shape[-1])
        .permute(inverse)
        for core, group in zip(chain, grouped)]


class _GridSweep:  # MARK: _GridSweep
    """Builds local problems and propagates their boundaries in one fit."""

    def __init__(self, source: BaseSource, grid: _Grid, rank: _Rank,
                 samples: torch.Tensor, max_rank: Optional[int],
                 opener: GridOpener, context: _SketchingFitContext) -> None:
        self.source = source
        self.grid = grid
        self.rank = rank
        self.samples = samples
        self.max_rank = max_rank
        self.opener = opener
        self.context = context

        self._pool = _SamplePool(samples)
        self._outputs = _OutputSpec((), grid.n_sites)
        self._problems = {}
        self._cores = [[None for _ in range(grid.shape[1])]
                       for _ in range(grid.shape[0])]
        self.visit_order = []
        self.moves = []
        self.local_info = []

    def _problem(self, site: _Site) -> _GridProblem:
        if site in self._problems:
            return self._problems[site]

        row, col = site
        n_rows, n_cols = self.grid.shape
        row_parts = (range(row), range(row, row + 1), range(row + 1, n_rows))
        col_parts = (range(col), range(col, col + 1), range(col + 1, n_cols))
        rows = tuple((part, name) for part, name in zip(
            row_parts, ('U', '', 'D')) if part)
        columns = tuple((part, name) for part, name in zip(
            col_parts, ('L', '', 'R')) if part)
        layout = tuple(tuple(a + b or 'A' for _, b in columns)
                       for _, a in rows)
        local = _Grid((len(rows), len(columns)))
        center = (int(row > 0), int(col > 0))

        # The center uses its full basis, while regions use sketch rows.
        components = []
        for i, j in local.sites:
            if (i, j) == center:
                linear = self.grid.index(site)
                values = torch.arange(self.source.in_dim[linear],
                                      device=self.source.device)
                components.append((linear, values))
            else:
                region = SiteRegion(tuple(r * n_cols + c
                                          for r in rows[i][0]
                                          for c in columns[j][0]))
                components.append(self._pool.restrict(region))

        # An edge represents the product of global ranks crossed by its cut.
        h_global, v_global = self.rank
        horizontal = tuple(tuple(
            prod(h_global[r][part[-1]] for r in row_part)
            for part, _ in columns[:-1]) for row_part, _ in rows)
        vertical = tuple(tuple(
            prod(v_global[row_part[-1]][c] for c in col_part)
            for col_part, _ in columns) for row_part, _ in rows[:-1])
        if self.max_rank is not None:
            a, b = center
            horizontal = tuple(tuple(
                size if i == a else min(size, self.max_rank)
                for size in line) for i, line in enumerate(horizontal))
            vertical = tuple(tuple(
                size if j == b else min(size, self.max_rank)
                for j, size in enumerate(line)) for line in vertical)

        problem = _GridProblem(site, layout, center, local,
                               tuple(components), (horizontal, vertical))
        self._problems[site] = problem
        return problem

    def _solve(self, problem: _GridProblem,
               vertical: Optional[_Boundary],
               horizontal: Optional[_Boundary]) -> TensorGrid:
        fixed = [[None for _ in range(problem.grid.shape[1])]
                 for _ in range(problem.grid.shape[0])]
        incoming = []
        # The horizontal boundary owns the common corner on the serial path.
        for boundary in (vertical, horizontal):
            if boundary is not None:
                incoming.append(boundary.direction)
                for (row, col), core in boundary.cores.items():
                    fixed[row][col] = core

        target = PhiOperator(self.source, problem.components, self._outputs,
                             input_kind='indices')
        context = {
            'site': problem.site,
            'layout': problem.layout,
            'incoming': tuple(incoming),
            'sketch_samples': self.samples.reshape(-1, *self.grid.shape),
            'generator': self.context.generator,
            'batch_size': self.context.spec.batch_size,
            'collect_metrics': self.context.collect_metrics,
        }
        previous = self.source.evaluation_stats
        row, col = problem.site
        site_id = self.grid.index(problem.site)
        with self.context.phase('local_opening', site=site_id):
            result = self.opener.open(
                target, problem.rank, shape=problem.grid.shape,
                fixed_cores=tuple(tuple(line) for line in fixed),
                context=context)
        self._validate_opening(problem, target, fixed, result)

        local_row, local_col = problem.center
        core = result.cores[local_row][local_col]
        self._cores[row][col] = core
        self.visit_order.append(problem.site)
        self.context.complete(site_id, core, self.grid.n_sites)

        if self.context.collect_metrics:
            stats = self.source.evaluation_stats.delta(previous)
            self.context.metrics.evaluations.append(stats)
            info = {'site': problem.site, 'phi_shape': target.shape,
                    'materialized': target.tensor is not None,
                    'source_points': stats.requested_points}
            if isinstance(result, TGDecomposition):
                info['fit'] = result.as_info()
            self.local_info.append(info)

        return result

    @staticmethod
    def _validate_opening(problem: _GridProblem, target: PhiOperator,
                          fixed: _FixedCores, result: TensorGrid) -> None:
        if not isinstance(result, TensorGrid):
            raise TypeError('The `grid_opener` should return a TensorGrid')
        if (result.shape != problem.grid.shape) or \
                (tuple(dim for row in result.in_dim for dim in row) !=
                 target.shape) or (result.rank != problem.rank):
            raise ValueError(
                'Opening should preserve local dimensions and ranks')
        if result.factors is not None:
            raise ValueError(
                'Opening should return cores with absorbed factors')
        if result.device != target.source.device:
            raise ValueError('Opening should remain on the source device')
        if any((fixed[i][j] is not None) and not torch.equal(
                result.cores[i][j], fixed[i][j])
               for i, j in problem.grid.sites):
            raise ValueError('Opening should preserve all `fixed_cores`')

    def _absorb(self, old: _GridProblem, result: TensorGrid,
                target: RegionSketch, axis: int) -> torch.Tensor:
        """Absorbs neighboring cores selected on the target region rows."""
        selected = []
        cores = result.cores
        for (i, j), component in zip(old.grid.sites, old.components):
            core = cores[i][j]
            if isinstance(component, RegionSketch):
                if not target.region.contains(component.region):
                    continue
                recursion = component.recursive_projector(target)
                values = recursion.apply(core)
            else:
                site, _ = component
                if not target.region.contains(site):
                    continue
                ids = self._pool.values(site).index_select(
                    0, target.representative_row_ids)
                values = core.index_select(0, ids)
            selected.append(old.grid.pad(values, (i, j)))

        # Parallel legs follow the order of source rows or columns.
        if len(selected) == 1:
            return selected[0]
        if axis == 1:
            merged = torch.einsum('xluad,xavrs->xluvrds', *selected)
            return merged.flatten(2, 3).flatten(4, 5)

        merged = torch.einsum('xlura,xmavd->xlmurvd', *selected)
        return merged.flatten(1, 2).flatten(3, 4)

    def _move(self, old: _GridProblem, result: TensorGrid,
              new: _GridProblem, axis: int) -> _Boundary:
        forward = new.site[axis] > old.site[axis]
        edge = 0 if forward else new.grid.shape[axis] - 1
        positions = [site for site in new.grid.sites if site[axis] == edge]

        if axis == 1:
            ranks = [new.rank[1][r][c] for r, c in positions[:-1]]
            direction = 'L' if forward else 'R'
        else:
            ranks = [new.rank[0][r][c] for r, c in positions[:-1]]
            direction = 'U' if forward else 'D'

        self.moves.append((old.site, new.site, direction))
        site = self.grid.index(old.site)
        records = (self.context.metrics.truncations
                   if self.context.collect_metrics else None)
        with self.context.phase('boundary.propagate', site=site):
            padded = [self._absorb(
                old, result, new.components[new.grid.index(position)], axis)
                for position in positions]
            padded = _compress_boundary(padded, ranks, axis, site, records)
            cores = {position: core.reshape(new.grid.core_shape(
                position, core.shape[0], new.rank))
                for position, core in zip(positions, padded)}

        return _Boundary(direction, cores)

    def _row(self, row: int, anchor_col: int,
             vertical: Sequence[Optional[_Boundary]]
             ) -> List[Tuple[_GridProblem, TensorGrid]]:
        n_cols = self.grid.shape[1]
        solved = [None] * n_cols
        anchor = self._problem((row, anchor_col))
        solved[anchor_col] = (anchor, self._solve(
            anchor, vertical[anchor_col], None))

        for direction, stop in ((1, n_cols), (-1, -1)):
            problem, result = solved[anchor_col]
            for col in range(anchor_col + direction, stop, direction):
                neighbor = self._problem((row, col))
                boundary = self._move(problem, result, neighbor, axis=1)
                problem = neighbor
                result = self._solve(problem, vertical[col], boundary)
                solved[col] = problem, result

        return solved

    def run(self, center: _Site) -> List[List[torch.Tensor]]:
        """Solves the central row and moves outward one row at a time."""
        row, col = center
        n_rows, n_cols = self.grid.shape
        middle = self._row(row, col, [None] * n_cols)
        for direction, stop in ((1, n_rows), (-1, -1)):
            solved = middle
            for next_row in range(row + direction, stop, direction):
                vertical = [
                    self._move(problem, result, self._problem((next_row, c)),
                               axis=0)
                    for c, (problem, result) in enumerate(solved)]
                solved = self._row(next_row, col, vertical)
        return self._cores


class TGRSS:  # MARK: TGRSS
    """
    Fits a tensor grid from correlated discrete sketch samples.

    Each local objective uses one physical coordinate and the distinct
    sketch configurations of surrounding regions. A configurable opener
    solves a grid of up to three rows and columns. Movement absorbs a row
    or column of those cores into the neighboring site's incoming boundary.

    Parameters
    ----------
    source : torch.Tensor, BaseSource or TensorGrid
        Discrete scalar tensor. Axes or inputs are ordered by row, then column.
    shape : tuple[int, int], optional
        Number of rows and columns. Inferred for a ``TensorGrid`` source.
    out_device : str or torch.device, optional
        Output device. Defaults to CPU. With ``None``, keep the source device.

    Examples
    --------
    >>> source = torch.ones(2, 3)
    >>> samples = torch.cartesian_prod(torch.arange(2), torch.arange(3))
    >>> result = tk.decompositions.TGRSS(source, shape=(1, 2)).fit(
    ...     samples, rank=1, generator=torch.Generator().manual_seed(5))
    >>> torch.allclose(source, result.contract_dense())
    True
    """

    def __init__(self, source: Union[torch.Tensor, BaseSource, TensorGrid], *,
                 shape: Optional[_Site] = None,
                 out_device: Device = 'cpu') -> None:
        self._source, self._grid = _grid_source(source, shape)
        self._runtime = _RuntimePolicy(
            device=self._source.device, out_device=out_device)

    @property
    def source(self) -> BaseSource:
        """Returns the scalar tensor source."""
        return self._source

    @property
    def shape(self) -> _Site:
        """Returns the number of rows and columns."""
        return self._grid.shape

    def fit(self, sketch_samples: Union[torch.Tensor, ConfigurationBatch],
            rank: Union[int, _Rank], *,
            center: Optional[_Site] = None,
            grid_opener: Optional[GridOpener] = None,
            max_boundary_rank: Optional[int] = None,
            batch_size: int = 4096,
            generator: Optional[torch.Generator] = None,
            verbose: Union[bool, int] = 0,
            collect_metrics: bool = False) -> TGDecomposition:
        """
        Solves a single center and propagates the local boundaries outward.

        Parameters
        ----------
        sketch_samples : torch.Tensor or ConfigurationBatch
            Discrete rows of shape ``(n_samples, n_rows * n_cols)`` in
            row-major order. A tensor may also have explicit grid axes of
            shape ``(n_samples, n_rows, n_cols)``.
        rank : int or tuple of sequences
            Uniform rank or horizontal and vertical rank matrices.
        center : tuple[int, int], optional
            Starting ``(row, col)``. Defaults to the central site, taking the
            smaller index on an axis with even length.
        grid_opener : GridOpener, optional
            Strategy for each local factorization. Defaults to
            :class:`ALSGridOpener`.
        max_boundary_rank : int, optional
            Caps the ranks between neighboring boundary cores. ``None`` uses
            the full product of the corresponding grid ranks.
        batch_size : int, optional
            Maximum number of local entries per source batch for the default
            opener.
        generator : torch.Generator, optional
            Generator for the default opener's initialization and sampling.
        verbose : bool or int, optional
            Progress verbosity.
        collect_metrics : bool, optional
            Retains local diagnostics, source queries and boundary discards.
            Also evaluates global reconstruction on the sketch samples.

        Returns
        -------
        TGDecomposition
            Grid with the prescribed ranks and optional fit records.
        """
        ranks = self._grid.ranks(rank)
        if center is None:
            center = tuple((size - 1) // 2 for size in self._grid.shape)
        elif not isinstance(center, (tuple, list)) or len(center) != 2 or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in center):
            raise TypeError('`center` should contain two integer coordinates')
        if not all(0 <= value < size
                   for value, size in zip(center, self._grid.shape)):
            raise ValueError('`center` should be inside the grid')
        center = tuple(center)
        if max_boundary_rank is not None:
            _normalize_positive_int(max_boundary_rank, 'max_boundary_rank')
        if grid_opener is None:
            grid_opener = ALSGridOpener()
        if not callable(getattr(grid_opener, 'open', None)):
            raise TypeError('`grid_opener` should implement GridOpener')
        if (generator is not None) and not isinstance(
                generator, torch.Generator):
            raise TypeError(
                '`generator` should be torch.Generator type or None')

        if isinstance(sketch_samples, torch.Tensor):
            if (sketch_samples.ndim == 3) and (
                    sketch_samples.shape[1:] == self.shape):
                sketch_samples = sketch_samples.flatten(1)
            sketch_samples = ConfigurationBatch(sketch_samples)
        if not isinstance(sketch_samples, ConfigurationBatch):
            raise TypeError(
                '`sketch_samples` should be a tensor or ConfigurationBatch')
        samples = _discrete_indices(
            sketch_samples, self.source.in_dim, self.source.device)
        spec = _SketchingFitSpec(batch_size=batch_size, verbose=verbose,
                                 collect_metrics=collect_metrics)
        observer = _resolve_observer(spec.verbosity, None)
        context = _SketchingFitContext(
            spec, self._runtime, generator=generator, observer=observer)
        context.emit('start', values={'n_sites': self._grid.n_sites})

        with context.phase('total'):
            sweep = _GridSweep(self.source, self._grid, ranks, samples,
                               max_boundary_rank, grid_opener, context)
            cores = sweep.run(center)
            metadata = {
                'algorithm': 'tg_rss',
                'center': center,
                'max_boundary_rank': max_boundary_rank,
                'visit_order': tuple(sweep.visit_order),
            }
            if collect_metrics:
                metadata['moves'] = tuple(sweep.moves)
                metadata['local_openings'] = tuple(sweep.local_info)
            result = TGDecomposition(
                cores, metrics=context.metrics, metadata=metadata)
            if collect_metrics:
                self._measure_error(result, samples, batch_size)
            result = result.to(device=self._runtime.out_device)

        context.emit('summary', values={
            'n_sites': self._grid.n_sites, 'rank': result.rank})
        if observer is not None:
            observer.close(context.metrics)
        return result

    def _measure_error(self, result: TGDecomposition, samples: torch.Tensor,
                       batch_size: int) -> None:
        """Records the global sample residual in bounded batches."""
        residuals, target_norms = [], []
        for batch in samples.split(batch_size):
            target = self.source.evaluate(ConfigurationBatch(batch))
            values = result.evaluate(batch)
            residuals.append((values - target).abs().square().sum())
            target_norms.append(target.abs().square().sum())

        absolute = torch.stack(residuals).sum().sqrt()
        denominator = torch.stack(target_norms).sum().sqrt()
        relative = torch.where(absolute == 0, absolute,
                               absolute / denominator)
        result.metrics.errors.append(ErrorRecord(
            kind='sketch_samples', absolute=absolute, relative=relative,
            size=samples.shape[0], denominator=denominator))


def tg_rss(source: Union[torch.Tensor, BaseSource, TensorGrid],
           sketch_samples: Union[torch.Tensor, ConfigurationBatch],
           rank: Union[int, _Rank], *, shape: Optional[_Site] = None,
           out_device: Device = 'cpu', **kwargs: Any) -> TGDecomposition:
    """
    Fits a grid with TG-RSS and returns a decomposition result.

    Arguments follow :class:`TGRSS` and :meth:`TGRSS.fit`.

    Examples
    --------
    >>> indices = torch.arange(3).unsqueeze(1)
    >>> result = tk.decompositions.tg_rss(
    ...     torch.ones(3), indices, rank=1, shape=(1, 1))
    >>> result.contract_dense()
    tensor([1., 1., 1.])
    """
    return TGRSS(source, shape=shape, out_device=out_device).fit(
        sketch_samples, rank, **kwargs)


__all__ = ['GridOpener', 'ALSGridOpener', 'CallableGridOpener', 'TGRSS',
           'tg_rss']
