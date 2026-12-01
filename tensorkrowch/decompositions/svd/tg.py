"""
Singular-value decomposition algorithms for open tensor grids.
"""

from math import ceil, prod
from typing import Optional, Sequence, Tuple, Union

import torch
from torch.nn.functional import pad

from tensorkrowch.formats.formats2d import CoreGrid, TensorGrid
from tensorkrowch.utils import (safe_divide, stable_norm,
                                truncated_svd)

from tensorkrowch.decompositions._runtime import _RuntimePolicy
from tensorkrowch.decompositions._truncation import _TruncationSpec
from tensorkrowch.decompositions._utils import _grid_source
from tensorkrowch.decompositions.metrics import (DecompositionMetrics,
                                                 ErrorRecord,
                                                 TimingRecord,
                                                 TruncationRecord)
from tensorkrowch.decompositions.observers import (DecompositionEvent,
                                                   _normalize_verbosity,
                                                   _resolve_observer)
from tensorkrowch.decompositions.results import TGDecomposition
from tensorkrowch.decompositions.sources.base import BaseSource

from tensorkrowch.decompositions.svd.tt import TTSVD


_Rank = Optional[Union[int, Sequence[Sequence[Sequence[int]]]]]
_Source = Union[torch.Tensor, BaseSource, TensorGrid]


def _rank_factors(rank: int, n_factors: int) -> Tuple[int, ...]:
    """Distributes a fused SVD rank across its outgoing grid axes."""
    factors = []
    for remaining in range(n_factors, 1, -1):
        factor = ceil(rank ** (1 / remaining))
        factors.append(factor)
        rank = (rank + factor - 1) // factor
    return (*factors, rank)


class TGSVD:  # MARK: TGSVD
    """
    Decomposes a finite tensor into an open tensor grid.

    The result inherits :class:`~tensorkrowch.formats.TensorGrid`.
    The source is materialized once. Its physical axes follow row-major
    order, with one axis per site. Repeated fits reuse the prepared tensor.

    Parameters
    ----------
    source : torch.Tensor, BaseSource or TensorGrid
        Unbatched scalar-valued discrete tensor.
    shape : pair[int], optional
        Number of rows and columns. Inferred for a TensorGrid source and
        required otherwise.
    out_device : str or torch.device, optional
        Device for the returned cores. Defaults to ``'cpu'``. Pass ``None``
        to retain the active device.

    Examples
    --------
    >>> tensor = torch.arange(1., 5.).reshape(2, 2)
    >>> engine = tk.decompositions.TGSVD(tensor, shape=(1, 2))
    >>> result = engine.fit(rank=2, method='hierarchical')
    >>> torch.allclose(result.contract_dense(), tensor)
    True
    """

    def __init__(self,
                 source: _Source,
                 *,
                 shape: Optional[Sequence[int]] = None,
                 out_device: Optional[Union[str, torch.device]] = 'cpu'
                 ) -> None:
        self._source, self._grid = _grid_source(source, shape)
        if isinstance(source, TensorGrid):
            tensor = source.contract_dense()
        else:
            tensor = self._source.contract_dense()
        if tensor.shape != self._source.in_dim:
            raise ValueError('The dense tensor should match the source axes')
        if not (tensor.is_floating_point() or tensor.is_complex()):
            raise TypeError('The source values should be floating or complex')
        self._tensor = tensor
        self._runtime = _RuntimePolicy.from_tensor(tensor,
                                                   out_device=out_device)

    @property
    def source(self) -> BaseSource:
        """Prepared discrete tensor source."""
        return self._source

    def _sequential(self,
                    ranks: Optional[Tuple],
                    truncation: _TruncationSpec,
                    metrics: Optional[DecompositionMetrics]
                    ) -> CoreGrid:
        """Splits each site's outgoing axes from a row-major frontier."""
        grid = self._grid
        residual = self._tensor
        frontier = [grid.labels(site)[0] for site in grid.sites]
        cores = []
        for index, site in enumerate(grid.sites):
            row, col = site
            axes = grid.axes(site)
            labels = grid.labels(site)
            incoming = [labels[0]]
            outgoing = []
            capacity = []
            for axis, label in zip(axes, labels[1:]):
                if axis in ('left', 'up'):
                    incoming.append(label)
                else:
                    outgoing.append(label)
                    if ranks is not None:
                        profile = ranks[0] if axis == 'right' else ranks[1]
                        capacity.append(profile[row][col])

            rest = [label for label in frontier if label not in incoming]
            residual = residual.permute(*(frontier.index(label)
                                          for label in incoming + rest))
            if not outgoing:
                cores.append(residual)
                break

            split = len(incoming)
            local_shape = residual.shape[:split]
            rest_shape = residual.shape[split:]
            matrix = residual.reshape(prod(local_shape), -1)
            options = truncation.as_kwargs()
            options['rank'] = prod(capacity) if capacity else None
            decomposition = truncated_svd(
                matrix, return_info=metrics is not None, **options)
            u, s, vh = decomposition[:3]
            if metrics is not None:
                metrics.truncations.append(TruncationRecord.from_svd_info(
                    decomposition[3], site=index))

            stored = tuple(capacity) if capacity else _rank_factors(
                s.numel(), len(outgoing))
            padding = prod(stored) - s.numel()
            cores.append(pad(u, (0, padding)).reshape(*local_shape, *stored))
            residual = s[:, None] * vh
            residual = pad(residual, (0, 0, 0, padding))
            residual = residual.reshape(*stored, *rest_shape)
            frontier = outgoing + rest

        return grid.rows(cores)

    def _hierarchical(self,
                      ranks: Optional[Tuple],
                      truncation: _TruncationSpec,
                      metrics: Optional[DecompositionMetrics]
                      ) -> CoreGrid:
        """Uses TT-SVD between columns and then within each column."""
        rows, cols = self._grid.shape
        order = tuple(row * cols + col
                      for col in range(cols) for row in range(rows))
        physical = [self._tensor.shape[col::cols] for col in range(cols)]
        tensor = self._tensor.permute(order).reshape(
            *(prod(dims) for dims in physical))

        horizontal = None
        column_caps = None
        if ranks is not None:
            horizontal = list(zip(*ranks[0]))
            column_caps = tuple(prod(link) for link in horizontal)

        options = truncation.as_kwargs()
        options['rank'] = column_caps
        options['collect_metrics'] = metrics is not None
        columns = TTSVD(tensor, out_device=None).fit(**options)
        if metrics is not None:
            metrics.truncations.extend(columns.metrics.truncations)

        if horizontal is None:
            horizontal = [_rank_factors(rank, rows) for rank in columns.rank]
        boundaries = [(1,) * rows, *horizontal, (1,) * rows]
        by_column = []
        for col, core in enumerate(columns.cores):
            left = boundaries[col]
            right = boundaries[col + 1]
            dims = physical[col]

            # Expose each row's horizontal axes within the column TT core.
            prev = 1 if col == 0 else columns.rank[col - 1]
            following = 1 if col == cols - 1 else columns.rank[col]
            core = core.reshape(prev, prod(dims), following)
            core = pad(core, (0, prod(right) - following, 0, 0,
                              0, prod(left) - prev))
            core = core.reshape(*left, *dims, *right)
            order = tuple(axis for row in range(rows)
                          for axis in (row, row + rows, row + 2 * rows))
            grouped = tuple(a * b * c for a, b, c in zip(left, dims, right))
            core = core.permute(order).reshape(grouped)

            vertical = None
            if ranks is not None:
                vertical = tuple(link[col] for link in ranks[1])
            options['rank'] = vertical
            column = TTSVD(core, out_device=None).fit(**options)
            if metrics is not None:
                metrics.truncations.extend(column.metrics.truncations)
            stored = tuple(column.rank) if vertical is None else vertical
            stored = (1, *stored, 1)

            local = []
            for row, core in enumerate(column.cores):
                up = 1 if row == 0 else column.rank[row - 1]
                down = 1 if row == rows - 1 else column.rank[row]
                core = core.reshape(up, grouped[row], down)
                core = pad(core, (0, stored[row + 1] - down, 0, 0,
                                  0, stored[row] - up))
                core = core.reshape(stored[row], left[row], dims[row],
                                    right[row], stored[row + 1])
                core = core.permute(2, 1, 0, 3, 4)
                axes = ('left', 'up', 'right', 'down')
                active = self._grid.axes((row, col))
                local.append(core.reshape(
                    dims[row], *(core.shape[1 + axes.index(axis)]
                                 for axis in active)))
            by_column.append(local)

        return [list(row) for row in zip(*by_column)]

    def fit(self,
            rank: _Rank = None,
            *,
            method: str = 'sequential',
            cutoff: Optional[float] = None,
            atol: Optional[float] = None,
            rtol: Optional[float] = None,
            cum_percentage: Optional[float] = None,
            collect_metrics: bool = False,
            verbose: Union[bool, int] = 0) -> TGDecomposition:
        """
        Splits the fixed tensor into a tensor grid.

        Parameters
        ----------
        rank : int or tuple of two grids of int, optional
            Stored ranks. An integer sets every link. Otherwise, use the
            horizontal and vertical grids described by
            :class:`~tensorkrowch.formats.TensorGrid`. Selected ranks below
            these capacities are padded with zeros. Defaults to inferred
            ranks based on the selected singular subspaces.
        method : {'sequential', 'hierarchical'}, optional
            Sequential SVD processes sites in row-major order. Hierarchical
            SVD applies TT-SVD between columns and within each column.
        cutoff : float, optional
            Minimum singular value retained at each cut.
        atol : float, optional
            Per-cut absolute discarded-energy tolerance.
        rtol : float, optional
            Per-cut relative discarded-energy tolerance.
        cum_percentage : float, optional
            Per-cut fraction of spectral energy to retain.
        collect_metrics : bool, optional
            Records local truncations and the dense reconstruction error.
        verbose : bool or int, optional
            Reports the reconstruction error when positive.

        Returns
        -------
        TGDecomposition
            Result in the same grid geometry as the input.
        """
        if method not in ('sequential', 'hierarchical'):
            raise ValueError('Invalid `method` for TG-SVD')
        if not isinstance(collect_metrics, bool):
            raise TypeError('`collect_metrics` should be bool type')
        verbosity = _normalize_verbosity(verbose)
        observer = _resolve_observer(verbosity, None) if verbosity else None
        collect_metrics = collect_metrics or bool(verbosity)
        ranks = None if rank is None else self._grid.ranks(rank)
        truncation = _TruncationSpec(cutoff=cutoff, atol=atol, rtol=rtol,
                                     cum_percentage=cum_percentage)
        metrics = DecompositionMetrics()
        if observer is not None:
            observer.emit(DecompositionEvent(
                name='start', phase='TG-SVD',
                values={'shape': self._grid.shape, 'method': method}))

        with self._runtime.timer() as timer:
            records = metrics if collect_metrics else None
            if method == 'sequential':
                cores = self._sequential(ranks, truncation, records)
            else:
                cores = self._hierarchical(ranks, truncation, records)
            if collect_metrics:
                approx = TensorGrid(cores).contract_dense()
                error = stable_norm(approx - self._tensor)
                norm = stable_norm(self._tensor)
                relative = safe_divide(error, norm)
                metrics.errors.append(ErrorRecord(
                    kind='dense', absolute=error, relative=relative,
                    size=self._tensor.numel(), denominator=norm))

        if collect_metrics:
            metrics.timings.append(TimingRecord(name='fit',
                                                elapsed=timer.elapsed))
        cores = [[self._runtime.finalize(core) for core in row]
                 for row in cores]
        result = TGDecomposition(
            cores, metrics=metrics,
            metadata={'algorithm': 'tg_svd', 'method': method})
        if observer is not None:
            observer.emit(DecompositionEvent(
                name='summary', phase='TG-SVD', values={
                    'rank': result.rank, 'absolute_error': error,
                    'relative_error': relative, 'elapsed': timer.elapsed,
                }))
            for site, (row, col) in enumerate(self._grid.sites):
                core = cores[row][col]
                observer.emit(DecompositionEvent(
                    name='core', phase='TG-SVD', level=3, site=site,
                    values={'shape': tuple(core.shape), 'tensor': core}))
            observer.close(metrics)
        return result


def tg_svd(source: _Source,
           rank: _Rank = None,
           *,
           shape: Optional[Sequence[int]] = None,
           out_device: Optional[Union[str, torch.device]] = 'cpu',
           **kwargs) -> TGDecomposition:
    """
    Decomposes a finite tensor into an open grid in one call.

    Parameters
    ----------
    source : torch.Tensor, BaseSource or TensorGrid
        Tensor in row-major site order.
    rank : int or tuple of two grids of int, optional
        Stored ranks, as in :meth:`TGSVD.fit`.
    shape : pair[int], optional
        Number of rows and columns. Inferred for a TensorGrid source.
    out_device : str or torch.device, optional
        Device of the returned cores. Defaults to ``'cpu'``.
    **kwargs
        Additional options for :meth:`TGSVD.fit`.

    Returns
    -------
    TGDecomposition
        Fitted grid and optional diagnostics.

    Examples
    --------
    >>> result = tk.decompositions.tg_svd(torch.ones(2, 2), rank=1,
    ...                                   shape=(2, 1))
    >>> result.shape
    (2, 1)
    """
    engine = TGSVD(source, shape=shape, out_device=out_device)
    return engine.fit(rank, **kwargs)


__all__ = ['TGSVD', 'tg_svd']
