"""Raw-tensor formats on a rectangular grid."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Callable, Optional, Sequence, Tuple, Union

import opt_einsum
import torch

from tensorkrowch.utils import (_INTEGER_DTYPES, _validate_truncation,
                                scale_tensor, stable_norm, truncated_svd)

from tensorkrowch.formats.base import SampleError, TensorFormat
from tensorkrowch.formats.orbits import (GaugeOrbit,
                                         MinimalCanonicalInfo,
                                         VidalCanonicalInfo,
                                         _apply_vidal_orbit,
                                         _minimize_orbit,
                                         _validate_minimal_options)


_DIRECTIONS = ('left', 'up', 'right', 'down')
Site = Tuple[int, int]
GridShape = Tuple[int, int]
CoreGrid = Sequence[Sequence[torch.Tensor]]
EvaluationData = Union[torch.Tensor, Sequence[torch.Tensor]]


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'`{name}` should be int type')
    if value < 1:
        raise ValueError(f'`{name}` should be positive')
    return value


def _matrix(values: Sequence, shape: GridShape, name: str) -> tuple:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f'`{name}` should be a sequence of rows')
    if any(isinstance(row, (str, bytes)) or not isinstance(row, Sequence)
           for row in values):
        raise TypeError(f'`{name}` rows should be sequences')
    if len(values) != shape[0] or any(len(row) != shape[1] for row in values):
        raise ValueError(f'`{name}` should have shape {shape}')
    return tuple(tuple(row) for row in values)


def _axis_product(core: torch.Tensor,
                  axis: int,
                  factor: torch.Tensor) -> torch.Tensor:
    """Multiplies one core axis by a diagonal factor."""
    return (core.movedim(axis, -1) * factor).movedim(-1, axis)


def _orient_layers(layers: Sequence[Sequence[torch.Tensor]],
                   from_side: str) -> tuple:
    """Puts transverse and sweep axes in boundary TT order."""
    if from_side in ('left', 'right'):
        layers = tuple(zip(*layers))
        layers = tuple(tuple(core.transpose(-4, -3).transpose(-2, -1)
                             for core in row) for row in layers)
    if from_side in ('down', 'right'):
        layers = tuple(tuple(core.transpose(-3, -1) for core in row)
                       for row in reversed(layers))
    return layers


@dataclass(frozen=True)
class BoundaryTruncation:
    """
    One boundary-TT truncation in sweep order.

    ``layer`` selects the absorbed line, ``cut`` selects the link after
    a site within that line, and ``rank`` is the retained dimension.
    ``scale`` is the factor extracted before the SVD. The discarded
    squared norm includes this factor and has one value per data batch.
    """

    layer: int
    cut: int
    rank: int
    scale: torch.Tensor
    discarded_sq_norm: torch.Tensor


@dataclass(frozen=True)
class BoundaryTTInfo:
    """
    Local truncation diagnostics for a boundary-TT contraction.

    Boundary TT is the conventional boundary-MPS method, expressed
    in tensor train terminology.

    ``cuts`` is the sequence of performed truncations.
    ``discarded_sq_norm`` sums their squared singular-value tails in the
    working tensor scales. It has the evaluation batch shape. The
    sum describes local discarded energy and does not bound the error
    of the entire contraction.
    """

    cuts: Tuple[BoundaryTruncation, ...]
    discarded_sq_norm: torch.Tensor


def _contract_boundary(layers: Sequence[Sequence[torch.Tensor]],
                       from_side: str,
                       max_rank: Optional[int],
                       return_info: bool) -> Tuple[
                           torch.Tensor, Optional[BoundaryTTInfo]]:
    """Sweeps the network of evaluated cores with an optional zip-up cap."""
    if from_side not in ('up', 'down', 'left', 'right'):
        raise ValueError(
            "`from_side` should be 'up', 'down', 'left' or 'right'")
    _validate_truncation(rank=max_rank)
    if not isinstance(return_info, bool):
        raise TypeError('`return_info` should be bool type')

    layers = _orient_layers(layers, from_side)
    first = layers[0][0]
    batch = first.shape[:-4]
    boundary = [first.new_ones((*batch, 1, 1, 1))] * len(layers[0])
    cuts = []

    for layer, line in enumerate(layers):
        carry = None
        for site, (previous, core) in enumerate(zip(boundary, line)):
            # Fuse the transverse ranks while leaving the next line open.
            left, _, right, physical = core.shape[-4:]
            merged = torch.einsum('...aub,...curd->...acdbr', previous, core)
            merged = merged.reshape(*batch, previous.shape[-3] * left,
                                    physical, previous.shape[-1] * right)
            if carry is not None:
                merged = torch.einsum('...ij,...jkl->...ikl', carry, merged)
                carry = None

            if ((max_rank is not None) and (merged.shape[-1] > max_rank)
                    and (layer + 1 < len(layers))):
                matrix, scale = scale_tensor(merged.flatten(-3, -2),
                                             dim=(-2, -1))
                u, s, vh, info = truncated_svd(matrix, rank=max_rank,
                                              return_info=True)
                boundary[site] = u.reshape(*merged.shape[:-1], s.shape[-1])
                carry = (s * scale[..., None]).unsqueeze(-1) * vh
                if return_info:
                    cuts.append(BoundaryTruncation(
                        layer, site, info.selected_rank, scale,
                        (info.discarded_sq_norm.sqrt() * scale).square()))
            else:
                boundary[site] = merged

    value = boundary[0][..., 0, 0, :]
    for core in boundary[1:]:
        value = torch.einsum('...a,...ab->...b', value, core[..., 0, :])
    value = value[..., 0]

    info = None
    if return_info:
        energy = sum((cut.discarded_sq_norm for cut in cuts),
                     value.real.new_zeros(batch))
        info = BoundaryTTInfo(tuple(cuts), energy)
    return value, info


class _Grid:
    """Site order, virtual axes and contraction labels for an open grid."""

    def __init__(self, shape: GridShape) -> None:
        if not isinstance(shape, (tuple, list)):
            raise TypeError('`shape` should be a pair of integers')
        if len(shape) != 2:
            raise ValueError('`shape` should contain two dimensions')
        n_rows, n_cols = (_positive_int(value, 'shape') for value in shape)

        self.shape = (n_rows, n_cols)
        self.sites = tuple((row, col) for row in range(n_rows)
                           for col in range(n_cols))
        self.n_sites = len(self.sites)
        self.rank_shapes = ((n_rows, n_cols - 1), (n_rows - 1, n_cols))

        edges = [(self.index((row, col)), 'right',
                  self.index((row, col + 1)), 'left')
                 for row in range(n_rows) for col in range(n_cols - 1)]
        edges.extend((self.index((row, col)), 'down',
                      self.index((row + 1, col)), 'up')
                     for row in range(n_rows - 1) for col in range(n_cols))
        labels = [dict() for _ in self.sites]
        connections = []
        for label, (first, out_axis, second, in_axis) in enumerate(
                edges, self.n_sites):
            labels[first][out_axis] = label
            labels[second][in_axis] = label
            connections.append((first, self.axes(self.sites[first]).
                                index(out_axis) + 1,
                                second, self.axes(self.sites[second]).
                                index(in_axis) + 1))

        self.connections = tuple(connections)
        self._labels = tuple((index, *(local[axis] for axis in
                                      self.axes(site)))
                             for index, (local, site) in
                             enumerate(zip(labels, self.sites)))

    def site(self, site: Site) -> Site:
        if not isinstance(site, (tuple, list)) or len(site) != 2:
            raise TypeError('`site` should be a pair of integers')
        row, col = site
        if any(isinstance(value, bool) or not isinstance(value, int)
               for value in site):
            raise TypeError('`site` should be a pair of integers')
        if not ((0 <= row < self.shape[0]) and (0 <= col < self.shape[1])):
            raise ValueError('`site` should select a valid grid position')
        return row, col

    def index(self, site: Site) -> int:
        row, col = self.site(site)
        return row * self.shape[1] + col

    def axes(self, site: Site) -> Tuple[str, ...]:
        row, col = site
        n_rows, n_cols = self.shape
        present = (col > 0, row > 0, col + 1 < n_cols, row + 1 < n_rows)
        return tuple(axis for axis, keep in zip(_DIRECTIONS, present) if keep)

    def labels(self, site: Site) -> Tuple[int, ...]:
        return self._labels[self.index(site)]

    def rows(self, flat: Sequence) -> tuple:
        n_rows, n_cols = self.shape
        return tuple(tuple(flat[row * n_cols:(row + 1) * n_cols])
                     for row in range(n_rows))

    def _split_edges(self, flat: Sequence) -> tuple:
        matrices = []
        start = 0
        for height, width in self.rank_shapes:
            matrices.append(tuple(
                tuple(flat[start + row * width:start + (row + 1) * width])
                for row in range(height)))
            start += height * width
        return tuple(matrices)

    def ranks(self, rank: Union[int, Sequence]) -> tuple:
        if isinstance(rank, int):
            _positive_int(rank, 'rank')
            return self._split_edges((rank,) * len(self.connections))
        if isinstance(rank, (str, bytes)) or not isinstance(rank, Sequence):
            raise TypeError(
                '`rank` should be an integer or a pair of matrices')
        if len(rank) != 2:
            raise ValueError('`rank` should contain two matrices')

        matrices = tuple(_matrix(values, shape, 'rank')
                         for values, shape in zip(rank, self.rank_shapes))
        for matrix in matrices:
            for row in matrix:
                for value in row:
                    _positive_int(value, 'rank')
        return matrices

    def dimensions(self, in_dim: Union[int, Sequence]) -> tuple:
        if isinstance(in_dim, int):
            _positive_int(in_dim, 'in_dim')
            return self.rows((in_dim,) * self.n_sites)

        dimensions = _matrix(in_dim, self.shape, 'in_dim')
        for row in dimensions:
            for value in row:
                _positive_int(value, 'in_dim')
        return dimensions

    def core_shape(self, site: Site, in_dim: int, rank: tuple) -> tuple:
        row, col = site
        horizontal, vertical = rank
        lengths = {'left': lambda: horizontal[row][col - 1],
                   'up': lambda: vertical[row - 1][col],
                   'right': lambda: horizontal[row][col],
                   'down': lambda: vertical[row][col]}
        return (in_dim, *(lengths[axis]() for axis in self.axes(site)))

    def pad(self, core: torch.Tensor, site: Site) -> torch.Tensor:
        """Reinserts the unit virtual axes omitted at the grid boundary."""
        present = self.axes(site)
        for axis, name in enumerate(_DIRECTIONS, 1):
            if name not in present:
                core = core.unsqueeze(axis)
        return core


class TensorFormat2D(TensorFormat):  # MARK: TensorFormat2D
    """Base interface for raw-tensor formats on a rectangular grid."""


class _OpenFormat2D(TensorFormat2D):
    """Base interface for formats with open boundaries."""


class _CyclicFormat2D(TensorFormat2D):
    """Base interface reserved for formats with cyclic boundaries."""


class _VectorFormat2D(TensorFormat2D):
    """Base interface for two-dimensional vector formats."""


class _MatrixFormat2D(TensorFormat2D):
    """Base interface reserved for two-dimensional matrix formats."""


class TensorGridMatrix(_OpenFormat2D,
                       _MatrixFormat2D):  # MARK: TensorGridMatrix
    """Reserved interface for the matrix format on an open grid."""


class TensorGrid(_OpenFormat2D, _VectorFormat2D):  # MARK: TensorGrid
    """
    Represents a vector as cores on a rectangular grid with open boundaries.

    Sites are addressed by zero-based ``(row, col)`` coordinates. A core has
    axes ``(input, left, up, right, down)``, with missing boundary axes
    omitted. The input axes of the represented tensor are in row-major
    order.

    Parameters
    ----------
    cores : sequence of sequence of torch.Tensor
        Nonempty rectangular matrix of cores. The containers are copied and
        the tensor references are retained. Neighboring virtual dimensions,
        dtype and device must match.
    factors : tuple of two matrices, optional
        Horizontal and vertical diagonal factors, in the same layout as
        :attr:`rank`. Each entry is ``None`` or a one-dimensional real
        non-negative tensor on the same device as the cores. An absent
        factor acts as an identity.

    Examples
    --------
    >>> grid = tk.formats.TensorGrid([[torch.eye(2), torch.eye(2)]])
    >>> grid.shape
    (1, 2)
    >>> grid.contract_dense()
    tensor([[1., 0.],
            [0., 1.]])
    """

    def __init__(self,
                 cores: CoreGrid,
                 *,
                 factors: Optional[Sequence] = None) -> None:
        self._set_cores(cores, factors)

    def _set_cores(self,
                   cores: CoreGrid,
                   factors: Optional[Sequence]) -> None:
        if isinstance(cores, (str, bytes)) or not isinstance(cores, Sequence):
            raise TypeError('`cores` should be a matrix of tensors')
        if not cores:
            raise ValueError('`cores` should contain at least one row')
        if isinstance(cores[0], (str, bytes)) or not isinstance(
                cores[0], Sequence):
            raise TypeError('`cores` rows should be sequences')
        grid = _Grid((len(cores), len(cores[0])))
        cores = _matrix(cores, grid.shape, 'cores')
        flat = tuple(core for row in cores for core in row)

        for site, core in zip(grid.sites, flat):
            if not isinstance(core, torch.Tensor):
                raise TypeError('`cores` entries should be torch.Tensor type')
            if core.ndim != len(grid.axes(site)) + 1 or 0 in core.shape:
                raise ValueError(f'`cores` has invalid axes at site {site}')
            if (core.dtype != flat[0].dtype) or (
                    core.device != flat[0].device):
                raise ValueError('`cores` should share dtype and device')

        ranks = []
        for first, axis, second, other_axis in grid.connections:
            rank = flat[first].shape[axis]
            if rank != flat[second].shape[other_axis]:
                raise ValueError('Neighboring ranks in `cores` should match')
            ranks.append(rank)

        if factors is not None:
            factors = self._validate_factors(factors, grid, ranks, flat[0])

        self._grid, self._cores = grid, cores
        self._in_dim = grid.rows(tuple(core.shape[0] for core in flat))
        self._rank = grid._split_edges(ranks)
        self._factors = factors

    @staticmethod
    def _validate_factors(factors: Sequence,
                          grid: _Grid,
                          ranks: Sequence[int],
                          core: torch.Tensor) -> tuple:
        if isinstance(factors, (str, bytes)) or not isinstance(
                factors, Sequence):
            raise TypeError('`factors` should be a pair of matrices')
        if len(factors) != 2:
            raise ValueError('`factors` should contain two matrices')
        matrices = tuple(_matrix(values, shape, 'factors')
                         for values, shape in zip(factors, grid.rank_shapes))
        flat = (factor for matrix in matrices for row in matrix
                for factor in row)

        for factor, rank in zip(flat, ranks):
            if factor is None:
                continue
            if not isinstance(factor, torch.Tensor):
                raise TypeError('`factors` entries should be tensors or None')
            if factor.shape != (rank,):
                raise ValueError('`factors` lengths should match their ranks')
            if (factor.device != core.device) or (
                    factor.dtype != core.real.dtype):
                raise ValueError('`factors` should match the device and real '
                                 'dtype of the cores')
            if not torch.all(torch.isfinite(factor) & (factor >= 0)):
                raise ValueError('`factors` should be finite and non-negative')
        return matrices

    @property
    def shape(self) -> GridShape:
        """Grid shape ``(n_rows, n_cols)``."""
        return self._grid.shape

    @property
    def n_sites(self) -> int:
        """Number of sites in the grid."""
        return self._grid.n_sites

    @property
    def topology(self) -> str:
        """Grid topology identifier."""
        return 'grid'

    @property
    def n_batches(self) -> int:
        """Number of structural batch axes, always zero."""
        return 0

    @property
    def device(self) -> torch.device:
        """Device shared by all cores and factors."""
        return self._cores[0][0].device

    @property
    def dtype(self) -> torch.dtype:
        """Dtype shared by the cores."""
        return self._cores[0][0].dtype

    @property
    def in_dim(self) -> tuple:
        """Input dimensions as a tuple of rows."""
        return self._in_dim

    @property
    def out_dim(self) -> None:
        """No output dimensions for a vector format."""
        return None

    @property
    def rank(self) -> tuple:
        """
        Horizontal and vertical virtual ranks.

        The matrices have shapes ``(n_rows, n_cols - 1)`` and
        ``(n_rows - 1, n_cols)``. An entry describes the connection to the
        right or below the corresponding site.
        """
        return self._rank

    @property
    def cores(self) -> tuple:
        """Tuple of rows holding references to the stored cores."""
        return self._cores

    @cores.setter
    def cores(self, cores: CoreGrid) -> None:
        self._set_cores(cores, None)

    @property
    def factors(self) -> Optional[tuple]:
        """Optional horizontal and vertical diagonal factors."""
        return self._factors

    @factors.setter
    def factors(self, factors: Optional[Sequence]) -> None:
        if factors is not None:
            ranks = tuple(rank for matrix in self._rank for row in matrix
                          for rank in row)
            factors = self._validate_factors(factors, self._grid, ranks,
                                             self._cores[0][0])
        self._factors = factors

    def replace_cores(self,
                      first: Site,
                      cores: CoreGrid,
                      factors: Optional[Sequence] = None) -> 'TensorGrid':
        """
        Replaces a rectangular block and its internal factors in-place.

        Parameters
        ----------
        first : tuple[int, int]
            Top-left site of the block.
        cores : sequence of sequence of torch.Tensor
            Rectangular block in the stored core layout. Input dimensions,
            dtype, device and external ranks are preserved.
        factors : tuple of two matrices, optional
            Diagonal factors on internal links of the block. The layouts
            are relative to the block. ``None`` clears its internal factors.
            Factors on external links are preserved.

        Returns
        -------
        TensorGrid
            The current format. Invalid replacements leave it unchanged.
        """
        row, col = self._grid.site(first)
        if isinstance(cores, (str, bytes)) or not isinstance(cores, Sequence):
            raise TypeError('`cores` should be a matrix of tensors')
        if not cores or not isinstance(cores[0], Sequence) or not cores[0]:
            raise ValueError('`cores` should describe a nonempty block')

        height, width = len(cores), len(cores[0])
        patch = _matrix(cores, (height, width), 'cores')
        if (row + height > self.shape[0]) or (col + width > self.shape[1]):
            raise ValueError('Replacement `cores` should fit within the grid')

        updated = [list(items) for items in self._cores]
        for i, items in enumerate(patch, row):
            for j, core in enumerate(items, col):
                if not isinstance(core, torch.Tensor):
                    raise TypeError('`cores` entries should be tensors')
                if core.ndim == 0 or core.shape[0] != self._in_dim[i][j]:
                    raise ValueError(
                        '`cores` should match input dimensions')
                if (core.dtype != self.dtype) or (core.device != self.device):
                    raise ValueError('Replacement `cores` should match the '
                                     'current dtype and device')
                updated[i][j] = core

        updated_factors = None
        if self._factors is not None or factors is not None:
            stored = self._factors
            if stored is None:
                stored = self._grid._split_edges(
                    (None,) * len(self._grid.connections))
            updated_factors = tuple([list(items) for items in matrix]
                                    for matrix in stored)
            block_shapes = ((height, width - 1), (height - 1, width))
            if factors is not None and (
                    not isinstance(factors, Sequence) or len(factors) != 2):
                raise ValueError('`factors` should contain two matrices')
            for axis, shape in enumerate(block_shapes):
                h, w = shape
                entries = (((None,) * w,) * h if factors is None else
                           _matrix(factors[axis], shape, 'factors'))
                for i, items in enumerate(entries, row):
                    updated_factors[axis][i][col:col + w] = items

        self._set_cores(updated, updated_factors)
        return self

    def _map_tensors(self,
                     core_fn: Callable,
                     factor_fn: Optional[Callable] = None) -> 'TensorGrid':
        result = copy(self)
        result._cores = tuple(tuple(core_fn(core) for core in row)
                              for row in self._cores)

        if self._factors is not None:
            factor_fn = core_fn if factor_fn is None else factor_fn
            result._factors = tuple(
                tuple(tuple(None if factor is None else factor_fn(factor)
                            for factor in row) for row in matrix)
                for matrix in self._factors)
        return result

    def to(self,
           device: Optional[Union[str, torch.device]] = None,
           dtype: Optional[torch.dtype] = None,
           copy: bool = False) -> 'TensorGrid':
        """
        Converts the format to a device and dtype, preserving autograd.

        Parameters
        ----------
        device : str or torch.device, optional
            Target device. ``None`` preserves the device.
        dtype : torch.dtype, optional
            Target core dtype. Diagonal factors retain its real dtype.
        copy : bool
            Whether to copy tensors even when no conversion is needed.

        Returns
        -------
        TensorGrid
            Converted format, or ``self`` if unchanged and ``copy=False``.
        """
        if dtype is not None and not isinstance(dtype, torch.dtype):
            raise TypeError('`dtype` should be torch.dtype type')
        if not isinstance(copy, bool):
            raise TypeError('`copy` should be bool type')

        target = self._cores[0][0].to(device=device, dtype=dtype, copy=copy)
        if target is self._cores[0][0]:
            return self
        return self._map_tensors(
            lambda core: target if core is self._cores[0][0] else core.to(
                device=target.device, dtype=target.dtype, copy=copy),
            lambda factor: factor.to(
                device=target.device, dtype=target.real.dtype, copy=copy))

    def clone(self) -> 'TensorGrid':
        """Clones the cores and factors, preserving autograd."""
        return self._map_tensors(torch.Tensor.clone)

    def detach(self) -> 'TensorGrid':
        """Returns a detached format sharing tensor storage."""
        return self._map_tensors(torch.Tensor.detach)

    def detach_(self) -> 'TensorGrid':
        """Detaches the cores and factors in-place by replacing references."""
        detached = self.detach()
        self._cores, self._factors = detached._cores, detached._factors
        return self

    def _effective_cores(self) -> tuple:
        """Returns a core grid with each factor absorbed once."""
        if self._factors is None:
            return self._cores

        flat = [core for row in self._cores for core in row]
        factors = (factor for matrix in self._factors for row in matrix
                   for factor in row)
        for factor, (first, axis, _, _) in zip(
                factors, self._grid.connections):
            if factor is not None:
                flat[first] = _axis_product(flat[first], axis, factor)
        return self._grid.rows(flat)

    def materialize_factors(self) -> 'TensorGrid':
        """Absorbs all factors into their left or upper cores in-place."""
        self._cores, self._factors = self._effective_cores(), None
        return self

    def contract_dense(self) -> torch.Tensor:
        """
        Contracts all virtual links, leaving input axes in row-major order.

        Returns
        -------
        torch.Tensor
            Dense tensor with one input axis per site.
        """
        operands = []
        for row, cores in enumerate(self._effective_cores()):
            for col, core in enumerate(cores):
                operands.extend((core, self._grid.labels((row, col))))
        return opt_einsum.contract(*operands, tuple(range(self.n_sites)))

    def absorb_factor(self, site: Site, direction: str) -> 'TensorGrid':
        """
        Absorbs the factor on one link into the selected core in-place.

        Parameters
        ----------
        site : tuple[int, int]
            Site receiving the factor.
        direction : {'left', 'up', 'right', 'down'}
            Direction of the link from the site. It should select a neighbor
            inside the grid.

        Returns
        -------
        TensorGrid
            The current format, preserving the represented tensor.
        """
        row, col = self._grid.site(site)
        axes = self._grid.axes((row, col))
        if direction not in axes:
            raise ValueError('`direction` should select a link at `site`')

        if self._factors is not None:
            matrix, i, j = {
                'left': (0, row, col - 1),
                'right': (0, row, col),
                'up': (1, row - 1, col),
                'down': (1, row, col),
            }[direction]
            factor = self._factors[matrix][i][j]
            if factor is not None:
                cores = [list(items) for items in self._cores]
                cores[row][col] = _axis_product(
                    cores[row][col], axes.index(direction) + 1, factor)
                factors = tuple([list(items) for items in entries]
                                for entries in self._factors)
                factors[matrix][i][j] = None
                self._set_cores(cores, factors)
        return self

    def _prepare_data(self,
                      data: EvaluationData,
                      n_batches: int) -> tuple:
        """Separates coordinates or vectors by site and checks their shapes."""
        if isinstance(n_batches, bool) or not isinstance(n_batches, int):
            raise TypeError('`n_batches` should be int type')
        if n_batches < 0:
            raise ValueError('`n_batches` should be non-negative')
        if isinstance(data, torch.Tensor):
            if ((data.ndim not in (n_batches + 1, n_batches + 2)) or
                    (data.shape[n_batches] != self.n_sites)):
                raise ValueError('`data` should have one site axis after its '
                                 'batch axes and at most one feature axis')
            data = data.unbind(n_batches)
        elif isinstance(data, (str, bytes)) or not isinstance(data, Sequence):
            raise TypeError(
                '`data` should be a tensor or a sequence of tensors')

        if len(data) != self.n_sites:
            raise ValueError('`data` should have one tensor per site')
        if not all(isinstance(item, torch.Tensor) for item in data):
            raise TypeError('`data` entries should be torch.Tensor type')

        batch_shape = data[0].shape[:n_batches]
        discrete = data[0].ndim == n_batches
        for (row, col), item in zip(self._grid.sites, data):
            if ((item.ndim != n_batches + int(not discrete)) or
                    (item.shape[:n_batches] != batch_shape)):
                raise ValueError('`data` sites should use the same batch '
                                 'shape and input representation')
            if discrete and item.dtype not in _INTEGER_DTYPES:
                raise TypeError('Discrete `data` should have integer dtype')
            if not discrete and item.shape[-1] != self._in_dim[row][col]:
                raise ValueError('The feature dimension of `data` should '
                                 'match the corresponding input dimension')
        return data, batch_shape, discrete

    def evaluate(self,
                 data: EvaluationData,
                 n_batches: int = 1,
                 *,
                 from_side: str = 'up',
                 max_rank: Optional[int] = None,
                 return_info: bool = False) -> Union[
                     torch.Tensor, Tuple[torch.Tensor, BoundaryTTInfo]]:
        """
        Evaluates the format at discrete indices or local vectors.

        After contracting the input axis of each core, sweeps the remaining
        grid using a boundary tensor train. The stored cores are unchanged.

        Parameters
        ----------
        data : torch.Tensor or sequence of torch.Tensor
            Discrete inputs have shape ``(*data_batch, n_sites)``.
            Embedded inputs have shape ``(*data_batch, n_sites, in_dim)``
            when all input dimensions agree. A sequence in row-major
            site order can instead supply one tensor per site shaped
            ``(*data_batch,)`` or ``(*data_batch, in_dim[site])``.
        n_batches : int
            Number of leading data batch axes.
        from_side : {'up', 'down', 'left', 'right'}
            Side from which to begin the boundary sweep.
        max_rank : int, optional
            Maximum intermediate boundary rank. ``None`` contracts
            without truncation.
        return_info : bool
            If ``True``, also returns the local truncation diagnostics.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, BoundaryTTInfo]
            Values shaped ``data_batch`` and optional diagnostics.

        Examples
        --------
        >>> grid = tk.formats.TensorGrid([[torch.eye(2), torch.eye(2)]])
        >>> grid.evaluate(torch.tensor([[0, 0], [0, 1], [1, 1]]))
        tensor([1., 0., 1.])
        """
        data, batch, discrete = self._prepare_data(data, n_batches)
        dtype = self.dtype
        if not discrete:
            for item in data:
                dtype = torch.promote_types(dtype, item.dtype)

        local = []
        cores = self._effective_cores()
        for site, item in zip(self._grid.sites, data):
            row, col = site
            core = self._grid.pad(cores[row][col], site).to(dtype=dtype)
            if discrete:
                indices = item.to(device=self.device, dtype=torch.long)
                value = core.index_select(0, indices.reshape(-1))
                value = value.reshape(*batch, *core.shape[1:])
            else:
                vectors = item.to(device=self.device, dtype=dtype)
                value = torch.tensordot(vectors, core, dims=1)
            local.append(value)

        value, info = _contract_boundary(self._grid.rows(local), from_side,
                                         max_rank, return_info)
        return (value, info) if return_info else value

    def error(self,
              function: Callable[..., torch.Tensor],
              samples: EvaluationData,
              data: Optional[EvaluationData] = None,
              n_batches: int = 1,
              **kwargs) -> SampleError:
        """
        Measures the absolute and relative L2 error on sample values.

        Parameters
        ----------
        function : callable
            Returns one target value per configuration.
        samples : torch.Tensor or sequence of torch.Tensor
            Inputs for the target callable. Leading axes describe the data
            batch.
        data : torch.Tensor or sequence of torch.Tensor, optional
            Inputs to :meth:`evaluate`. Defaults to ``samples``.
        n_batches : int
            Number of leading data batch axes.
        **kwargs
            Additional arguments forwarded only to the target callable.

        Returns
        -------
        SampleError
            Scalar sample errors retaining autograd. A zero target gives
            zero relative error for zero predictions and infinity otherwise.
        """
        if not callable(function):
            raise TypeError('`function` should be callable')

        approximation = self.evaluate(samples if data is None else data,
                                      n_batches=n_batches)
        target = function(samples, **kwargs)
        if not isinstance(target, torch.Tensor):
            raise TypeError('`function` should return torch.Tensor type')
        if target.shape != approximation.shape:
            raise ValueError('`function` should return one value per sample')

        dtype = torch.promote_types(approximation.dtype, target.dtype)
        target = target.to(device=self.device, dtype=dtype)
        absolute = stable_norm(approximation - target)
        denominator = stable_norm(target)
        if denominator == 0:
            relative = torch.where(absolute == 0, denominator, torch.inf)
        else:
            relative = absolute / denominator
        return SampleError(kind='sample', absolute=absolute,
                           relative=relative, size=target.numel(),
                           denominator=denominator)

    def _scaled_inner(self,
                      other: 'TensorGrid',
                      from_side: str,
                      max_rank: Optional[int],
                      return_info: bool) -> tuple:
        """Returns overlap before restoring the scales of the input cores."""
        if not isinstance(other, TensorGrid):
            raise TypeError('`other` should be TensorGrid type')
        if (self._in_dim != other._in_dim) or (self.device != other.device):
            raise ValueError(
                '`other` should match input dimensions and device')

        dtype = torch.promote_types(self.dtype, other.dtype)
        left = self._effective_cores()
        right = left if other is self else other._effective_cores()
        log_scale = self._cores[0][0].real.new_zeros(())
        layers = []
        for row, col in self._grid.sites:
            site = (row, col)
            x, x_scale = scale_tensor(left[row][col].to(dtype=dtype))
            if other is self:
                y, y_scale = x, x_scale
            else:
                y, y_scale = scale_tensor(right[row][col].to(dtype=dtype))
            log_scale = log_scale + x_scale.log() + y_scale.log()
            x, y = self._grid.pad(x, site), self._grid.pad(y, site)

            # Pair corresponding virtual axes, conjugating the first operand.
            local = torch.einsum('plurf,pabcd->laubrcfd', x.conj(), y)
            layers.append(local.reshape(
                *(m * n for m, n in zip(x.shape[1:], y.shape[1:]))))

        value, info = _contract_boundary(self._grid.rows(layers), from_side,
                                         max_rank, return_info)
        return value, log_scale, info

    def inner(self,
              other: 'TensorGrid',
              *,
              from_side: str = 'up',
              max_rank: Optional[int] = None,
              return_info: bool = False) -> Union[
                  torch.Tensor, Tuple[torch.Tensor, BoundaryTTInfo]]:
        """
        Contracts the conjugate of this grid with another grid.

        Parameters
        ----------
        other : TensorGrid
            Grid with matching input dimensions and device.
        from_side : {'up', 'down', 'left', 'right'}
            Side from which to begin the boundary sweep.
        max_rank : int, optional
            Maximum intermediate double-layer boundary rank.
        return_info : bool
            Also returns truncation diagnostics in the scaled double layer.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, BoundaryTTInfo]
            Scalar overlap and optional diagnostics.
        """
        value, log_scale, info = self._scaled_inner(other, from_side, max_rank,
                                                    return_info)
        magnitude = value.abs()
        safe_magnitude = torch.where(magnitude > 0, magnitude, 1)
        phase = value / safe_magnitude
        value = phase * torch.where(magnitude > 0,
                                    (safe_magnitude.log() + log_scale).exp(),
                                    0)
        return (value, info) if return_info else value

    def norm(self,
             *,
             from_side: str = 'up',
             max_rank: Optional[int] = None,
             return_info: bool = False) -> Union[
                 torch.Tensor, Tuple[torch.Tensor, BoundaryTTInfo]]:
        """
        Returns the Frobenius norm by double-layer boundary contraction.

        See :meth:`inner` for the boundary sweep options. Negative estimates
        of the squared norm from a truncated contraction are clipped to zero.
        """
        value, log_scale, info = self._scaled_inner(self, from_side, max_rank,
                                                    return_info)
        norm = ((value.real.clamp_min(0).log() + log_scale) / 2).exp()
        return (norm, info) if return_info else norm

    def distance(self,
                 other: 'TensorGrid',
                 *,
                 from_side: str = 'up',
                 max_rank: Optional[int] = None) -> torch.Tensor:
        """
        Returns the absolute Frobenius distance by double-layer contraction.

        Uses the two squared norms and the real part of the overlap. For
        nearly equal operands, cancellation can lose accuracy. Use differences
        of evaluated entries to resolve small errors on a sample set. See
        :meth:`inner` for the boundary sweep options.
        """
        if other is self:
            return self._cores[0][0].real.new_zeros(())
        opts = dict(from_side=from_side, max_rank=max_rank)
        inner = self.inner(other, **opts)
        squared = self.norm(**opts).square() + other.norm(**opts).square()
        return (squared - 2 * inner.real).clamp_min(0).sqrt()

    def normalized_overlap(self,
                           other: 'TensorGrid',
                           *,
                           from_side: str = 'up',
                           max_rank: Optional[int] = None) -> torch.Tensor:
        """
        Returns the overlap divided by both Frobenius norms, preserving phase.

        Zero-norm operands raise ``ValueError``. See :meth:`inner` for the
        boundary sweep options.
        """
        value, log_scale, _ = self._scaled_inner(other, from_side, max_rank,
                                                False)
        left, left_scale, _ = self._scaled_inner(self, from_side, max_rank,
                                                 False)
        right, right_scale, _ = other._scaled_inner(
            other, from_side, max_rank, False)
        if (left.real <= 0) or (right.real <= 0):
            raise ValueError('Normalized overlap requires nonzero norms')

        log_denominator = (left.real.log() + right.real.log()
                           + left_scale + right_scale) / 2
        return value * (log_scale - log_denominator).exp()

    def fidelity(self,
                 other: 'TensorGrid',
                 *,
                 from_side: str = 'up',
                 max_rank: Optional[int] = None) -> torch.Tensor:
        """Returns the squared magnitude of :meth:`normalized_overlap`."""
        overlap = self.normalized_overlap(other, from_side=from_side,
                                          max_rank=max_rank)
        return overlap.abs().square()

    def normalize(self,
                  *,
                  from_side: str = 'up',
                  max_rank: Optional[int] = None) -> 'TensorGrid':
        """
        Scales the represented tensor to unit Frobenius norm in-place.

        The scale is distributed over all cores. A zero or non-finite norm
        estimate raises ``ValueError``. See :meth:`inner` for the boundary
        sweep options.
        """
        value, log_scale, _ = self._scaled_inner(self, from_side,
                                                max_rank, False)
        log_norm = (value.real.clamp_min(0).log() + log_scale) / 2
        if not torch.isfinite(log_norm):
            raise ValueError('Normalization requires a finite, nonzero norm')

        rescale = (-log_norm / self.n_sites).exp()
        self._cores = tuple(tuple(core * rescale for core in row)
                            for row in self._cores)
        return self

    def canonicalize_minimal(
        self,
        *,
        max_iter: int = 1000,
        lr: float = 1e-2,
        rtol: float = 1e-6,
        method: str = 'adam',
        stagnation_rtol: float = 1e-8,
        patience: int = 10,
        return_info: bool = False,
    ) -> Union['TensorGrid', Tuple['TensorGrid', MinimalCanonicalInfo]]:
        r"""
        Approaches the minimal canonical form in-place.

        Minimizes the sum of squared core norms over invertible virtual
        gauges. Explicit factors are absorbed before the gauge search,
        which holds the represented tensor and rank profile fixed. The
        search uses detached cores and applies the final gauges to the
        original tensors.

        Parameters
        ----------
        max_iter : int, optional
            Maximum number of optimization iterations.
        lr : float, optional
            Adam learning rate or first-order step size.
        rtol : float, optional
            Tolerance for the relative Gram imbalance.
        method : {'adam', 'gradient'}, optional
            Optimizer, as in
            :meth:`~tensorkrowch.formats.TR.canonicalize_minimal`.
        stagnation_rtol : float, optional
            Relative change in imbalance below which an iteration is stable.
        patience : int, optional
            Number of consecutive stable iterations required to stop.
        return_info : bool, optional
            If ``True``, also returns the stopping information.

        Returns
        -------
        TensorGrid or tuple[TensorGrid, MinimalCanonicalInfo]
            This format and optional diagnostics.

        Examples
        --------
        >>> grid = tk.formats.TensorGrid([[torch.ones(2, 1)] * 2])
        >>> _, info = grid.canonicalize_minimal(return_info=True)
        >>> info.converged
        True
        """
        _validate_minimal_options(max_iter, lr, rtol, stagnation_rtol,
                                  patience, method, return_info)
        cores = [core for row in self._effective_cores() for core in row]
        orbit = GaugeOrbit(cores, self._grid.connections)
        transformed, info = _minimize_orbit(
            orbit, max_iter, lr, rtol, method, stagnation_rtol,
            patience, return_info)
        self._set_cores(self._grid.rows(
            cores if transformed is None else transformed), None)

        return (self, info) if return_info else self

    def canonicalize_vidal(
        self,
        *,
        max_iter: int = 100,
        rtol: float = 1e-6,
        return_info: bool = False,
    ) -> Union['TensorGrid', Tuple['TensorGrid', VidalCanonicalInfo]]:
        r"""
        Brings the grid into an approximate Vidal gauge in-place.

        Belief propagation on the norm network estimates the Gram matrices
        on both sides of each link. The SVD of their combined square roots
        gives diagonal factors and invertible changes of basis. The change
        of gauge preserves the represented tensor and all ranks. On grids
        with cycles, local isometry depends on message convergence.

        This follows the gauging procedure in `Gauging tensor networks with
        belief propagation <https://arxiv.org/abs/2306.17837>`_.
        The diagonal factors are stored explicitly in :attr:`factors` and
        can be absorbed using :meth:`materialize_factors`.

        Parameters
        ----------
        max_iter : int, optional
            Maximum number of synchronous message updates.
        rtol : float, optional
            Tolerance for the maximum relative message change.
        return_info : bool, optional
            If ``True``, also returns message and isometry diagnostics.

        Returns
        -------
        TensorGrid or tuple[TensorGrid, VidalCanonicalInfo]
            This format and optional diagnostics.

        Examples
        --------
        >>> grid = tk.formats.TensorGrid([[torch.eye(2), torch.eye(2)]])
        >>> _, info = grid.canonicalize_vidal(return_info=True)
        >>> info.converged
        True
        >>> torch.allclose(grid.contract_dense(), torch.eye(2))
        True
        """
        _positive_int(max_iter, 'max_iter')
        if isinstance(rtol, bool) or not isinstance(rtol, Real):
            raise TypeError('`rtol` should be a real number')
        if not isfinite(rtol) or rtol <= 0:
            raise ValueError('`rtol` should be finite and positive')
        if not isinstance(return_info, bool):
            raise TypeError('`return_info` should be bool type')

        cores = [core for row in self._effective_cores() for core in row]
        orbit = GaugeOrbit(cores, self._grid.connections)
        transformed, factors, info = _apply_vidal_orbit(
            orbit, max_iter, rtol, return_info)
        factors = self._grid._split_edges(factors) if factors else None
        self._set_cores(self._grid.rows(transformed), factors)

        return (self, info) if return_info else self
