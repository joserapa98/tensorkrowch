"""
This script contains:

    Internal validation functions:
        * _normalize_positive_int
        * _normalize_dims
        * _normalize_rank

    Internal index utilities:
        * _match_indices
        * _ravel_indices
        * _unravel_indices
"""

from math import prod
from typing import Optional, Sequence, TYPE_CHECKING, Tuple, Union

import torch


if TYPE_CHECKING:
    from tensorkrowch.formats.formats2d import TensorGrid, _Grid

    from tensorkrowch.decompositions.sources.base import BaseSource


def _normalize_positive_int(value: int, name: str) -> int:
    """Validates one positive integer without accepting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'`{name}` should be int type')
    if value < 1:
        raise ValueError(f'`{name}` should be positive')
    return value


def _normalize_dims(dimensions: Sequence[int],
                    name: str,
                    *,
                    allow_empty: bool = False) -> Tuple[int, ...]:
    """Normalizes positive dimensions, optionally allowing a scalar shape."""
    if isinstance(dimensions, (str, bytes)) or \
            not isinstance(dimensions, Sequence):
        raise TypeError(f'`{name}` should be a sequence of integers')
    dimensions = tuple(dimensions)
    if not dimensions and not allow_empty:
        raise ValueError(f'`{name}` should contain at least one dimension')
    for axis, dimension in enumerate(dimensions):
        _normalize_positive_int(dimension, f'{name}[{axis}]')
    return dimensions


def _normalize_rank(rank: Union[int, Sequence[int]],
                    n_links: int) -> Tuple[int, ...]:
    """Normalizes one positive rank per link, including an empty TT link set."""
    if isinstance(rank, int):
        return (_normalize_positive_int(rank, 'rank'),) * n_links
    ranks = _normalize_dims(rank, 'rank', allow_empty=n_links == 0)
    if len(ranks) != n_links:
        raise ValueError(
            f'`rank` should contain {n_links} values, one per link')
    return ranks


def _match_indices(indices: torch.Tensor,
                    reference: torch.Tensor) -> torch.Tensor:
    """Maps coordinate rows to unique reference-row positions, or ``-1``."""
    if not indices.shape[1]:
        return indices.new_full((indices.shape[0],),
                                0 if reference.shape[0] else -1)
    unique, inverse = torch.unique(torch.cat((reference, indices)),
                                    dim=0, return_inverse=True)
    count = reference.shape[0]
    positions = inverse.new_full((unique.shape[0],), -1)
    positions[inverse[:count]] = torch.arange(count, device=inverse.device)
    return positions[inverse[count:]]


def _ravel_indices(indices: torch.Tensor,
                   dimensions: Sequence[int]) -> torch.Tensor:
    """Flattens valid row-major multi-indices, including scalar shapes."""
    if prod(dimensions) - 1 > torch.iinfo(torch.int64).max:
        raise ValueError('Global row ids exceed int64 capacity; use indices')
    flat = torch.zeros(indices.shape[0], dtype=torch.long,
                       device=indices.device)
    for site, dimension in enumerate(dimensions):
        flat = flat * dimension + indices[:, site]
    return flat


def _unravel_indices(flat_ids: torch.Tensor,
                     dimensions: Sequence[int]) -> torch.Tensor:
    """Unflattens valid row-major ids, including scalar shapes and empty batches."""
    if not dimensions:
        return flat_ids.new_empty((flat_ids.shape[0], 0))
    remainder = flat_ids
    indices = []
    for dimension in reversed(dimensions):
        indices.append(torch.remainder(remainder, dimension))
        remainder = torch.div(remainder, dimension, rounding_mode='floor')
    return torch.stack(tuple(reversed(indices)), dim=1)


def _grid_source(
    source: Union[torch.Tensor, 'BaseSource', 'TensorGrid'],
    shape: Optional[Sequence[int]],
) -> Tuple['BaseSource', '_Grid']:
    """Prepares a scalar discrete source and its row-major grid geometry."""
    from tensorkrowch.formats.formats2d import TensorGrid, _Grid

    from tensorkrowch.decompositions.sources.callable import CallableTensorSource
    from tensorkrowch.decompositions.sources.factory import as_tensor_source
    from tensorkrowch.decompositions.sources.quantics import CallableQuanticsSource

    if isinstance(source, TensorGrid):
        grid = _Grid(source.shape if shape is None else shape)
        if grid.shape != source.shape:
            raise ValueError('`shape` should match the TensorGrid shape')
        source = CallableTensorSource(
            source.evaluate,
            in_dim=tuple(dim for row in source.in_dim for dim in row),
            dtype=source.dtype,
            device=source.device)
    else:
        if shape is None:
            raise ValueError('`shape` is required without a TensorGrid source')
        grid = _Grid(shape)
        source = as_tensor_source(source)

    if (not source.is_discrete_tensor) or source.is_matrix or \
            isinstance(source, CallableQuanticsSource) or source.n_batches:
        raise ValueError('`source` should be an unbatched discrete vector')
    if (source.n_sites != grid.n_sites) or \
            (source.in_sites != tuple(range(grid.n_sites))) or \
            (source.out_shape != ()):
        raise ValueError(
            '`source` should provide one scalar per row-major grid index')
    return source, grid
