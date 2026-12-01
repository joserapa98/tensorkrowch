"""Tests for serial grid recursion and its local opening strategies."""

from math import prod

import opt_einsum
import pytest
import torch

from tensorkrowch.decompositions.als import ConvergencePolicy, SamplingPolicy
from tensorkrowch.decompositions.sketching import (
    ALSGridOpener, CallableGridOpener, TGRSS, tg_rss)
from tensorkrowch.decompositions.sketching.phi import PhiOperator
from tensorkrowch.decompositions.sketching.tg import _compress_boundary
from tensorkrowch.decompositions.sources import CallableTensorSource
from tensorkrowch.formats.formats2d import TensorGrid, _Grid


def _sketch(shape):
    return torch.cartesian_prod(
        *[torch.arange(2)] * prod(shape)).reshape(-1, *shape)


class TestTGRSS:  # MARK: TestTGRSS

    @pytest.mark.parametrize('shape,center', [
        ((1, 1), None), ((1, 4), (0, 2)), ((4, 1), (2, 0)),
        ((2, 3), (0, 2)), ((3, 3), (1, 1)),
    ])
    def test_recovers_product_grid_in_all_directions(self, shape, center):
        source = TensorGrid([
            [torch.tensor([1., 2.], dtype=torch.float64).reshape(
                2, *([1] * len(_Grid(shape).axes((row, col)))))
             for col in range(shape[1])] for row in range(shape[0])])

        result = TGRSS(source).fit(
            _sketch(shape), rank=1, center=center, collect_metrics=True,
            generator=torch.Generator().manual_seed(5))

        start = center if center is not None else (0, 0)
        assert result.metadata['visit_order'][0] == start
        assert set(result.metadata['visit_order']) == set(_Grid(shape).sites)
        assert len(result.metadata['visit_order']) == prod(shape)
        assert result.rank == source.rank
        torch.testing.assert_close(
            result.contract_dense(), source.contract_dense())
        assert result.metrics.errors[0].relative < 1e-12

    def test_callable_receives_lazy_phi_and_fixed_boundaries(self):
        shape = (3, 3)
        samples = _sketch(shape)
        data = torch.arange(2 ** prod(shape), dtype=torch.float64)
        data = data.reshape(*([2] * prod(shape)))
        incoming = {}

        def open_grid(target, rank, *, shape, fixed_cores, context):
            assert isinstance(target, PhiOperator)
            assert target.tensor is None
            selection = torch.zeros(1, prod(shape), dtype=torch.long)
            inputs = target.configuration_batch(selection).as_tensor()
            torch.testing.assert_close(
                target.evaluate(selection), data[tuple(inputs.unbind(1))])
            fiber_base = selection[:, :-1]
            fiber = target.fiber(len(target.shape) - 1, fiber_base)
            torch.testing.assert_close(
                fiber[..., 0], target.evaluate(selection))
            assert target.tensor is None

            incoming[context['site']] = context['incoming']
            grid = _Grid(shape)
            cores = [fixed_cores[i][j] if fixed_cores[i][j] is not None
                     else torch.ones(
                         grid.core_shape((i, j), target.shape[site], rank),
                         dtype=data.dtype)
                     for site, (i, j) in enumerate(grid.sites)]
            return TensorGrid(grid.rows(cores))

        result = tg_rss(
            data, samples, rank=1, shape=shape, center=(1, 1),
            grid_opener=CallableGridOpener(open_grid), collect_metrics=True)

        assert incoming[(1, 1)] == ()
        assert incoming[(0, 0)] == ('D', 'R')
        assert incoming[(2, 2)] == ('U', 'L')
        assert all(not info['materialized']
                   for info in result.metadata['local_openings'])

    def test_altered_fixed_core_is_rejected(self):
        data = torch.ones(2, 2)

        def open_grid(target, rank, *, shape, fixed_cores, context):
            return TensorGrid([[torch.full((2, 1), 2.),
                                torch.ones(2, 1)]]) if context['incoming'] \
                else TensorGrid([[torch.ones(2, 1), torch.ones(2, 1)]])

        with pytest.raises(ValueError, match='preserve all'):
            tg_rss(data, _sketch((1, 2)), rank=1, shape=(1, 2),
                   grid_opener=CallableGridOpener(open_grid))

    def test_prescribed_grid_ranks_survive_boundary_truncation(self):
        shape = (3, 3)
        ranks = (((2, 3), (2, 2), (3, 2)), ((2, 3, 2), (2, 2, 3)))
        generator = torch.Generator().manual_seed(3)
        data = torch.ones(*([2] * prod(shape)), dtype=torch.float64)

        def open_grid(target, rank, *, shape, fixed_cores, context):
            grid = _Grid(shape)
            return TensorGrid(grid.rows([
                fixed_cores[i][j] if fixed_cores[i][j] is not None
                else torch.randn(
                    grid.core_shape((i, j), target.shape[k], rank),
                    dtype=data.dtype, generator=generator)
                for k, (i, j) in enumerate(grid.sites)]))

        result = tg_rss(
            data, _sketch(shape), rank=ranks, shape=shape,
            max_boundary_rank=2, collect_metrics=True,
            grid_opener=CallableGridOpener(open_grid))

        assert result.rank == ranks
        assert len(result.metrics.truncations) > 0
        for record in result.metrics.truncations:
            assert record.phase == 'boundary'
            assert record.selected_rank <= 2


class TestALSGridOpener:  # MARK: TestALSGridOpener

    def test_sampled_route_only_queries_selected_entries(self, monkeypatch):
        requested = []

        def evaluate(indices):
            requested.append(indices)
            return torch.ones(indices.shape[0], dtype=torch.float64)

        def forbid_materialization(*args, **kwargs):
            raise AssertionError('The local target was materialized')

        monkeypatch.setattr(PhiOperator, 'materialize', forbid_materialization)
        source = CallableTensorSource(
            evaluate, in_dim=(5, 7), dtype=torch.float64)
        opener = ALSGridOpener({
            'sampler': SamplingPolicy(2),
            'convergence': ConvergencePolicy(max_sweeps=4),
        })
        samples = torch.cartesian_prod(torch.arange(5), torch.arange(7))

        result = tg_rss(
            source, samples, rank=1, shape=(1, 2), grid_opener=opener,
            batch_size=4, generator=torch.Generator().manual_seed(5))

        assert requested
        assert max(values.shape[0] for values in requested) <= 4
        torch.testing.assert_close(
            result.contract_dense(), torch.ones(5, 7, dtype=torch.float64))


class TestBoundaryCompression:  # MARK: TestBoundaryCompression

    @pytest.mark.parametrize('axis', [0, 1])
    def test_rank_one_rounding_matches_dense_svd(self, axis):
        generator = torch.Generator().manual_seed(4)
        dtype = torch.complex128
        first = torch.randn((2, 1, 1, 3, 2),
                            generator=generator, dtype=dtype)
        second = torch.randn((4, 1, 2, 5, 1),
                             generator=generator, dtype=dtype)
        if axis == 0:
            first = first.permute(0, 2, 1, 4, 3)
            second = second.permute(0, 2, 1, 4, 3)

        records = []
        left, right = _compress_boundary(
            [first, second], [1], axis=axis, site=0, records=records)
        if axis == 0:
            first = first.permute(0, 2, 1, 4, 3)
            second = second.permute(0, 2, 1, 4, 3)
            left = left.permute(0, 2, 1, 4, 3)
            right = right.permute(0, 2, 1, 4, 3)

        original = first.reshape(6, 2) @ second.movedim(2, 0).reshape(2, 20)
        compressed = left.reshape(6, 1) @ right.reshape(1, 20)
        u, s, vh = torch.linalg.svd(original, full_matrices=False)
        torch.testing.assert_close(compressed, (u[:, :1] * s[:1]) @ vh[:1])
        torch.testing.assert_close(
            records[0].discarded_sq_norm, s[1:].square().sum())


def test_five_by_five_boundaries_match_independent_rectangular_contractions():
    geometry = _Grid((5, 5))
    ranks = geometry.ranks(2)
    generator = torch.Generator().manual_seed(32)
    source = TensorGrid(geometry.rows([
        torch.randn(geometry.core_shape(site, 2, ranks),
                    generator=generator, dtype=torch.complex128)
        for site in geometry.sites]))
    samples = torch.randint(2, (32, geometry.n_sites), generator=generator)
    batch_axis = 3 * geometry.n_sites

    def open_grid(target, rank, *, shape, fixed_cores, context):
        local = _Grid(shape)
        cores = []
        for site, component in zip(local.sites, target.components):
            if isinstance(component, tuple):
                index, _ = component
                i, j = geometry.sites[index]
                cores.append(source.cores[i][j])
                continue

            # Contract the source rectangle directly, leaving one group of
            # external links per direction in the TensorGrid axis order.
            region = component.region.sites
            present = {}
            operands = []
            for index, values in zip(region, component.values):
                i, j = geometry.sites[index]
                axes = geometry.axes((i, j))
                links = geometry.labels((i, j))[1:]
                operands.extend((source.cores[i][j][values],
                                 (batch_axis, *links)))
                for direction, label in zip(axes, links):
                    present.setdefault(label, []).append(direction)

            external = tuple(label for direction in local.axes(site)
                             for label, names in present.items()
                             if names == [direction])
            reference = opt_einsum.contract(
                *operands, (batch_axis, *external)).reshape(
                    local.core_shape(site, component.n_unique, rank))
            i, j = site
            fixed = fixed_cores[i][j]
            if fixed is not None:
                torch.testing.assert_close(fixed, reference)
            cores.append(reference if fixed is None else fixed)
        return TensorGrid(local.rows(cores))

    result = TGRSS(source).fit(
        samples, rank=2, center=(2, 2), max_boundary_rank=16,
        grid_opener=CallableGridOpener(open_grid))
    assert result.rank == ranks
    assert sum(core.numel() for row in result.cores for core in row) == 512
    validation = torch.randint(2, (256, geometry.n_sites), generator=generator)
    torch.testing.assert_close(result.evaluate(validation),
                               source.evaluate(validation))
