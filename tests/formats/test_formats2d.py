"""Tests for raw-tensor formats on an open grid."""

import pytest
import torch

import tensorkrowch as tk

from tensorkrowch.formats.formats2d import _Grid


def _make_grid(shape, dtype=torch.float64):
    geometry = _Grid(shape)
    ranks = geometry.ranks(2)
    generator = torch.Generator().manual_seed(17)
    cores = [
        torch.randn(geometry.core_shape(site, 2, ranks), dtype=dtype,
                    generator=generator)
        for site in geometry.sites
    ]
    return tk.formats.TensorGrid(geometry.rows(cores))


class TestTensorGrid:  # MARK: TestTensorGrid

    def test_dense_layout(self):
        grid = _make_grid((2, 2))
        top, bottom = grid.cores
        expected = torch.einsum('aij,bik,cjl,dkl->abcd',
                                *top, bottom[0], bottom[1].transpose(1, 2))
        torch.testing.assert_close(grid.contract_dense(), expected)

    @pytest.mark.parametrize('shape', [(1, 1), (1, 4), (3, 1), (2, 3)])
    @pytest.mark.parametrize('side', ['up', 'down', 'left', 'right'])
    @pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
    def test_boundary_contraction(self, shape, side, dtype):
        grid = _make_grid(shape, dtype)
        dense = grid.contract_dense()
        indices = torch.cartesian_prod(
            *[torch.arange(2)] * grid.n_sites).reshape(-1, grid.n_sites)

        values = grid.evaluate(indices, from_side=side)
        torch.testing.assert_close(values, dense.flatten())
        torch.testing.assert_close(grid.norm(from_side=side), dense.norm())
        torch.testing.assert_close(grid.fidelity(grid, from_side=side),
                                   dense.real.new_tensor(1))

    def test_embedded_inputs_match_dense_and_preserve_gradients(self):
        grid = _make_grid((2, 2), torch.float32)
        generator = torch.Generator().manual_seed(93)
        data = torch.randn(2, 3, 4, 2, dtype=torch.complex128,
                           generator=generator, requires_grad=True)
        expected = torch.einsum(
            '...i,...j,...k,...l,ijkl->...', *data.unbind(2),
            grid.to(dtype=data.dtype).contract_dense())
        actual = grid.evaluate(data, n_batches=2)

        torch.testing.assert_close(actual, expected)
        grad, = torch.autograd.grad(actual.abs().square().sum(), data,
                                    retain_graph=True)
        reference, = torch.autograd.grad(expected.abs().square().sum(), data)
        torch.testing.assert_close(grad, reference)

    def test_boundary_truncation_records_energy(self):
        grid = _make_grid((2, 3))
        indices = torch.zeros(4, grid.n_sites, dtype=torch.long)
        _, info = grid.evaluate(indices, max_rank=1, return_info=True)

        assert isinstance(info, tk.formats.BoundaryTTInfo)
        assert info.cuts
        assert all(cut.rank == 1 for cut in info.cuts)
        assert (info.discarded_sq_norm > 0).all()
        torch.testing.assert_close(
            info.discarded_sq_norm,
            sum(cut.discarded_sq_norm for cut in info.cuts))

    @pytest.mark.parametrize('side', ['up', 'down', 'left', 'right'])
    def test_evaluation_matches_model(self, side):
        grid = _make_grid((2, 3))
        indices = torch.zeros(3, grid.n_sites, dtype=torch.long)
        indices[1].fill_(1)
        inputs = torch.nn.functional.one_hot(indices, 2).to(grid.dtype)
        model = tk.models.PEPS(tensors=[list(row) for row in grid.cores])
        expected = model(inputs, from_side=side)
        torch.testing.assert_close(grid.evaluate(indices, from_side=side),
                                   expected)

    @pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
    def test_overlap_and_normalization(self, dtype):
        grid = _make_grid((2, 2), dtype)
        other = tk.formats.TensorGrid([
            [core + 1 for core in row] for row in grid.cores])
        reference = grid.contract_dense()
        dense = other.contract_dense()
        torch.testing.assert_close(grid.inner(other),
                                   (reference.conj() * dense).sum())
        torch.testing.assert_close(grid.distance(other),
                                   (reference - dense).norm())
        other.normalize()
        torch.testing.assert_close(other.norm(), dense.real.new_tensor(1))
        zero = tk.formats.TensorGrid([[torch.zeros(2)]])
        with pytest.raises(ValueError, match='nonzero'):
            zero.normalize()

    def test_invalid_replacement_leaves_original_cores(self):
        grid = _make_grid((1, 3))
        original = grid.cores

        with pytest.raises(ValueError):
            grid.replace_cores((0, 0),
                               [[torch.ones(2, 4, dtype=grid.dtype)]])
        assert grid.cores == original

    @pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
    def test_vidal_gauge_and_absorption(self, dtype):
        grid = _make_grid((2, 3), dtype)
        reference = grid.contract_dense()
        rank = grid.rank
        _, info = grid.canonicalize_vidal(
            max_iter=200, rtol=1e-9, return_info=True)

        assert grid.rank == rank
        assert info.converged
        assert info.isometry_error < 1e-7
        assert grid.factors[0][0][0].is_floating_point()
        torch.testing.assert_close(grid.contract_dense(), reference)
        grid.absorb_factor((0, 1), 'left').materialize_factors()
        assert grid.factors is None
        torch.testing.assert_close(grid.contract_dense(), reference)

    @pytest.mark.parametrize('method', ['adam', 'gradient'])
    def test_minimal_gauge_preserves_tensor(self, method):
        grid = _make_grid((2, 2), torch.complex128)
        reference = grid.contract_dense()
        rank = grid.rank

        _, info = grid.canonicalize_minimal(
            max_iter=30, method=method, return_info=True)

        assert grid.rank == rank
        assert torch.isfinite(info.gram_imbalance)
        torch.testing.assert_close(grid.contract_dense(), reference)

    def test_degenerate_vidal_factor_keeps_rank(self):
        grid = tk.formats.TensorGrid([
            [torch.tensor([[1., 0.], [2., 0.]], dtype=torch.float64)] * 2])
        reference = grid.contract_dense()
        grid.canonicalize_vidal()
        assert grid.rank == (((2,),), ())
        torch.testing.assert_close(grid.contract_dense(), reference)
