"""Tests for TG-SVD."""

import pytest
import torch

import tensorkrowch as tk


@pytest.mark.parametrize('method', ['sequential', 'hierarchical'])
@pytest.mark.parametrize('shape', [(1, 1), (1, 3), (3, 1), (2, 3)])
@pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
def test_tg_svd_exact(method, shape, dtype):
    generator = torch.Generator().manual_seed(6)
    n_sites = shape[0] * shape[1]
    in_dim = (2, 3, 2, 2, 3, 2)[:n_sites]
    tensor = torch.randn(*in_dim, dtype=dtype, generator=generator)
    result = tk.decompositions.tg_svd(
        tensor, shape=shape, method=method, collect_metrics=True)

    assert isinstance(result, tk.decompositions.TGDecomposition)
    assert result.shape == shape
    assert result.dtype == dtype
    torch.testing.assert_close(result.contract_dense(), tensor)
    assert result.metrics.errors[0].relative < 1e-12


@pytest.mark.parametrize('method', ['sequential', 'hierarchical'])
def test_tg_svd_stored_ranks(method):
    rank = (((4,), (3,)), ((2, 5),))
    tensor = torch.ones((2,) * 4, dtype=torch.float64)
    source = tk.decompositions.CallableTensorSource(
        lambda indices: tensor[tuple(indices.T)], in_dim=tensor.shape)
    engine = tk.decompositions.TGSVD(source, shape=(2, 2))

    assert engine.source is source
    result = engine.fit(rank, method=method, rtol=1e-12,
                        collect_metrics=True)
    assert result.rank == rank
    assert result.metrics.truncations[0].selected_rank == 1
    torch.testing.assert_close(result.contract_dense(), tensor)


@pytest.mark.parametrize('method', ['sequential', 'hierarchical'])
def test_tg_svd_reports_dense_error(method):
    tensor = torch.eye(4, dtype=torch.float64).reshape(2, 2, 2, 2)
    result = tk.decompositions.tg_svd(
        tensor, shape=(2, 2), rank=1, method=method, collect_metrics=True)
    error = (result.contract_dense() - tensor).norm()

    assert error > 0
    torch.testing.assert_close(result.metrics.errors[0].absolute, error)


def test_tg_svd_infers_tensor_grid_shape():
    source = tk.formats.TensorGrid([[torch.arange(2.).reshape(2, 1),
                                     torch.arange(3.).reshape(3, 1)]])
    result = tk.decompositions.TGSVD(source).fit(1)
    torch.testing.assert_close(result.contract_dense(), source.contract_dense())
