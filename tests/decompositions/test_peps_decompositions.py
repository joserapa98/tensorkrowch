"""Compatibility test for the historical PEPS decomposition module."""

import torch

from tensorkrowch.formats.formats2d import TensorGrid

from tensorkrowch.decompositions.peps_decompositions import peps_rss


def test_legacy_peps_rss_reconstructs_a_separable_grid():
    coordinates = torch.cartesian_prod(*(torch.arange(2),) * 4)
    samples = coordinates.reshape(-1, 2, 2)

    def function(data):
        return (data.to(torch.float64) + 1).flatten(1).prod(1)

    def embedding(data):
        return torch.nn.functional.one_hot(data, 2).to(torch.float64)

    cores = peps_rss(function, embedding, samples, domain=torch.arange(2),
                     rank=1, max_rank=1, cum_percentage=1.0, verbose=False)

    dense = TensorGrid(cores).contract_dense().flatten()
    torch.testing.assert_close(dense, function(samples))
