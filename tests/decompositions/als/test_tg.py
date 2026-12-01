"""Tests for tensor grid alternating least squares."""

from math import prod

import pytest
import torch

import tensorkrowch as tk

from tensorkrowch.decompositions.als import tg


def _contract_grid(cores):
    """Contracts a 2x2 grid directly in its public core layout."""
    return torch.einsum('iab,jac,kbd,ldc->ijkl',
                        *(core for row in cores for core in row))


def _example_cores(dtype, seed):
    """Returns a grid with different horizontal and vertical ranks."""
    generator = torch.Generator().manual_seed(seed)
    shapes = (((2, 2, 1), (3, 2, 2)), ((2, 1, 2), (2, 2, 2)))
    return tuple(tuple(torch.randn(shape, dtype=dtype, generator=generator)
                       for shape in row) for row in shapes)


class _FiberSource(tk.decompositions.CallableTensorSource):
    """Tracks queries made by ALS while forbidding dense materialization."""

    def __init__(self, tensor):
        self.fibers = []
        self.sizes = []
        super().__init__(self._entries, in_dim=tensor.shape,
                         dtype=tensor.dtype, device=tensor.device)
        self._tensor = tensor

    def _entries(self, indices):
        self.sizes.append(indices.shape[0])
        return self._tensor[tuple(indices.mT)]

    def fiber(self, configurations, site, values=None):
        self.fibers.append((site, configurations.batch_size))
        return super().fiber(configurations, site, values)

    def contract_dense(self):
        raise AssertionError('Sampled TGALS should query active fibers')


class TestTGALS:  # MARK: TestTGALS

    @pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
    def test_exact_update_with_fixed_cores(self, dtype):
        cores = _example_cores(dtype, 42)
        target = _contract_grid(cores)
        initial = _example_cores(dtype, 43)
        fixed = ((None, cores[0][1]), cores[1])

        result = tg.TGALS(target, shape=(2, 2)).fit(
            initial_cores=initial, fixed_cores=fixed,
            convergence=tk.decompositions.ConvergencePolicy(max_sweeps=1),
            collect_metrics=True)

        assert isinstance(result, tk.decompositions.TGDecomposition)
        assert torch.equal(result.cores[0][1], fixed[0][1])
        assert torch.equal(result.cores[1][0], fixed[1][0])
        assert torch.equal(result.cores[1][1], fixed[1][1])
        assert result.metadata['fixed_sites'] == [(0, 1), (1, 0), (1, 1)]
        assert len(result.metrics.local_solves) == 1

        torch.testing.assert_close(
            _contract_grid(result.cores), target, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize('budget', [15, 10 ** 9])
    def test_sampled_fit_with_exhaustive_fibers(self, budget):
        cores = _example_cores(torch.complex128, 44)
        target = _contract_grid(cores)
        fixed = ((None, cores[0][1]), cores[1])
        initial = _example_cores(torch.complex128, 45)
        source = _FiberSource(target)
        n_samples = prod(target.shape[1:])

        convergence = tk.decompositions.ConvergencePolicy(
            max_sweeps=2, error_samples=5)
        exact = tg.tg_als(
            target, shape=(2, 2), initial_cores=initial, fixed_cores=fixed,
            convergence=convergence)
        sampled = tg.tg_als(
            source, shape=(2, 2), initial_cores=initial, fixed_cores=fixed,
            sampler=tk.decompositions.SamplingPolicy(
                budget, n_reuse_sweeps=2),
            convergence=convergence)

        assert source.fibers == [(0, n_samples)]
        assert source.sizes == [5, n_samples * target.shape[0]]
        assert sampled.metadata['error_evaluation']['estimated']
        torch.testing.assert_close(sampled.contract_dense(),
                                   exact.contract_dense(),
                                   rtol=1e-12, atol=1e-12)

    def test_random_damping_preserves_fixed_interfaces(self):
        target = torch.ones(2, 2, 2, dtype=torch.complex128)
        engine = tg.TGALS(target, shape=(1, 3))
        fixed = (torch.randn(2, 3, dtype=target.dtype), None, None)

        def initialize(damping):
            generator = torch.Generator().manual_seed(11)
            return engine._initial_cores(
                3, None, fixed, damping, target, generator)

        random = initialize(0.)
        damped = initialize(1.)
        weights = torch.tensor([1., 0.5, 1. / 3], dtype=target.real.dtype)

        assert torch.equal(damped[0], fixed[0])
        torch.testing.assert_close(damped[1], random[1] * weights)
        torch.testing.assert_close(damped[2], random[2] * weights)

    def test_single_site_fitting_and_verbose(self):
        target = torch.tensor([1., 2.])
        result = tg.tg_als(target, 1, shape=(1, 1), verbose=3)

        torch.testing.assert_close(result.cores[0][0], target)

    def test_invalid_damping_and_fixed_core_args(self):
        target = torch.ones(2, 2)
        engine = tg.TGALS(target, shape=(1, 2))

        with pytest.raises(ValueError, match='init_damping'):
            engine.fit(rank=2, init_damping=float('inf'))

        with pytest.raises(ValueError, match='init_damping'):
            engine.fit(initial_cores=((torch.ones(2, 1), torch.ones(2, 1)),),
                       init_damping=1.)

        with pytest.raises(ValueError, match='fixed_cores'):
            engine.fit(rank=2, fixed_cores=((None, torch.ones(2, 3)),))
