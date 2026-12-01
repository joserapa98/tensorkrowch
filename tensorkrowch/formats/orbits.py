"""
This script contains:

    Public classes:
        * MinimalCanonicalInfo
        * GaugeOrbit
        * TensorRingOrbit
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple, Union

import torch

from tensorkrowch.utils import scale_tensor, truncated_svd


if TYPE_CHECKING:
    from tensorkrowch.formats.formats1d import TR, TRM


@dataclass(frozen=True)
class MinimalCanonicalInfo:
    """
    Convergence information returned by minimal canonicalization.

    Parameters
    ----------
    iterations : int
        Number of gauge optimization iterations; zero for TT/TTM.
    converged : bool
        Whether a relative imbalance or stagnation criterion was met;
        ``True`` for TT/TTM. Stagnation need not imply a small imbalance.
    gram_imbalance : torch.Tensor or None
        Final relative Gram imbalance, as returned by
        :meth:`GaugeOrbit.gram_imbalance` with ``relative=True``;
        ``None`` for TT/TTM.
    stop_reason : str or None
        ``'tolerance'``, ``'stagnation'``, ``'max_iter'`` or
        ``'numerical_failure'`` for iterative gauge searches; ``'vidal'`` for TT/TTM.
        ``None`` when no reason is supplied.
    """

    iterations: int  # Number of optimization iterations executed
    converged: bool  # Whether a stopping criterion was met
    gram_imbalance: Optional[torch.Tensor]  # Final relative Gram imbalance
    stop_reason: Optional[str] = None


class GaugeOrbit:
    """
    Tensor representations related by invertible virtual gauge transforms.

    Each bond identifies two tensor axes joined in the represented contraction.
    A gauge multiplies the first core and its inverse acts on the second, so
    the contracted tensor stays unchanged. Cores and gauges may be real or
    complex. The action accepts arbitrary tensor axes, allowing geometries
    beyond chains.

    Each bond is described by ``(left_site, left_axis, right_site, right_axis)``.
    ``left_site`` and ``right_site`` index the two cores, while ``left_axis``
    and ``right_axis`` select their connected axes. For cores shaped
    ``(left_rank, in_dim, right_rank)``, the bond ``(0, -1, 1, -3)`` connects
    the right rank of core 0 to the left rank of core 1.

    Parameters
    ----------
    cores : sequence of torch.Tensor
        Nonempty collection of tensors. Containers are copied and tensor
        references retained.
    bonds : sequence of tuple[int, int, int, int]
        Connections ``(left_site, left_axis, right_site, right_axis)``.
        Joined axis dimensions should match. Negative axes are accepted.
    """

    def __init__(self,
                 cores: Sequence[torch.Tensor],
                 bonds: Sequence[Tuple[int, int, int, int]]) -> None:
        if isinstance(cores, (str, bytes)) or not isinstance(cores, Sequence):
            raise TypeError('`cores` should be a nonempty tensor sequence')
        if isinstance(bonds, (str, bytes)) or not isinstance(bonds, Sequence):
            raise TypeError('`bonds` should be a sequence of axis connections')
        self.cores = tuple(cores)
        self.bonds = tuple(bonds)

        if not self.cores or not all(isinstance(core, torch.Tensor)
                                     for core in self.cores):
            raise TypeError('`cores` should be a nonempty tensor sequence')

        for left_site, left_axis, right_site, right_axis in self.bonds:
            for site, axis in [(left_site, left_axis), (right_site, right_axis)]:
                if isinstance(site, bool) or not isinstance(site, int) or not (
                    0 <= site < len(self.cores)):
                    raise ValueError(
                        'Gauge bonds should select valid tensor sites')
                if isinstance(axis, bool) or not isinstance(axis, int) or not (
                        -self.cores[site].ndim <= axis < self.cores[site].ndim):
                    raise ValueError(
                        'Gauge bonds should select valid tensor axes')
            if left_site == right_site:
                ndim = self.cores[left_site].ndim
                if (left_axis % ndim) == (right_axis % ndim):
                    raise ValueError(
                        'A gauge bond should connect two distinct tensor axes')
            if self.cores[left_site].shape[left_axis] != \
                self.cores[right_site].shape[right_axis]:
                raise ValueError('Gauge bond dimensions should match')

    def apply(self, gauges: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """
        Applies invertible gauges at the configured bonds.

        Parameters
        ----------
        gauges : sequence of torch.Tensor
            One square invertible gauge per configured bond, matching its rank
            and core dtype/device. The first core is multiplied by the gauge;
            its inverse acts on the second core through a linear solve.

        Returns
        -------
        list[torch.Tensor]
            Transformed cores. Multiplication and inverse solve preserve the
            contracted tensor. Gauges must be invertible. Singular gauges may
            cause ``torch.linalg.solve`` to raise ``torch.linalg.LinAlgError``.

        Examples
        --------
        >>> orbit = tk.formats.GaugeOrbit([torch.eye(2), torch.eye(2)],
        ...                               [(0, 1, 1, 0)])
        >>> cores = orbit.apply([2 * torch.eye(2)])
        >>> torch.allclose(cores[0] @ cores[1], torch.eye(2))
        True
        >>> identity = torch.eye(2, dtype=torch.complex128)
        >>> orbit = tk.formats.GaugeOrbit([identity, identity], [(0, 1, 1, 0)])
        >>> gauge = torch.matrix_exp(1j * identity)
        >>> cores = orbit.apply([gauge])
        >>> torch.allclose(cores[0] @ cores[1], identity)
        True
        """
        if isinstance(gauges, (str, bytes)) or not isinstance(gauges, Sequence):
            raise TypeError('`gauges` should be a sequence of tensors')
        gauges = list(gauges)
        if len(gauges) != len(self.bonds):
            raise ValueError('There should be one gauge per virtual bond')

        cores = list(self.cores)
        for gauge, (left_site, left_axis,
                    right_site, right_axis) in zip(gauges, self.bonds):
            rank = cores[left_site].shape[left_axis]

            if not isinstance(gauge, torch.Tensor):
                raise TypeError('Gauges should be tensors')
            if gauge.shape != (rank, rank):
                raise ValueError(
                    'Gauge dimensions should match the virtual bond')
            if (gauge.device != cores[left_site].device) or (
                gauge.dtype != cores[left_site].dtype):
                raise ValueError(
                    'Gauges and cores should share device and dtype')

            # Apply the gauge and its inverse at the joined virtual axes.
            left_core = cores[left_site].movedim(left_axis, -1)
            cores[left_site] = (left_core @ gauge).movedim(-1, left_axis)

            right_core = cores[right_site].movedim(right_axis, 0)
            transformed = torch.linalg.solve(gauge, right_core.reshape(rank, -1))
            cores[right_site] = transformed.reshape(right_core.shape).\
                movedim(0, right_axis)

        return cores

    def objective(self, gauges: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        Computes the objective used for minimal canonicalization: half the sum
        of the squared Frobenius norms of the cores after applying the gauges.

        Parameters
        ----------
        gauges : sequence of torch.Tensor
            One square invertible gauge per configured bond, matching its rank
            and core dtype/device, as in :meth:`apply`.

        Returns
        -------
        torch.Tensor
            Real scalar objective retaining gradients through gauges.
        """
        return sum(core.abs().square().sum() / 2 for core in self.apply(gauges))

    def gram_matrices(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        r"""
        Constructs the left and right Gram matrices at each configured bond.

        For each bond, the left core is reshaped into :math:`L_b` with the
        bond axis in its columns; the right core becomes :math:`R_b` with
        that axis in its rows. All other axes, including structural batches,
        are contracted to form :math:`L_b^\dagger L_b` and
        :math:`R_b R_b^\dagger`. These are individual-core contractions,
        not contracted subchains.

        Returns
        -------
        list[tuple[torch.Tensor, torch.Tensor]]
            One ``(left_gram, right_gram)`` pair per bond, in the order of
            ``bonds``. Both matrices have shape ``(rank, rank)`` and retain
            gradients through the cores. Returns an empty list without bonds.

        Examples
        --------
        >>> orbit = tk.formats.GaugeOrbit([2 * torch.eye(2), torch.eye(2)],
        ...                               [(0, 1, 1, 0)])
        >>> left, right = orbit.gram_matrices()[0]
        >>> left
        tensor([[4., 0.],
                [0., 4.]])
        >>> right
        tensor([[1., 0.],
                [0., 1.]])
        """
        grams = []
        for left_site, left_axis, right_site, right_axis in self.bonds:
            left_core, right_core = self.cores[left_site], self.cores[right_site]

            left_matrix = left_core.movedim(left_axis, -1).reshape(
                -1, left_core.shape[left_axis])
            right_matrix = right_core.movedim(right_axis, 0).reshape(
                right_core.shape[right_axis], -1)

            left_gram = left_matrix.transpose(-2, -1).conj() @ left_matrix
            right_gram = right_matrix @ right_matrix.transpose(-2, -1).conj()
            grams.append((left_gram, right_gram))

        return grams

    def gram_imbalance(self, relative: bool = False) -> torch.Tensor:
        r"""
        Measures the joint Gram-matrix imbalance across the bonds.

        Uses the left and right Gram matrices from :meth:`gram_matrices`
        to compute

        .. math::

            D = \sqrt{\sum_b
                \left\|L_b^\dagger L_b - R_b R_b^\dagger\right\|_F^2}.

        With ``relative=True``, returns :math:`D / \sum_i\|A_i\|_F^2`,
        where :math:`A_i` are the current cores. This is the norm of the
        gradient of their joint log-norm along Hermitian gauge directions,
        following Definition 5.9 of `The minimal canonical form of a tensor
        network <https://arxiv.org/pdf/2209.14358>`_. The denominator is twice
        :meth:`objective` at identity gauges, not the squared norm of the
        contracted tensor. The relative measure is unchanged by a common
        rescaling of all cores; all-zero cores have zero imbalance.

        Equality of these matrices at every bond is necessary and sufficient
        for minimizing :meth:`objective` over the gauge orbit, that is, for
        being in minimal canonical form. Structural batch axes are summed
        in these contractions, so the condition concerns the total objective.

        This method compares individual cores. The open-chain minimal
        canonical condition instead compares contracted left/right subchains;
        its implicit Vidal representation need not have zero local imbalance.

        Parameters
        ----------
        relative : bool
            Whether to divide by the sum of squared core norms.

        Returns
        -------
        torch.Tensor
            Joint absolute or relative Gram imbalance. This measures
            stationarity of the core-norm objective, not reconstruction error
            or distance to a minimal canonical form.
        """
        if not isinstance(relative, bool):
            raise TypeError('`relative` should be bool type')
        if not self.bonds:
            return self.cores[0].real.new_zeros(())

        imbalances = [(left - right).norm()
                      for left, right in self.gram_matrices()]

        imbalance = torch.stack(imbalances).norm()
        if relative:
            norm_squared = sum(core.abs().square().sum() for core in self.cores)
            if norm_squared == 0:
                return imbalance
            imbalance = imbalance / norm_squared
        return imbalance


class TensorRingOrbit(GaugeOrbit):
    """
    Gauge-related representations of a finite tensor ring.

    Gauges act on adjacent virtual axes, including the closing bond. The
    objective and Gram imbalance support both real and complex cores.

    Parameters
    ----------
    format : TR or TRM
        Cyclic format supplying cores with explicit bond factors absorbed.
        Matrix input/output axes are combined for the gauge action.
    """

    def __init__(self, format: Union['TR', 'TRM']) -> None:
        if not format._cyclic:
            raise ValueError('TensorRingOrbit requires a cyclic format')
        cores = format._effective_cores()
        super().__init__(cores, [(site, -1, (site + 1) % len(cores), -3)
                                 for site in range(len(cores))])


def _validate_minimal_options(max_iter: int,
                              lr: float,
                              rtol: float,
                              stagnation_rtol: float,
                              patience: int,
                              method: str,
                              return_info: bool) -> None:
    """Checks the options for iterative minimal canonicalization."""
    if not isinstance(return_info, bool):
        raise TypeError('`return_info` should be bool type')
    if not isinstance(method, str):
        raise TypeError('`method` should be str type')
    if method not in ('adam', 'gradient'):
        raise ValueError("`method` should be 'adam' or 'gradient'")
    for name, value in [('max_iter', max_iter), ('patience', patience)]:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f'`{name}` should be int type')
        if value < 1:
            raise ValueError(f'`{name}` should be positive')
    for name, value in [('lr', lr), ('rtol', rtol),
                        ('stagnation_rtol', stagnation_rtol)]:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f'`{name}` should be a real number')
        if not isfinite(value) or value <= 0:
            raise ValueError(f'`{name}` should be finite and positive')


def _minimize_orbit(
        orbit: GaugeOrbit,
        max_iter: int,
        lr: float,
        rtol: float,
        method: str,
        stagnation_rtol: float,
        patience: int,
        return_info: bool
    ) -> Tuple[Optional[List[torch.Tensor]], Optional[MinimalCanonicalInfo]]:
    """Fits invertible gauges on detached cores, then applies them once."""
    if not all(torch.isfinite(core).all() for core in orbit.cores):
        raise ValueError('Minimal canonicalization requires finite cores')

    detached = GaugeOrbit(
        [core.detach() for core in orbit.cores], orbit.bonds)
    scale = max(core.abs().amax().item() for core in detached.cores)
    if (scale == 0) or not orbit.bonds:
        info = MinimalCanonicalInfo(
            0, True, orbit.cores[0].real.new_zeros(()), 'tolerance')
        return None, info if return_info else None
    detached.cores = tuple(core / scale for core in detached.cores)

    best_gauge = [torch.eye(core.shape[axis], dtype=core.dtype,
                            device=core.device)
                  for site, axis, _, _ in orbit.bonds
                  for core in (orbit.cores[site],)]
    best_loss = detached.objective(best_gauge).item()
    converged, iterations = False, 0
    stop_reason = 'max_iter'
    previous_error, stagnant_steps = None, 0
    with torch.set_grad_enabled(method == 'adam'):
        if method == 'adam':
            parameters = [torch.zeros_like(gauge, requires_grad=True)
                          for gauge in best_gauge]
            optimizer = torch.optim.Adam(parameters, lr=lr)
        else:
            gauges = list(best_gauge)

        for _ in range(max_iter):
            iterations += 1
            if method == 'adam':
                optimizer.zero_grad()
                gauges = [torch.matrix_exp(
                    (parameter + parameter.transpose(-2, -1).conj()) / 2)
                    for parameter in parameters]
            if not all(torch.isfinite(gauge).all() for gauge in gauges):
                stop_reason = 'numerical_failure'
                break

            try:
                cores = detached.apply(gauges)
            except torch.linalg.LinAlgError:
                stop_reason = 'numerical_failure'
                break
            loss = sum(core.abs().square().sum() / 2 for core in cores)
            current = GaugeOrbit(cores, orbit.bonds)
            with torch.no_grad():
                error = current.gram_imbalance(relative=True)
            if not torch.isfinite(loss) or not torch.isfinite(error):
                stop_reason = 'numerical_failure'
                break

            loss_value = loss.item()
            if loss_value < best_loss:
                best_loss = loss_value
                best_gauge = [gauge.detach() for gauge in gauges]
            error_value = error.item()
            if previous_error is not None:
                error_scale = max(error_value, previous_error)
                change = abs(error_value - previous_error) / (
                    error_scale if error_scale > 0 else 1)
                stagnant_steps = (stagnant_steps + 1
                                  if change <= stagnation_rtol else 0)
            previous_error = error_value

            if (error_value <= rtol) or (stagnant_steps >= patience):
                converged = True
                stop_reason = ('tolerance' if error_value <= rtol
                               else 'stagnation')
                best_gauge = [gauge.detach() for gauge in gauges]
                break

            if method == 'adam':
                loss.backward()
                if not all(torch.isfinite(parameter.grad).all()
                           for parameter in parameters):
                    stop_reason = 'numerical_failure'
                    break
                if iterations < max_iter:
                    optimizer.step()
            elif iterations < max_iter:
                increments = [torch.matrix_exp(-lr * (left - right) /
                                               (2 * loss))
                              for left, right in current.gram_matrices()]
                gauges = [gauge @ increment
                          for gauge, increment in zip(gauges, increments)]

    # Apply the stopping iterate or the best finite fallback.
    transformed = orbit.apply(best_gauge)
    info = None
    if return_info:
        imbalance = GaugeOrbit(transformed, orbit.bonds).gram_imbalance(
            relative=True)
        info = MinimalCanonicalInfo(iterations, converged, imbalance,
                                    stop_reason)
    return transformed, info


@dataclass(frozen=True)
class VidalCanonicalInfo:
    """
    Diagnostics from a grid Vidal gauge.

    Parameters
    ----------
    iterations : int
        Number of synchronous belief propagation iterations.
    converged : bool
        Whether the relative message change met the requested tolerance.
    message_error : torch.Tensor
        Maximum relative change over all directed messages.
    isometry_error : torch.Tensor
        Maximum relative distance of a trace-normalized local Gram matrix
        from the normalized identity. Zero is a local isometry up to scale.
    """

    iterations: int
    converged: bool
    message_error: torch.Tensor
    isometry_error: torch.Tensor


def _multiply_axis(core: torch.Tensor,
                   axis: int,
                   matrix: torch.Tensor) -> torch.Tensor:
    """Left-multiplies the selected axis by a matrix."""
    return (core.movedim(axis, -1) @ matrix.mT).movedim(-1, axis)


def _weighted_gram(core: torch.Tensor,
                   axis: int,
                   incoming: Sequence[Tuple[int, torch.Tensor]]
                   ) -> torch.Tensor:
    """Contracts the incoming Gram matrices on the other virtual axes."""
    weighted = core
    for other_axis, weight in incoming:
        if other_axis != axis:
            weighted = _multiply_axis(weighted, other_axis, weight)

    rank = core.shape[axis]
    matrix = core.movedim(axis, -1).reshape(-1, rank)
    weighted = weighted.movedim(axis, -1).reshape(-1, rank)
    gram = matrix.mH @ weighted
    return (gram + gram.mH) / 2


def _positive_root(message: torch.Tensor) -> torch.Tensor:
    """Takes an invertible square root without removing unsupported modes."""
    eigvals, vectors = torch.linalg.eigh(message)
    floor = eigvals[-1] * torch.finfo(eigvals.dtype).eps
    roots = eigvals.clamp_min(floor).sqrt()
    return (vectors * roots) @ vectors.mH


@torch.no_grad()
def _vidal_orbit(orbit: GaugeOrbit,
                 max_iter: int,
                 rtol: float) -> Tuple[list, list, list, int, torch.Tensor]:
    """Estimates directed messages and fits two transforms per virtual edge."""
    cores = tuple(scale_tensor(core.detach())[0] for core in orbit.cores)
    adjacency = [[] for _ in cores]
    directions = []
    messages = []
    for edge, (first, axis, second, other_axis) in enumerate(orbit.bonds):
        rank = cores[first].shape[axis]
        identity = torch.eye(rank, dtype=cores[first].dtype,
                             device=cores[first].device) / rank
        messages.extend((identity, identity))
        directions.extend(((first, axis), (second, other_axis)))
        adjacency[first].append((axis, 2 * edge + 1))
        adjacency[second].append((other_axis, 2 * edge))

    for iterations in range(1, max_iter + 1):
        updated = []
        changes = []
        for previous, (site, axis) in zip(messages, directions):
            incoming = [(other_axis, messages[index])
                        for other_axis, index in adjacency[site]]
            gram = _weighted_gram(cores[site], axis, incoming)
            trace = gram.trace().real
            message = gram / trace if trace > 0 else previous
            updated.append(message)
            changes.append((message - previous).norm() / previous.norm())

        messages = updated
        error = torch.stack(changes).max()
        if error <= rtol:
            break

    left, right, factors = [], [], []
    for first, second in zip(messages[::2], messages[1::2]):
        # Virtual contraction is bilinear, so the opposite root is transposed.
        x, y = _positive_root(first), _positive_root(second).mT
        u, singular, vh = truncated_svd(x @ y)
        left.append(torch.linalg.solve(x, u).mT)
        right.append(torch.linalg.solve(y.mT, vh.mT).mT)
        factors.append(singular)

    return left, right, factors, iterations, error


def _vidal_isometry_error(
        cores: Sequence[torch.Tensor],
        bonds: Sequence[Tuple[int, int, int, int]],
        factors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Measures the local Vidal isometry residuals up to scalar factors."""
    weights = [[] for _ in cores]
    for (first, axis, second, other_axis), factor in zip(bonds, factors):
        # Normalize each spectrum before squaring to avoid a scale dependence.
        spectrum, _ = scale_tensor(factor)
        diagonal = torch.diag(spectrum.square()).to(cores[first].dtype)
        weights[first].append((axis, diagonal))
        weights[second].append((other_axis, diagonal))

    residuals = []
    for core, incoming in zip(cores, weights):
        core, _ = scale_tensor(core)
        for axis, weight in incoming:
            gram = _weighted_gram(core, axis, incoming)
            trace = gram.trace().real
            gram = gram / torch.where(trace > 0, trace, 1)
            rank = weight.shape[0]
            identity = torch.eye(rank, dtype=core.dtype, device=core.device)
            residuals.append((gram * rank - identity).norm() / rank ** 0.5)
    return torch.stack(residuals).max()


def _apply_vidal_orbit(
        orbit: GaugeOrbit,
        max_iter: int,
        rtol: float,
        return_info: bool
    ) -> Tuple[list, list, Optional[VidalCanonicalInfo]]:
    """Applies the fitted Vidal gauge while retaining core gradients."""
    if not all(torch.isfinite(core).all() for core in orbit.cores):
        raise ValueError('Vidal canonicalization requires finite cores')
    if not orbit.bonds:
        zero = orbit.cores[0].real.new_zeros(())
        info = VidalCanonicalInfo(0, True, zero, zero) if return_info else None
        return list(orbit.cores), [], info

    left, right, factors, iterations, error = _vidal_orbit(
        orbit, max_iter, rtol)
    cores = list(orbit.cores)
    for (first, axis, second, other_axis), lmat, rmat in zip(
            orbit.bonds, left, right):
        cores[first] = _multiply_axis(cores[first], axis, lmat)
        cores[second] = _multiply_axis(cores[second], other_axis, rmat)

    info = None
    if return_info:
        with torch.no_grad():
            residual = _vidal_isometry_error(cores, orbit.bonds, factors)
        info = VidalCanonicalInfo(iterations, bool(error <= rtol), error,
                                  residual)
    return cores, factors, info
