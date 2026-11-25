Decompositions
==============

.. currentmodule:: tensorkrowch.decompositions

Decomposition algorithms approximate tensors and functions as tensor trains
(TT), tensor rings (TR), or their matrix and Quantics extensions. The usual
workflow is to describe the input with a **source**, construct a decomposition
**engine**, and call its **fit** method. Optional strategy objects configure
steps such as sampling, local optimization and convergence.

.. code-block:: python

   import torch
   import tensorkrowch as tk

   d = tk.decompositions
   source = d.DenseTensorSource(torch.randn(4, 5, 6, 4))
   engine = d.TTSVD(source)
   result = engine.fit(rank=4)
   approximation = result.contract_dense()

Results are numerical :doc:`formats` with additional fit diagnostics. A TT
has open boundaries; a TR connects the first and last core with a cyclic
bond. Both are supported throughout the guide.

Choosing a method
-----------------

.. list-table::
   :header-rows: 1
   :widths: 22 28 25 25

   * - Approach
     - Input and intended use
     - Tensor train
     - Tensor ring
   * - SVD
     - A finite tensor that fits in memory; successive matrix factorizations.
     - :class:`TTSVD`
     - :class:`TRSVD`
   * - Alternating least squares
     - Fit chosen ranks by optimizing cores, using all entries or sampled rows.
     - :class:`TTALS`
     - :class:`TRALS`
   * - Recursive sketching from samples
     - An evaluable source and configurations defining the region of interest.
     - :class:`TTRSS`
     - :class:`TRRSS`
   * - Recursive sketching with operators
     - A finite source and selected fibers, marginalizations or TT sketches.
     - :class:`TTRS`
     - Apply :class:`TT2TR` to the resulting TT if needed.
   * - Conversion and spectral recovery
     - Convert an existing TT, or recover an exact TR by spectral methods.
     - The TT is the input to conversion.
     - :class:`TT2TR`, :class:`BLOSTR`, :class:`BLOSTRSVD`

The examples use engine objects. Functions such as :func:`tt_svd`,
:func:`tr_als` and :func:`tt_rss` provide shorter interfaces for a single fit.
The :doc:`decompositions_api` lists their complete signatures and all
configurable components.

Describing the input
--------------------

A source separates how values are obtained from how they are decomposed.
Choose one of the following :class:`BaseSource` implementations:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Source
     - Use it for
   * - :class:`DenseTensorSource`
     - A PyTorch tensor with one axis per variable.
   * - :class:`SparseTensorSource`
     - Indexed entries of a finite tensor; unstored entries are zero.
   * - :class:`FormatSource`
     - An existing tensor format, TT cores, or an MPS/MPO model.
   * - :class:`CallableTensorSource`
     - A function of finite discrete indices, with explicit input dimensions.
   * - :class:`CallableSource`
     - A function of continuous inputs, for sampled sketching with embeddings.
   * - :class:`CallableQuanticsSource`
     - A coordinate function discretized into digit sites on a Quantics grid.

For example, a discrete callable evaluates a batch of index configurations:

.. code-block:: python

   def function(indices):
       return (indices.to(torch.float64) + 1).prod(dim=1)

   source = d.CallableTensorSource(function, in_dim=(4, 4, 4, 4))
   engine = d.TTSVD(source)
   result = engine.fit(rank=2)

Sources expose :meth:`BaseSource.evaluate` for configurations,
:meth:`BaseSource.fiber` to vary one input, and
:meth:`BaseSource.contract_dense` to materialize a finite tensor. Configuration
columns follow ``in_sites``; :class:`ConfigurationBatch` can explicitly group
index or feature inputs. Vector sources use ``in_sites`` to select evaluated
variables; unselected axes remain open in the output.

Dense tensors can also be passed directly to engines that accept them.
:func:`as_tensor_source` provides the corresponding adaptation explicitly.
SVD materializes even sparse or callable sources; ALS and sampled sketching
can query their entries without constructing the complete tensor.

Dataset constructors
^^^^^^^^^^^^^^^^^^^^

Use ``SparseTensorSource.from_data`` for discrete empirical masses.
``CallableSource.from_data`` describes continuous data, optionally smoothed
with a kernel. ``CallableTensorSource.from_data`` and
``CallableQuanticsSource.from_data`` provide the corresponding finite and
quantized constructions. For example:

.. code-block:: python

   dataset = torch.rand(64, 3)
   source = d.CallableSource.from_data(
       dataset, kernel=d.gaussian_kernel, bandwidth=0.2)

:func:`gaussian_kernel` also works independently on query coordinates and
kernel centers. See each ``from_data`` method for weights and domain options.

SVD decompositions
------------------

SVD methods factor a finite tensor into smaller cores. They provide direct
decompositions without iterative core optimization. The engine materializes
the source at construction; repeated fits reuse that prepared tensor.

TT-SVD
^^^^^^

:class:`TTSVD` applies successive truncated SVDs along an open chain, following
Oseledets' tensor train construction [ttsvd]_.

.. code-block:: python

   axis = torch.arange(1, 5, dtype=torch.float64)
   tensor = torch.einsum('i,j,k,l->ijkl', axis, axis, axis, axis) + 1
   source = d.DenseTensorSource(tensor)
   engine = d.TTSVD(source)
   result = engine.fit(rank=2, collect_metrics=True)
   approximation = result.contract_dense()

``rank`` is an upper bound at each cut. ``cutoff``, ``atol``, ``rtol`` and
``cum_percentage`` select singular values according to
:func:`~tensorkrowch.utils.truncated_svd`. In particular, SVD ``rtol`` limits
the discarded **squared** singular-value mass relative to the total squared
mass; it is not a relative residual stopping criterion. Multiple criteria
use the most restrictive retained rank.

TT-SVD accepts a shared integer rank cap or one cap per internal bond, with
``n_sites - 1`` entries. For example, ``rank=[2, 3, 2]`` bounds the three
internal bonds of a four-site TT. ``rank=None`` imposes no cap; without other
truncation criteria, all reduced-SVD dimensions are retained, including
numerical zeros. It supports leading structural batches declared through
``DenseTensorSource(..., n_batches=...)``.

TR-SVD
^^^^^^

:class:`TRSVD` constructs a cyclic chain, based on the TR-SVD approach of
Zhao et al. [trdecomp]_. This implementation starts with an interior
bipartition and decomposes the two resulting subchains, rather than using
the original one-direction construction.

.. code-block:: python

   axis = torch.arange(1, 5, dtype=torch.float64)
   tensor = torch.einsum('i,j,k,l->ijkl', axis, axis, axis, axis) + 1
   source = d.DenseTensorSource(tensor)
   engine = d.TRSVD(source, center=2)
   result = engine.fit(rank=2, collect_metrics=True)
   approximation = result.contract_dense()

Here ``center`` identifies the first site of the right subchain: the initial
SVD acts at the cut immediately to its left. It must satisfy
``1 <= center < n_sites``. ``TRSVD(source).fit(rank, center=...)`` places
``rank`` first, like TT-SVD. Omitting ``center`` uses the cut configured in
the constructor, whose default is the middle cut.

An integer ``rank`` caps every TR bond, including the cyclic bond; its square
caps the initial matrix rank. A sequence supplies one cap per right bond,
with the cyclic bond last. The initial matrix cap is then
``rank[-1] * rank[center - 1]``. The retained dimension is factored into
cyclic and central dimensions within those caps, and each subsequent cut
uses its own bound. Any structural zero padding needed for the initial
factorization is recorded in ``metadata``. These are caps, so returned ranks
can be smaller.

The singular-value criteria are the same as in TT-SVD. TR-SVD does not support
structural batches, and its local truncation diagnostics are not a global
reconstruction bound.

For matrix sources, each input/output pair counts as one site and gets one
rank bound per bond. For Quantics sources, ranks and centers refer to digit
sites. Tensor formats, MPS and MPO inputs are adapted automatically through
``as_tensor_source``; an explicit source is retained unchanged.

Repeated fits and numerical options
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both engines allow independent fits with different truncation controls:

.. code-block:: python

   source = d.DenseTensorSource(torch.eye(4, dtype=torch.float64))
   engine = d.TTSVD(source)
   rank_one = engine.fit(rank=1)
   rank_two = engine.fit(rank=2)

``renormalize`` controls numerical scaling, and ``out_device`` selects where
final cores are stored. The exact SVD backend is configured through
:func:`~tensorkrowch.set_svd_method` or
:func:`~tensorkrowch.svd_method`. These methods need no extra strategy object
for ordinary truncation. Matrix engines are :class:`TTMSVD` and
:class:`TRMSVD`; input preparation is described below.

Alternating least squares
-------------------------

ALS optimizes one core while holding the others fixed, then visits the next
site. Use it to fit prescribed ranks, refine an existing approximation, or
fit selected observations. Unlike a direct SVD, an ALS fit depends on its
initialization and stopping criteria.

TT-ALS
^^^^^^

:class:`TTALS` uses alternating forward and reverse passes over an open
chain. This is the one-core alternating linear scheme underlying TT
optimization [ttals]_; it does not implement two-core MALS rank adaptation.

.. code-block:: python

   axis = torch.arange(1, 5, dtype=torch.float64)
   tensor = torch.einsum('i,j,k,l->ijkl', axis, axis, axis, axis) + 1
   source = d.DenseTensorSource(tensor)
   engine = d.TTALS(source)
   convergence = d.ConvergencePolicy(max_sweeps=30, rtol=1e-8)
   result = engine.fit(rank=2, convergence=convergence)

Without ``initial_cores``, initialization is random. To refine another fit,
pass its result or cores as ``initial_cores``; an SVD initialization is an
explicit composition with ``TTSVD``. ``fixed_cores`` freezes selected cores.
The default ``orthogonalize=True`` prepares and moves the orthogonality center
using QR. ``orthogonalize=False`` replaces cores directly.

For complete objectives without masks or weights, ALS factors one external
design matrix and solves all physical slices together as multiple right-hand
sides. The same reduction applies to complete sampled fibers. With
entry-dependent weights, masks or completion, ALS solves separate physical
systems without materializing a matrix of identity blocks. Their scaling,
rank cutoff and absolute or relative Tikhonov penalty are determined for the
complete core. Unknown entries are never added to a completion objective.

A rank sequence has one entry per open-chain bond, so a four-site TT uses
three entries. Each directional pass counts as one sweep.

TR-ALS
^^^^^^

:class:`TRALS` optimizes a cyclic chain using forward passes. Its cyclic
least-squares formulation follows the tensor ring approach [trdecomp]_.
Initialization, conditioning and convergence can differ from TT-ALS because
every core participates in a closed loop.

.. code-block:: python

   cores = [torch.randn(2, 4, 2, dtype=torch.float64) for _ in range(5)]
   source = d.FormatSource(tk.formats.TR(cores))
   engine = d.TRALS(source)
   convergence = d.ConvergencePolicy(
       max_sweeps=30, rtol=1e-8, keep_best=True)
   result = engine.fit(rank=2, convergence=convergence)

A TR rank sequence has one right-link rank per core. Its last entry is the
cyclic rank, so a five-site TR uses five entries. QR is a local gauge transfer
in a ring; it does not make the whole cyclic environment orthonormal.

Configuring convergence and local solves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The same objects configure both engines:

* :class:`ConvergencePolicy` sets the sweep budget, absolute and relative
  objective-error thresholds, stagnation criteria, and optional retention of
  the best approximation among the initialization and complete sweeps.
  Equal errors retain the earlier state. A stagnation threshold indicates
  little change, not necessarily a small reconstruction error. When measured,
  the objective error of the returned approximation is stored in
  ``result.metrics.errors``.
* :class:`LeastSquaresSolver` configures the PyTorch least-squares solve,
  conditioning controls and optional Tikhonov regularization.
* :class:`SamplingPolicy` replaces complete local systems with sampled rows.
  The next section lists its sampling choices.

For example, a regularized refinement can reuse a previous result:

.. code-block:: python

   source = d.DenseTensorSource(torch.ones(3, 4, 3, dtype=torch.float64))
   initial = d.TTSVD(source).fit(rank=2)
   engine = d.TTALS(source)
   solver = d.LeastSquaresSolver(l2_reg=1e-10)
   convergence = d.ConvergencePolicy(
       max_sweeps=20, stagnation_rtol=1e-8, patience=3, keep_best=True)
   result = engine.fit(
       initial_cores=initial, solver=solver, convergence=convergence)

Sampling and partial observations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass a ``SamplingPolicy`` to ``fit`` when local systems should use a subset
of rows. The policy selects topology-specific samplers internally:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Policy method
     - TT
     - TR
   * - ``"uniform"``
     - :class:`UniformRows`
     - :class:`UniformRows`
   * - ``"leverage"``
     - :class:`TTLeverageRows`, using mixed-canonical cores [ttleverage]_.
     - :class:`TRExactLeverageRows`, using cyclic Gram contractions
       [trexact]_.
   * - ``"product_leverage"``
     - Not available.
     - :class:`TRProductLeverageRows`, using a product proposal [trproduct]_.

.. code-block:: python

   source = d.DenseTensorSource(torch.ones(4, 4, 4, 4, dtype=torch.float64))
   engine = d.TTALS(source)
   sampler = d.SamplingPolicy(n_samples=64, method='leverage')
   convergence = d.ConvergencePolicy(
       max_sweeps=20, rtol=1e-8, error_samples=128)
   result = engine.fit(
       rank=2, sampler=sampler, convergence=convergence,
       collect_metrics=True)

Sampled least-squares rows are corrected using their proposal probabilities.
All sampled methods retain complete active input fibers: ``n_samples``
counts external configurations, giving ``n_samples * in_dim[site]`` scalar
rows per local system. ``n_reuse_sweeps=0`` draws fresh environments at each
site and is required for leverage proposals, which depend on the current
cores. For uniform sampling, ``n_reuse_sweeps>=1`` shares complete base
configurations within each sweep and caches the expanded fibers and their
target values. Values greater than one also reuse those targets across that
many directional sweeps. Fixed observations remain restricted to their
known entries and never expand unknown fibers.

Configurations are stored as multi-indices, one coordinate row per sample.
Sparse keys, observed-weight lookups and sampled prefix/suffix states use
these rows without encoding the complete tensor position in an integer.
``SampleBatch.indices`` supplies configurations to evaluation and environment
contractions. Optional ``SampleBatch.ids`` only selects rows of an explicit
reference table, as in observed support or a materialized system; it does
not encode a configuration and cannot replace ``indices`` in contractions.

``SamplingPolicy(zipup=False)`` selects physical slices before contracting
each core, which is the default. With ``zipup=True``, contraction with the
accumulated environment precedes physical selection. This changes only the
contraction order: samples, probabilities and residual weights are unchanged.
The option also applies to model evaluation, which uses bounded batches to
limit temporary memory. Exact ALS instead contracts cores with their physical
indices open, caching each prefix, suffix or segment only on its own variables.

Stopping errors are measured on a separate fixed uniform evaluation set,
not on each changing training sample. ``ConvergencePolicy.error_samples``
sets its budget; ``None`` requests exact evaluation. Estimated measurements
are identified in ``result.metadata['error_evaluation']``.

For missing data, pass a boolean ``mask`` to the engine constructor: true
entries participate, including observed zeros. ``weights`` separately
multiplies participating residuals before their squared norm is taken.
An ordinary sparse source still represents known zeros outside its support;
it is not automatically a completion dataset. :class:`ALSProblem` describes
these objective distinctions, and :class:`ObservedRows` exposes permanent
sparse observations for lower-level use. Neither is required for ordinary
engine fits.

TT to TR conversion and spectral recovery
-----------------------------------------

The ring module converts an existing TT to a cyclic representation. It also
provides local loop-opening strategies, reused by TR-RSS. The optimization
route combines local TR-ALS with recursive gauge transport; the spectral
route uses BLOSTR [blostr]_. The recursive enrichment and automatic block
handling are implementation extensions, not guarantees from the BLOSTR paper.

Converting an existing TT
^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`TT2TR` takes a TT rather than a source. When starting from values,
first obtain that TT using a source and another decomposition:

.. code-block:: python

   axis = torch.arange(1, 5, dtype=torch.float64)
   tensor = torch.einsum('i,j,k,l->ijkl', axis, axis, axis, axis) + 1
   source = d.DenseTensorSource(tensor)
   initial_tt = d.TTSVD(source).fit(rank=4)
   converter = d.TT2TR(initial_tt)
   result = converter.fit(rank=2, collect_metrics=True)

An integer ``rank`` specifies the local TR ranks; a sequence gives one
right-link rank per core, with the cyclic rank last. Omitting it requests
rank discovery. With optimization openers, the initial site grows into a
block when necessary to expose sufficient physical dimensions.
Discovery requires an interior ``center`` and three disjoint capacity blocks.
Its central physical dimension product must exceed the product of the external
TT bonds. Overlap with either end block raises an error before discovery SVDs,
including when ``block_boundaries=False``. Choose a more interior center or
provide ranks when the chain cannot contain three separated blocks.

One SVD of the central block, unfolding the grouped physical axes against both
external bonds, estimates its rank :math:`q` using the discovery tolerance.
The external TT bond dimensions :math:`d_L` and :math:`d_R` are used directly,
without truncating their numerical supports. The cyclic rank is estimated as

.. math::

   c = \max\left(1, \operatorname{round}\sqrt{d_L d_R / q}\right).

In ``metadata['rank_discovery']``, ``left_dim`` and ``right_dim`` store these
TT dimensions, while ``physical_rank`` stores the SVD-truncated rank :math:`q`.
Dividing all internal TT bonds by :math:`c`, rounded up, gives the preliminary
TR profile, including links inside the central block. This profile selects a
new optimization block with the same capacity criterion as prescribed ranks;
the larger discovery block does not determine the ALS problem size.
``metadata['rank_discovery']['sites']`` records the discovery block, while
``metadata['center_block']`` records the optimization block. Local ALS keeps
all physical cores separate and otherwise uses the prescribed-rank execution.
``block_center=False`` disables optimization blocking and starts from the
single site ``center`` with either prescribed or discovered ranks. The
discovery block and its separation checks are still required. Boundary blocks
cannot absorb the selected center in this mode. This option does not change
TT2TR's exact BLOSTR block selection.
Full physical rank does not cause further block growth. The inferred cyclic
rank may be one.

With ``block_boundaries=True``, discovery end blocks absorb their gauges and
split by SVD, determining their internal ranks. Prescribed end blocks use ALS
with the inherited gauge fixed. ``False`` keeps single-site ends that absorb
their gauges. Only prescribed-rank blocks may merge or start at an endpoint.

``center`` selects the initial site or the center of the discovery block.
ALS keeps prescribed ranks fixed. In exact spectral SVD splits, ``rank``
acts as a cap and an optional ``rtol`` can reduce the returned ranks. This
tolerance controls discarded squared singular-value mass, not ALS convergence.

Choosing a loop opener
^^^^^^^^^^^^^^^^^^^^^^

A loop opener factors a local target into TR cores and two external gauges.
Choose a strategy to control that factorization:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Object
     - Role
   * - :class:`ALSLoopOpener`
     - Optimize the local factors. Its ``fit_options`` accepts TR-ALS controls
       such as a solver and convergence policy.
   * - :class:`QRLoopOpener`
     - Balance an opening with QR, use another opener, restore the factors
       and optionally refine in the original target coordinates. Set
       ``balance_fixed=True`` to also balance one fixed gauge, which is
       restored exactly without optimizing it. Default is ``False``.
   * - :class:`BLOSTRLoopOpener`
     - Recover all local factors using the spectral BLOSTR algorithm.
   * - :class:`BLOSTRSVDLoopOpener`
     - Recover the first spectral factor, then split the remainder by SVD.
   * - :class:`CallableLoopOpener`
     - Supply a custom implementation of the :class:`LoopOpener` contract.

The strings ``"als"``, ``"blostr"`` and ``"blostr_svd"`` select the
corresponding built-in strategies with default settings. Use objects when
their detailed options are needed. :class:`LoopOpening` documents the
returned local factors; ordinary conversion code need not construct it.

``QRLoopOpener`` inherits the sampler and convergence settings of its ALS
opener. Refinement optimizes the original target after restoring the QR
factors, using the specified additional sweep budget. It retains the best
approximation, including the factors obtained before refinement. With
sampling, errors are measured on fixed validation entries controlled by
``ConvergencePolicy.error_samples``; otherwise, they are measured on the
complete target. Improving the validation error does not guarantee a smaller
full-tensor residual. The diagnostics include the approximation's error,
convergence information and ``error_evaluation`` identifying the measure used.

For a conversion with customized local optimization, pass a configured
opener. This example also balances each target and refines its factors:

.. code-block:: python

   cores = [torch.randn(2, 4, 2, dtype=torch.float64) for _ in range(5)]
   source = d.FormatSource(tk.formats.TR(cores))
   initial_tt = d.TTSVD(source).fit(rank=4)
   convergence = d.ConvergencePolicy(
       max_sweeps=50, rtol=1e-10, keep_best=True)
   opener = d.QRLoopOpener(d.ALSLoopOpener({
       'convergence': convergence,
   }))
   converter = d.TT2TR(initial_tt)
   result = converter.fit(rank=2, loop_opener=opener, enrich=True)

.. _tt2tr-recursion:

Recursion and enrichment
^^^^^^^^^^^^^^^^^^^^^^^^

Optimization openings are connected using a gauge recursion. The supported
choices are:

* ``"adjoint"`` / :class:`AdjointGaugeRecursion`: move QR centers, or use
  the corresponding isometries of a Vidal representation. This is the default.
* ``"pinv"`` / :class:`PinvGaugeRecursion`: use pseudoinverses of local
  TT cores or contracted blocks.
* ``"orth"`` / :class:`OrthGaugeRecursion`: use pseudoinverses of the
  learned gauges.

A configured :class:`GaugeRecursion` strategy accepts PyTorch pseudoinverse
keyword arguments. ``enrich=True`` adds orthogonal residual constraints to
the transported sample space without increasing the requested TR ranks.
``enrich_rank`` and ``enrich_rtol`` limit those extra coordinates.

Local targets and pseudoinverse recursions
"""""""""""""""""""""""""""""""""""""""""

The recursion determines both the reference TT cores used by the openings and
how a learned gauge is passed to the next opening. The following formulas
describe rightward transport without enrichment. Leftward transport exchanges
left and right; enrichment adds the residual directions described above.

Let :math:`T_k(\ell,i,r)` be the reference TT core supplied to the local
opening, :math:`A_k(a,i,b)` its recovered TR core, and
:math:`L(g,\ell,a)` the incoming gauge. Here :math:`\ell,r` are TT bond
indices, :math:`a,b` are TR bond indices, and :math:`g` is the cyclic TR
index. Define

.. math::

   M_{(\ell,i),r}=T_k(\ell,i,r),
   \qquad
   X_{(\ell,i),(g,b)}=\sum_a L(g,\ell,a)A_k(a,i,b).

The outgoing gauge :math:`R(b,r,g)` completes the approximation
:math:`T_k(\ell,i,r)\approx\sum_{g,a,b}L(g,\ell,a)A_k(a,i,b)R(b,r,g)`.
ALS minimizes this local residual with the specified opener settings. The
central opening has free external gauges; subsequent openings hold the
incoming gauge fixed. For a block, the physical indices are grouped in these
formulas, while ALS still optimizes its individual TR cores.

Both ``"pinv"`` and ``"orth"`` use the input's effective TT cores as
:math:`T_k`: each explicit bond factor is absorbed into the right virtual axis
of the core immediately to its left. Neither strategy canonicalizes the TT or
moves its orthogonality center. This rule applies whether or not the input
has Vidal data.

* ``"pinv"`` computes :math:`E=M^+X` and reshapes :math:`E` into the next
  fixed incoming gauge. This minimizes :math:`\|ME-X\|_F^2`, with the
  minimum-norm convention of the pseudoinverse. For an initial block,
  :math:`M` is the unfolding of the entire contracted reference block.
* ``"orth"`` instead dualizes the learned outgoing gauge. If
  :math:`G_{r,(b,g)}=R(b,r,g)`, the next left gauge satisfies
  :math:`L_{\mathrm{next}}(g,r,b)=(G^+)_{(b,g),r}`. Thus :math:`GG^+`
  is the orthogonal projector onto the column space of :math:`G`, with
  numerical support controlled by the pseudoinverse tolerances. This operation
  does not solve the TT-core coordinate problem :math:`ME\approx X`.

With the same opener and initialization, these two strategies therefore
start from the same central problem. Their inherited gauges, and hence the
later local problems, can differ.

Adjoint recursion without Vidal data
"""""""""""""""""""""""""""""""""""

For ``"adjoint"`` without valid Vidal data, TT2TR first prepares a mixed
canonical TT centered at ``center``. The central target is consequently an
orthogonality center. After opening a site or block, it factorizes the
rightward unfolding as :math:`M=QF`, with :math:`Q^\dagger Q=I`, and computes
:math:`E=Q^\dagger X`. It absorbs :math:`F` into the next reference core
before opening that core. The reference TT is preserved, and its
orthogonality center moves to the next local target. The left branch uses
the mirrored operation. Here :math:`\dagger` denotes conjugate transpose.

Adjoint recursion with Vidal data
""""""""""""""""""""""""""""""""

For valid :class:`~tensorkrowch.formats.VidalGauge` data, ``"adjoint"`` uses
the stored Schmidt spectra instead of performing those QRs. To describe
arbitrary absorption powers, write the stored core and remaining bond factor
as

.. math::

   B_k=\Lambda_{k-1}^{b_{k-1}}\Gamma_k\Lambda_k^{a_k},
   \qquad D_k=\Lambda_k^{1-a_k-b_k}.

At bond :math:`k`, :math:`a_k` is the power absorbed into core :math:`k`
and :math:`b_k` the power absorbed into core :math:`k+1`. Missing endpoint
spectra are identities. For ``"adjoint"``, a singleton ALS target is the
stored :math:`B_k`; a block target contracts these cores with each internal
:math:`D_k` once. External Schmidt powers are not added to make every target
an orthogonality center.

In contrast, the effective singleton target used by ``"pinv"`` and
``"orth"`` is

.. math::

   \widehat B_k=B_kD_k
   =\Lambda_{k-1}^{b_{k-1}}\Gamma_k\Lambda_k^{1-b_k}.

The common Vidal forms therefore give the following local targets:

.. list-table::
   :header-rows: 1
   :widths: 18 12 35 35

   * - Vidal form
     - :math:`(a,b)`
     - ``adjoint`` target
     - ``pinv`` / ``orth`` target
   * - Explicit
     - :math:`(0,0)`
     - :math:`\Gamma_k`
     - :math:`\Gamma_k\Lambda_k`
   * - Implicit
     - :math:`(1/2,1/2)`
     - :math:`\Lambda_{k-1}^{1/2}\Gamma_k\Lambda_k^{1/2}`
     - Same as ``adjoint``
   * - Inverse
     - :math:`(1,1)`
     - :math:`\Lambda_{k-1}\Gamma_k\Lambda_k`
     - :math:`\Lambda_{k-1}\Gamma_k`

Only the inverse Vidal ``"adjoint"`` target in this table is generally an
orthogonality center at every site. Explicit and implicit targets retain
their own local Frobenius metric, even though the transport uses isometries.

For rightward Vidal transport, let :math:`M` now unfold :math:`B_k` and
form :math:`X` from the learned factors as above. The implementation computes

.. math::

   H=\Lambda_{k-1}^{1-b_{k-1}}\otimes I_{n_k},\qquad
   Q=HM\Lambda_k^{-a_k}
     =\operatorname{mat}(\Lambda_{k-1}\Gamma_k),
   \qquad
   E=\Lambda_k^{b_k-1}Q^\dagger HX.

The rows of :math:`H` act on :math:`(\ell,i)`; the final Schmidt power acts
on the outgoing TT coordinate. It converts the isometric coordinates into
the powers required by the next stored target. Leftward transport uses
:math:`\Gamma_k\Lambda_k`, weights the incoming right axis by
:math:`\Lambda_k^{1-a_k}`, and converts the outgoing left coordinates with
:math:`\Lambda_{k-1}^{a_{k-1}-1}`. Inverse powers act only on nonzero
Schmidt support; exact zero values remain zero.

In particular, implicit Vidal gives the same central ALS target for all
three strategies, but generally different transport. On nonzero Schmidt
support, its adjoint formula is the weighted coordinate solve

.. math::

   E_{\mathrm{adjoint}}
   =\Lambda_k^{-1/2}Q^\dagger HX
   =\underset{E}{\operatorname{argmin}}\;\|H(ME-X)\|_F^2,
   \qquad H=\Lambda_{k-1}^{1/2}\otimes I_{n_k}.

The ``"pinv"`` formula instead minimizes :math:`\|ME-X\|_F^2`. They agree
for an exactly representable :math:`X` with unique supported coordinates,
but need not agree when :math:`X` has a residual outside the column space of
:math:`M`. Isometric transport does not make these two metrics identical.
``QRLoopOpener`` may additionally balance and refine any of these local
problems; that is independent of the reference TT preparation described here.

Exact spectral recovery
^^^^^^^^^^^^^^^^^^^^^^^

BLOSTR is intended for exact spectral structure under its dimensional and
genericity assumptions [blostr]_. Choosing a BLOSTR opener in ``TT2TR``
selects an exact propagation route: recover the central factors, absorb
square gauges into neighbors and continue with SVDs. It does not use the
optimization gauge recursions or enrichment.

The exact route selects the smallest interior block containing ``center``
whose two external TT bond dimensions agree. It searches both directions
without a physical-capacity requirement. Equal-size choices favor a balanced
block, then the leftmost one. If no interior block qualifies, the complete
chain is opened. This selection does not guarantee recovery by every
spectral opener: an internal rank bottleneck can require ``blostr_svd``
with a joint Gaussian projection. Full BLOSTR retains its uniform-rank and
injectivity requirements; physical blocking to meet them is left to the user.
With uniform TT bond dimensions the selected central block has one site.
For either opener, a multi-site spectral block with ``projection='slices'``
emits a warning recommending ``projection='gaussian'``.
Full BLOSTR also warns before rejecting unequal local TR ranks, recommending
BLOSTR-SVD instead. If a physical dimension is smaller than the product of
its TR ranks, it warns to block the input TT (or group axes of a dense input).
This dimension condition is necessary for injectivity, but meeting it does
not guarantee full-rank unfoldings or nonsingular slice environments.

The standalone engines :class:`BLOSTR` and :class:`BLOSTRSVD` instead recover
a TR from a finite source. Their constructors accept ``source`` and
``out_device`` and materialize the complete tensor once. Subsequent ``fit``
calls can vary ranks, projection choices and random generators without
reevaluating the source:

.. code-block:: python

   cores = [torch.randn(2, 4, 2, dtype=torch.float64) for _ in range(5)]
   tensor = tk.formats.TR(cores).contract_dense()
   source = d.DenseTensorSource(tensor)
   engine = d.BLOSTR(source)
   result = engine.fit(rank=2, projection='gaussian')

``rank=None`` discovers spectral multiplicities using balanced k-means.
Before each spectral ratio, both projected matrices are truncated to the
product of the cyclic and adjacent ranks. The eigendecomposition is performed
in that reduced space and its eigenvectors are lifted to the physical axis.
With ``rank=None``, the common numerical slice rank is estimated first by
applying ``cutoff``, ``atol``, ``rtol`` and ``cum_percentage`` to the four
projected matrices and taking the minimum retained numerical rank. These
controls have the same meaning as in :func:`~tensorkrowch.utils.truncated_svd`.
With prescribed TR ranks, the corresponding spectral rank must survive all
four truncations; otherwise that projection attempt is rejected.

``cluster_atol`` bounds the absolute within-cluster dispersion when discovering
multiplicities. Numerically null singular values and eigenvalues are filtered
using scale-dependent machine-precision thresholds. ``n_attempts`` limits the
projection attempts, and ``n_iters``/``n_restarts`` configure clustering.
Balanced clustering uses an experimental CPU Hungarian solver with repeated
center slots. Each assignment minimizes squared distances subject to equal
group sizes; the full clustering still depends on its initialization. For
``q`` eigenvalues, each assignment costs :math:`O(q^3)` time and
:math:`O(q^2)` memory. This implementation is intended for modest ranks and
is not optimized for large spectral problems.

``generator``, ``collect_metrics`` and ``verbose`` have their usual fit roles.
:class:`BLOSTRSVD` uses the same SVD controls both in the spectral projections
and in its tail TT-SVD. Without explicit tail controls or ranks, a numerical
threshold accounts for the conditioning of the recovered first core. Both
engines preserve the source's matrix grouping, Quantics coordinates and
input-site selection in the result. Structural batches and continuous sources
are unsupported.

The functions :func:`tr_blostr` and :func:`tr_blostr_svd` delegate to these
engines and accept the same sources, including a tensor directly. Configured
:class:`BLOSTRLoopOpener` and :class:`BLOSTRSVDLoopOpener` also use these
engines; their ``fit_options`` configure the corresponding ``fit`` method,
while the local target, rank and output device are controlled by the opener.

With ``projection='slices'``, full BLOSTR uses discrete configurations in both
its spectral and subsequent recovery steps. With ``projection='gaussian'``,
the first step uses dense projections over all interior physical axes. Each
subsequent step leaves two neighboring physical axes open and independently
contracts the known prefix and unknown suffix with dense Gaussian tensors.
Those projections are separable between the two groups, but dense within
each group. BLOSTR-SVD instead splits the remaining tensor with SVDs.
The Gaussian projection and first-factor/SVD variant are extensions of the
basic spectral construction. Arbitrary noisy inputs need not satisfy the
requirements for exact recovery.

For an exact generic TR input, the first-factor/SVD route can be selected
explicitly. BLOSTR uses complex spectral factors and automatically promotes
the working TT cores, so real inputs are accepted and the result is complex.
The input TT remains unchanged:

.. code-block:: python

   cores = [torch.randn(2, 4, 2, dtype=torch.float64) for _ in range(5)]
   source = d.FormatSource(tk.formats.TR(cores))
   initial_tt = d.TTSVD(source).fit(rank=4)
   opener = d.BLOSTRSVDLoopOpener({
       'projection': 'gaussian', 'n_attempts': 4,
   })
   converter = d.TT2TR(initial_tt)
   result = converter.fit(rank=2, loop_opener=opener, rtol=1e-8)

.. _decompositions-sketching:

Recursive sketching
-------------------

Sketching builds smaller local tensors from evaluations or contractions,
then connects their factors. It avoids materializing the complete target.
TT-RSS and TR-RSS share sampled preparation; TT-RS uses explicitly selected
contraction operators. These methods do not support structural batches.

TT-RSS: a tensor train from evaluations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`TTRSS` implements Tensor Train Recursive Sketching from Samples
[ttrss]_. The source must be evaluable at new configurations: supplied
samples determine the sketches, rather than restricting queries to those
original points.

.. code-block:: python

   def function(coordinates):
       return (1 + coordinates).prod(dim=1)

   source = d.CallableSource(function, n_sites=4, dtype=torch.float64)
   domain = torch.linspace(0, 1, 8, dtype=torch.float64)
   samples = torch.rand(128, 4, dtype=torch.float64)

   def embedding(values):
       return torch.stack((torch.ones_like(values), values), dim=-1)

   engine = d.TTRSS(source, embedding=embedding, domain=domain)
   result = engine.fit(samples, rank=2, center=1, collect_metrics=True)
   embedded = embedding(samples)
   values = result.evaluate(embedded)

Continuous inputs need an embedding and a domain on which its coefficients
can be fitted. A shared embedding/domain applies to every input; sequences
allow different choices per input. Finite tensor sources use basis embeddings
by default, so they need neither argument.

``rank`` caps TT bonds; ``None`` discovers numerical ranks. ``center`` is a
site: local SVDs act on both sides there and on the outgoing side elsewhere.
Singular spectra remain absorbed in the prepared tensors. ``batch_size``
limits source-evaluation batches, not the number of sketch samples.

Removing SVD truncation is not a general guarantee of cross interpolation.
Classical TT-cross interpolates its queried fibers when the prefix/suffix
sets are nested and their intersection matrices are square and nonsingular.
TT-RSS instead keeps the distinct prefixes and suffixes of the supplied
samples. Their counts can differ, giving rectangular intersections, and the
local equations are solved in least squares. Such sketches can recover a
low-rank tensor exactly when they capture its required spaces, but need not
interpolate every queried fiber of an arbitrary tensor.

Local solve residuals measure these equations over complete prepared Phi
tensors. They are distinct from amplitude errors on the original samples and
from errors over all queried configurations. Even with negligible local SVD
errors, unstable interpolation factors can amplify floating-point errors
along a long chain. For Born probabilities, global normalization is a
further distinction: preserving sampled amplitudes does not fix how much
mass the reconstructed tensor assigns outside those samples.

TR-RSS: a tensor ring from evaluations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`TRRSS` uses the same source, samples, embeddings and transformations,
but constructs a cyclic representation through local loop openings. It is
an experimental extension combining TT-RSS [ttrss]_ with the ring opening
machinery described above; it is not the TT algorithm with a final unit-rank
closing bond.

.. code-block:: python

   cores = [torch.randn(2, 4, 2, dtype=torch.float64) for _ in range(5)]
   source = d.FormatSource(tk.formats.TR(cores))
   samples = torch.randint(4, (128, 5))
   engine = d.TRRSS(source)
   result = engine.fit(samples, rank=2, collect_metrics=True)

The rank sequence has one right-link rank per final core, with the cyclic
rank last. Sampled TT-cut caps are formed from products of cyclic and
internal TR ranks. With no prescribed rank, discovery uses the intermediate
TT bond dimensions and the SVD-truncated physical rank of its central block,
following the same cyclic-rank estimate as ``TT2TR``. The external TT dimensions
are not truncated again during discovery.

``center`` seeds an automatic initial block. Discovery requires an interior
center and three disjoint TT capacity blocks, then reuses prescribed-rank ALS
with separate physical cores. Discovery end blocks absorb gauges and split by
SVD; prescribed end blocks use constrained ALS. ``block_boundaries=False``
keeps single-site ends in either mode, retaining the discovery checks.
The block and rank conventions follow ``TT2TR``.
``block_center=False`` also starts TR-RSS optimization from one site without
disabling the block needed for discovery.
Recursive steps transport gauges through sketch evaluations, retaining the
inherited sample coordinates. Local ALS stopping criteria belong to the
opener's convergence policy, while ``fit`` truncation criteria control SVDs.
Pass a configured ``ALSLoopOpener`` to customize those solves, or wrap it in
``QRLoopOpener`` for balancing and refinement as in the conversion example.

Choosing fitters and projectors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both sampled engines accept strategy objects in their constructors:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Object
     - When to use it
   * - :class:`BasisFitter`
     - Represent a finite physical axis in its discrete basis.
   * - :class:`FixedEmbeddingFitter`
     - Fit coefficients in a supplied embedding, with optional solver settings.
   * - :class:`TrainableEmbeddingFitter`
     - Optimize a parameterized embedding while fitting physical fibers.
   * - :class:`IdentityRangeProjector`
     - Apply the local SVD directly; this is also the default when omitted.
   * - :class:`RandomizedRangeProjector`
     - Compress the local SVD input using a configured randomized projection.

Pass a fitter through ``input_fitter`` and a projector through
``range_projector``. :class:`InputFitter` and :class:`RangeProjector` document
the extension contracts. ``local_solver`` configures the linear solves used
to align the TT cores; it is separate from a TR loop opener's ALS solver.

.. code-block:: python

   source = d.DenseTensorSource(torch.ones(4, 4, 4, 4, dtype=torch.float64))
   samples = torch.randint(4, (64, 4))
   projector = d.RandomizedRangeProjector(
       projection_dim=4, projection_oversampling=2, n_power_iter=1)
   engine = d.TTRSS(source, range_projector=projector)
   result = engine.fit(samples, rank=2)

Transforming evaluations
^^^^^^^^^^^^^^^^^^^^^^^^

For TT-RSS and TR-RSS, ``transform`` is one callback on a shared
:class:`ConfigurationMap`. It receives query configurations and raw source
values, and returns transformed values of the same shape. Its ``evaluate``
method queries additional points through the cache without increasing the
sketch sample set. For example, a reflection average is:

.. code-block:: python

   def function(coordinates):
       return (1 + coordinates).prod(dim=1)

   def transform(configuration_map):
       reflected = 1 - configuration_map.configurations
       return (configuration_map.values +
               configuration_map.evaluate(reflected)) / 2

   source = d.CallableSource(function, n_sites=3, dtype=torch.float64)
   domain = torch.linspace(0, 1, 8, dtype=torch.float64)
   samples = torch.rand(64, 3, dtype=torch.float64)

   def embedding(values):
       return torch.stack((torch.ones_like(values), values), dim=-1)

   engine = d.TTRSS(
       source, embedding=embedding, domain=domain, transform=transform)
   result = engine.fit(samples, rank=2)

The callback can also optimize shared values against a dataset while
regularizing the complete query Phis. ``sample_indices()`` returns
``(value_rows, sample_rows)``: matching rows of the initial value table and
their positions in the original ``sketch_samples``. Missing samples are
omitted without evaluating them; repetitions retain their original order.
The discrete source below includes every original sample.

Each item of ``phi_indices`` is a PyTorch index tuple. Indexing a value table
with it reconstructs the corresponding Phi with its registered shape, before
embedding fits or SVD projections. Shared entries remain a single parameter,
and gradients from different Phis accumulate on that parameter:

.. code-block:: python

   tensor = torch.arange(1, 13, dtype=torch.float64).reshape(2, 3, 2)
   samples = torch.cartesian_prod(torch.arange(2), torch.arange(3),
                                  torch.arange(2))
   targets = 2 * tensor[tuple(samples.unbind(-1))]

   def learn_values(configuration_map):
       values = torch.nn.Parameter(configuration_map.values.detach().clone())
       optimizer = torch.optim.SGD([values], lr=0.1)
       rows, sample_rows = configuration_map.sample_indices()
       for _ in range(10):
           optimizer.zero_grad()
           loss = values.real.sum() * 0
           if rows.numel():
               residual = values[rows] - targets[sample_rows]
               loss = residual.abs().square().mean()
           for index in configuration_map.phi_indices:
               phi = values[index]
               loss = loss + 0.01 * phi.abs().square().mean()
           loss.backward()
           optimizer.step()
       return values.detach()

   source = d.DenseTensorSource(tensor)
   engine = d.TTRSS(source, transform=learn_values)
   result = engine.fit(samples, rank=2)

Indexing constructs new tensors; the index tuples and the original values
should be treated as read-only. Optimize a separate value table as above
instead of assigning independently to overlapping Phis. The returned
``detach()`` makes this example an independent inner optimization.

Joint fitting of Phi coefficients
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``fit_transform`` is an alternative to ``transform``. The callback receives
``(configuration_map, phis)`` after shared source evaluation, with gradients
enabled. It must set each ``phi.coefficients`` and return a sequence containing
the same Phi operators in the same order. It runs before external truncations;
no automatic coefficient fit follows it. The two callbacks cannot be combined.

Each Phi exposes its physical ``axis``, ``domain``, effective ``embedding`` and
configured ``input_fitter``. ``phi.materialize()`` reads observations, whereas
``phi.reconstruct()`` applies the effective embedding to the current
coefficients, without querying the source. Embeddings refer to the engine's
shared registry; changing a shared model changes the basis at every site using
it. After the callback, the engine refreshes embedding matrices for recursion.
Replacing ``phi.embedding`` changes that site's effective basis. To refit in
a replacement basis, pass a fitter configured for it to ``phi.fit``; the
original ``input_fitter`` retains its own configuration.

A basic callback reproduces local fitting, with control over all Phis:

.. code-block:: python

   domain = torch.linspace(0, 1, 3, dtype=torch.float64)
   samples = torch.cartesian_prod(domain, domain, domain)

   def function(x):
       return (1 + 0.2 * x).prod(-1)

   def embedding(x):
       return torch.stack((torch.ones_like(x), x), dim=-1)

   def fit_transform(configurations, phis):
       for phi in phis:
           phi.fit(phi.axis, phi.input_fitter, phi.domain)
       return phis

   source = d.CallableSource(function, n_sites=3, dtype=torch.float64)
   engine = d.TTRSS(source, embedding=embedding, domain=domain,
                    fit_transform=fit_transform)
   result = engine.fit(samples, rank=2)

The callback can instead train coefficients and a shared embedding together.
The following application fits amplitudes whose squares reproduce observed
values, with a consistency loss against a shared amplitude table and a nuclear
norm penalty on a coefficient unfolding. This objective is application code;
the library imposes no loss, optimizer or consistency requirement:

.. code-block:: python

   domain = torch.linspace(0, 1, 3, dtype=torch.float64)
   samples = torch.cartesian_prod(domain, domain, domain)

   def observations(x):
       return (1 + 0.2 * x).prod(-1).square()

   targets = observations(samples)

   class Embedding(torch.nn.Module):
       def __init__(self):
           super().__init__()
           self.weight = torch.nn.Parameter(torch.eye(2, dtype=torch.float64))

       def forward(self, x):
           return torch.stack((torch.ones_like(x), x), -1) @ self.weight

   model = Embedding()

   def fit_transform(configurations, phis):
       amplitudes = torch.nn.Parameter(configurations.values.sqrt().detach())
       for phi, index in zip(phis, configurations.phi_indices):
           initial = d.PhiOperator.from_tensor(amplitudes[index].detach())
           initial = d.FixedEmbeddingFitter(phi.embedding).fit(
               initial, phi.axis, phi.domain)
           phi.coefficients = torch.nn.Parameter(initial.coefficients.detach())

       parameters = [amplitudes, *model.parameters(),
                     *(phi.coefficients for phi in phis)]
       optimizer = torch.optim.Adam(parameters, lr=1e-3)
       rows, sample_rows = configurations.sample_indices()
       for _ in range(50):
           optimizer.zero_grad()
           residual = amplitudes[rows].square() - targets[sample_rows]
           loss = residual.square().mean()
           for phi, index in zip(phis, configurations.phi_indices):
               residual = phi.reconstruct() - amplitudes[index]
               loss = loss + residual.square().mean()
               matrix = phi.coefficients.reshape(phi.coefficients.shape[0], -1)
               loss = loss + 1e-4 * torch.linalg.svdvals(matrix).sum()
           loss = loss + 1e-4 * model.weight.square().sum()
           loss.backward()
           optimizer.step()
       return phis

   source = d.CallableSource(observations, n_sites=3, dtype=torch.float64)
   engine = d.TTRSS(source, embedding=model, domain=domain,
                    fit_transform=fit_transform)
   result = engine.fit(samples, rank=2)

The parameter list includes the shared model once; callbacks with several
models should likewise avoid duplicate parameters. The training budget and
penalty weights are illustrative. Reconstruction preserves gradients during
the callback; the subsequent decomposition remains a numerical algorithm.
When metrics are collected, the source residual still compares predictions
with raw source observations, not with the callback's custom observation model
or objective. The same callback interface is available in :class:`TRRSS`.

Tensor-valued functions
^^^^^^^^^^^^^^^^^^^^^^^

A callable can return output axes as well as its configuration batch. Declare
them through the source's ``out_shape`` and select the input variables with
``in_sites``; ``n_sites`` counts both input and output variables.
``out_position`` places the output sites in the fitted chain. ``labels``
optionally selects output components for building the sample sketches.

.. code-block:: python

   def function(coordinates):
       value = coordinates.sum(dim=1)
       return torch.stack((value, value.square()), dim=1)

   def embedding(values):
       return torch.stack((torch.ones_like(values), values,
                           values.square()), dim=-1)

   source = d.CallableSource(
       function, n_sites=4, out_shape=(2,), dtype=torch.float64,
       in_sites=(0, 1, 2))
   engine = d.TTRSS(
       source, embedding=embedding,
       domain=torch.linspace(0, 1, 8, dtype=torch.float64), out_position=1)
   samples = torch.rand(64, 3, dtype=torch.float64)
   labels = torch.arange(64).remainder(2)
   result = engine.fit(samples, labels=labels, rank=4)

TT-RS: explicit contraction sketches
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`TTRS` builds local core-determining equations from a finite source
and a :class:`SketchOperator`, following tensor train sketching [ttrs]_.
Its finite-source interface also permits exact contractions rather than
only empirical estimates from observations. Centered construction and the
available operators extend that basic formulation.

.. code-block:: python

   dataset = torch.randint(4, (128, 4))
   source = d.SparseTensorSource.from_data(dataset, in_dim=(4, 4, 4, 4))
   sketch = d.MarginalSketch(order=1)
   engine = d.TTRS(source, sketch_operator=sketch)
   result = engine.fit(rank=2, collect_metrics=True)

Available contraction strategies are:

* :class:`SampledSketch`: select fibers using coordinate configurations.
  Sparse sources default to their stored support. Structured sources without
  explicit ``samples`` enumerate candidate prefix/suffix states before applying
  ``sketch_size``; excessive enumeration raises an error requesting samples.
* :class:`MarginalSketch`: form local marginals, with configurable order and
  optional per-site factors. This is the default strategy.
* :class:`TTStackSketch`: contract a stack of TT sketches; its construction is
  related to randomized TT sketching [ttstack]_.

With an unbatched TT or TR vector in ``FormatSource``, all three sketches
contract the format cores directly. TR environments retain the cyclic index
until each Phi closes it, without converting the ring to TT or enumerating
the full tensor. Quantics vectors follow the same path over their digit
sites. These kernels require all sites selected in natural order.

Here ``transform`` acts separately on each three-axis Phi tensor, returning
a tensor of the same shape. This allows local smoothing or other user-defined
operations on the projected tensors. It differs from the shared evaluation
callback used by RSS. The callback is responsible for preserving whatever
consistency its application requires.

``center``, SVD truncation and ``range_projector`` work as in the other
sketching engines. ``strict_system`` enables additional checks on the
core-determining equations. :class:`PhiOperator` and
:class:`CoreDeterminingSystem` document lower-level access for custom
sketches. There is no separate TR-RS wrapper: compose the resulting TT with
``TT2TR`` when needed.

Matrix and Quantics extensions
------------------------------

These extensions describe the input and result representation; the numerical
algorithms and their configurable strategies remain the same.

Matrices
^^^^^^^^

A matrix source has paired input/output dimensions at every site. Dense,
sparse and callable sources provide ``.matrix(...)`` constructors;
``FormatSource`` reads those dimensions from a matrix format.

.. code-block:: python

   # Two input axes followed by two output axes.
   tensor = torch.randn(3, 4, 3, 4, dtype=torch.float64)
   source = d.DenseTensorSource.matrix(tensor, ordering='grouped')
   tt_engine = d.TTMSVD(source)
   tr_engine = d.TRMSVD(source)
   ttm = tt_engine.fit(rank=4)
   trm = tr_engine.fit(rank=4)

``ordering="grouped"`` means ``(in_0, in_1, ..., out_0, out_1, ...)``;
``"interleaved"`` means ``(in_0, out_0, in_1, out_1, ...)``. An ordinary
two-axis matrix is one paired site; reshape it first to specify more sites.
Sparse matrix sources additionally need ``in_dim`` and ``out_dim``.

General engines such as ``TTALS``, ``TRALS``, ``TTRSS`` and ``TRRSS`` infer
matrix results from the source. They return :class:`TTMDecomposition` or
:class:`TRMDecomposition`, with each physical input/output pair restored.
``TTMSVD`` and ``TRMSVD`` explicitly require matrix inputs. Matrix ``apply``
and contraction behavior follow the corresponding formats.

Quantics
^^^^^^^^

Quantics sources discretize coordinate functions into digit sites. Construct
the source with ``base``, ``level`` and ``domain`` or explicit
``grid_coordinates``. A preconfigured
:class:`~tensorkrowch.formats.QuantizedLayout` and
:class:`~tensorkrowch.formats.CoordinateMap` can express more detailed layouts
and grids. These digit representations follow the Quantics construction
[quantics]_.

.. code-block:: python

   def function(coordinates):
       return torch.exp(coordinates.sum(dim=1))

   source = d.CallableQuanticsSource(
       function, n_coordinates=2, base=2, level=(3, 4),
       domain=torch.tensor([[0., 1.], [-1., 1.]], dtype=torch.float64),
       dtype=torch.float64)
   tt_engine = d.TTSVD(source)
   tr_engine = d.TRSVD(source)
   qtt = tt_engine.fit(rank=2)
   qtr = tr_engine.fit(rank=2)
   coordinates = torch.tensor([[0., -1.], [0.5, 0.]], dtype=torch.float64)
   values = qtt.evaluate_coordinates(coordinates)

The results are :class:`QTTDecomposition` or :class:`QTRDecomposition`;
matrix sources yield :class:`QTTMDecomposition` or
:class:`QTRMDecomposition`. Results retain their digit layouts and coordinate
maps. SVD materializes the full digit tensor, while ALS and RSS can query it.

Sampled sketching accepts domain-coordinate samples for Quantics sources.
An explicit ``ConfigurationBatch(..., kind="indices")`` supplies digit
indices instead. The layout can group digits by variable or interleave them
by level. Functions :func:`qtt_svd`, :func:`qtr_svd`, :func:`qttm_svd`,
:func:`qtrm_svd`, :func:`qtt_rss` and :func:`qtr_rss` are convenient adapters,
not separate numerical engines. Ordinary dense tensors are not automatically
quantized.

Results, progress and diagnostics
---------------------------------

Every decomposition returns a :class:`TensorDecomposition` together with the
appropriate numerical format interface. Use ``result.cores`` to access its
cores, ``evaluate`` for selected inputs, and ``contract_dense`` when full
materialization is affordable. Continuous RSS results are evaluated on
embedded inputs, as shown above; Quantics results also support coordinate
evaluation.

``verbose`` controls console progress. ``collect_metrics=True`` retains
algorithm-specific records in :class:`DecompositionMetrics`: truncations,
local solves, sweep errors, evaluations and timings. See each ``fit`` method
for its reporting levels. A small local opening or sampled solve residual
does not by itself certify a small global reconstruction error.

``result.as_info()`` combines representation information and diagnostics.
``result.metadata`` records the fit setup. These describe the original fit;
editing or rounding the result does not recompute historical errors.
``result.error(...)`` can measure the current approximation on supplied data.
``result.to_format()`` returns the numerical representation without fit
diagnostics. Copying, detaching and moving results preserve their history;
new algebraic operations return ordinary formats.

The legacy :func:`vec_to_mps` and :func:`mat_to_mpo` remain available for
compatibility and emit deprecation warnings. New code should use the engine
or functional decomposition interfaces and construct models explicitly.

API reference
-------------

.. toctree::
   :maxdepth: 2

   decompositions_api

References
----------

.. [ttsvd] I. V. Oseledets. `Tensor-Train Decomposition
   <https://doi.org/10.1137/090752286>`_ (2011).

.. [trdecomp] Q. Zhao et al. `Tensor Ring Decomposition
   <https://arxiv.org/abs/1606.05535>`_ (2016).

.. [ttals] S. Holtz, T. Rohwedder and R. Schneider. `The Alternating Linear
   Scheme for Tensor Optimization in the Tensor Train Format
   <https://doi.org/10.1137/100818893>`_ (2012).

.. [ttleverage] V. Bharadwaj et al. `Efficient Leverage Score Sampling for
   Tensor Train Decomposition <https://arxiv.org/abs/2406.02749>`_ (2024).

.. [trproduct] O. A. Malik and S. Becker. `A Sampling-Based Method for Tensor
   Ring Decomposition <https://arxiv.org/abs/2010.08581>`_ (2021).

.. [trexact] O. A. Malik, V. Bharadwaj and R. Murray. `Sampling-Based
   Decomposition Algorithms for Arbitrary Tensor Networks
   <https://arxiv.org/abs/2210.03828>`_ (2022).

.. [blostr] H. Chen, S. Chen and A. R. Zhang. `A Provably Efficient Method
   for Tensor Ring Decomposition and Its Applications
   <https://arxiv.org/abs/2512.01016>`_ (2025).

.. [ttrss] J. R. Pareja Monturiol, A. Pozas-Kerstjens and D. Perez-Garcia.
   `Tensorization of neural networks for improved privacy and interpretability
   <https://arxiv.org/abs/2501.06300>`_ (2025).

.. [ttrs] Y. Hur et al. `Generative modeling via tensor train sketching
   <https://arxiv.org/abs/2202.11788>`_ (2023).

.. [ttstack] P. Cazeaux, M.-S. Dupuy and R. Figueroa Justiniano.
   `Linear-Scaling Tensor Train Sketching <https://arxiv.org/abs/2603.11009>`_
   (2026).

.. [quantics] B. N. Khoromskij. `O(d log N)-Quantics Approximation of
   N-d Tensors in High-Dimensional Numerical Modeling
   <https://doi.org/10.1007/s00365-011-9131-1>`_ (2011).
