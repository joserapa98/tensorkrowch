"""
Tensor decomposition algorithms and their numerical results.

    Sources:
        * BaseSource, ConfigurationBatch
        * DenseTensorSource, CallableSource, CallableTensorSource
        * SparseTensorSource, FormatSource
        * CallableQuanticsSource
        * as_tensor_source

    Algorithms:
        * TTSVD, TRSVD, TGSVD, TTMSVD, TRMSVD
        * tt_svd, tr_svd, tg_svd, ttm_svd, trm_svd
        * qtt_svd, qtr_svd, qttm_svd, qtrm_svd
        * TTALS, TRALS, TGALS
        * tt_als, tr_als, tg_als
        * TT2TR, BLOSTR, BLOSTRSVD
        * tt2tr, tr_blostr, tr_blostr_svd
        * TTRSS, TRRSS, TGRSS, TTRS
        * tt_rss, tr_rss, tg_rss, tt_rs
        * qtt_rss, qtr_rss

    Configurable strategies:
        * ConvergencePolicy, SamplingPolicy, LeastSquaresSolver
        * LoopOpener, GridOpener, GaugeRecursion
        * InputFitter, RangeProjector, SketchOperator

    Results:
        * TTDecomposition, TRDecomposition, TGDecomposition
        * TTMDecomposition, TRMDecomposition
        * QTTDecomposition, QTRDecomposition
        * QTTMDecomposition, QTRMDecomposition
        * DecompositionMetrics

A source supplies tensor entries or function values. An algorithm fixes the
source and runs ``fit`` with numerical controls. Its result inherits a
lightweight ``formats`` class and adds historical metrics and metadata.
Arithmetic returns ordinary formats; ``to_format`` removes fit diagnostics
while preserving the numerical representation. Model construction remains
explicit.

Decomposition functions and classes return numerical result objects.
Legacy model-construction helpers retain their documented return conventions.
"""

from tensorkrowch.decompositions.als import (ALSProblem,
                                             ALSSweepDriver,
                                             ConvergencePolicy,
                                             DirectTREnvironment,
                                             EnvironmentCache,
                                             ExactRows,
                                             LeastSquaresSolver,
                                             ObservedRows,
                                             RowSampler,
                                             SampleBatch,
                                             SamplingPolicy,
                                             TGALS,
                                             TRALS,
                                             TRExactLeverageRows,
                                             TRProductLeverageRows,
                                             TRSegmentEnvironmentCache,
                                             TTALS,
                                             TTEnvironmentCache,
                                             TTLeverageRows,
                                             UniformRows,
                                             tg_als,
                                             tr_als,
                                             tt_als)
from tensorkrowch.decompositions.kernels import gaussian_kernel
from tensorkrowch.decompositions.metrics import (DecompositionMetrics,
                                                 ErrorRecord,
                                                 EvaluationStats,
                                                 FidelityRecord,
                                                 GaugeRecord,
                                                 InputFitRecord,
                                                 LocalSolveRecord,
                                                 RangeProjectionRecord,
                                                 SweepRecord,
                                                 TimingRecord,
                                                 TruncationRecord)
from tensorkrowch.decompositions.results import (QTRDecomposition,
                                                 QTRMDecomposition,
                                                 QTTDecomposition,
                                                 QTTMDecomposition,
                                                 TRDecomposition,
                                                 TRMDecomposition,
                                                 TTDecomposition,
                                                 TTMDecomposition,
                                                 TensorDecomposition,
                                                 TGDecomposition)
from tensorkrowch.decompositions.ring import (ALSLoopOpener,
                                              AdjointGaugeRecursion,
                                              BLOSTR,
                                              BLOSTRLoopOpener,
                                              BLOSTRSVD,
                                              BLOSTRSVDLoopOpener,
                                              CallableLoopOpener,
                                              ExperimentalWarning,
                                              GaugeMap,
                                              GaugeRecursion,
                                              LoopOpener,
                                              LoopOpenerCapabilities,
                                              LoopOpening,
                                              OrthGaugeRecursion,
                                              PinvGaugeRecursion,
                                              QRLoopOpener,
                                              TT2TR,
                                              tr_blostr,
                                              tr_blostr_svd,
                                              tt2tr)
from tensorkrowch.decompositions.sketching import (ALSGridOpener,
                                                   BasisFitter,
                                                   CallableGridOpener,
                                                   ConfigurationMap,
                                                   CoreDeterminingSystem,
                                                   FixedEmbeddingFitter,
                                                   GridOpener,
                                                   IdentityRangeProjector,
                                                   InputFitter,
                                                   MarginalSketch,
                                                   PhiOperator,
                                                   RandomizedRangeProjector,
                                                   RangeProjector,
                                                   RecursiveSketching,
                                                   SampledSketch,
                                                   SketchOperator,
                                                   TGRSS,
                                                   TRRSS,
                                                   TTRS,
                                                   TTRSS,
                                                   TTStackSketch,
                                                   TrainableEmbeddingFitter,
                                                   qtr_rss,
                                                   qtt_rss,
                                                   tg_rss,
                                                   tr_rss,
                                                   tt_rs,
                                                   tt_rss)
from tensorkrowch.decompositions.sources import (BaseSource,
                                                 CallableTensorSource,
                                                 ConfigurationBatch,
                                                 DenseTensorSource,
                                                 SparseTensorSource,
                                                 FormatSource,
                                                 as_tensor_source)
from tensorkrowch.decompositions.sources.callable import CallableSource
from tensorkrowch.decompositions.sources.quantics import CallableQuanticsSource
from tensorkrowch.decompositions.svd import (TGSVD,
                                             tg_svd,
                                             TRMSVD,
                                             TRSVD,
                                             TTMSVD,
                                             TTSVD,
                                             qtr_svd,
                                             qtrm_svd,
                                             qtt_svd,
                                             qttm_svd,
                                             tr_svd,
                                             trm_svd,
                                             tt_svd,
                                             ttm_svd)
from tensorkrowch.decompositions.svd.tt import vec_to_mps
from tensorkrowch.decompositions.svd.ttm import mat_to_mpo


__all__ = [
    'TensorDecomposition',
    'TGDecomposition',
    'TTDecomposition',
    'TRDecomposition',
    'TTMDecomposition',
    'TRMDecomposition',
    'QTTDecomposition',
    'QTRDecomposition',
    'QTTMDecomposition',
    'QTRMDecomposition',
    'GaugeMap',
    'ExperimentalWarning',
    'BLOSTRLoopOpener',
    'BLOSTRSVDLoopOpener',
    'tr_blostr',
    'tr_blostr_svd',
    'BLOSTR',
    'BLOSTRSVD',
    'GaugeRecursion',
    'OrthGaugeRecursion',
    'PinvGaugeRecursion',
    'AdjointGaugeRecursion',
    'LoopOpening',
    'LoopOpenerCapabilities',
    'LoopOpener',
    'ALSLoopOpener',
    'QRLoopOpener',
    'CallableLoopOpener',
    'TT2TR',
    'tt2tr',
    'ErrorRecord',
    'TruncationRecord',
    'InputFitRecord',
    'RangeProjectionRecord',
    'LocalSolveRecord',
    'GaugeRecord',
    'SweepRecord',
    'TimingRecord',
    'EvaluationStats',
    'FidelityRecord',
    'DecompositionMetrics',
    'ConfigurationBatch',
    'BaseSource',
    'CallableSource',
    'CallableTensorSource',
    'DenseTensorSource',
    'SparseTensorSource',
    'FormatSource',
    'as_tensor_source',
    'gaussian_kernel',
    'ALSProblem',
    'LeastSquaresSolver',
    'SampleBatch',
    'RowSampler',
    'ExactRows',
    'ObservedRows',
    'UniformRows',
    'TTLeverageRows',
    'TRProductLeverageRows',
    'TRExactLeverageRows',
    'SamplingPolicy',
    'EnvironmentCache',
    'TTEnvironmentCache',
    'DirectTREnvironment',
    'TRSegmentEnvironmentCache',
    'ConvergencePolicy',
    'ALSSweepDriver',
    'TGALS',
    'tg_als',
    'TTALS',
    'tt_als',
    'TRALS',
    'tr_als',
    'TTSVD',
    'TGSVD',
    'tg_svd',
    'TTMSVD',
    'TRSVD',
    'TRMSVD',
    'tt_svd',
    'qtt_svd',
    'ttm_svd',
    'qttm_svd',
    'tr_svd',
    'qtr_svd',
    'trm_svd',
    'qtrm_svd',
    'vec_to_mps',
    'mat_to_mpo',
    'ConfigurationMap',
    'PhiOperator',
    'RecursiveSketching',
    'SketchOperator',
    'CoreDeterminingSystem',
    'SampledSketch',
    'MarginalSketch',
    'TTStackSketch',
    'InputFitter',
    'FixedEmbeddingFitter',
    'BasisFitter',
    'TrainableEmbeddingFitter',
    'RangeProjector',
    'IdentityRangeProjector',
    'RandomizedRangeProjector',
    'CallableQuanticsSource',
    'TTRSS',
    'tt_rss',
    'TTRS',
    'tt_rs',
    'qtt_rss',
    'qtr_rss',
    'TRRSS',
    'tr_rss',
    'TGRSS',
    'tg_rss',
    'GridOpener',
    'ALSGridOpener',
    'CallableGridOpener',
]
