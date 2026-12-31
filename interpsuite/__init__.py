"""
InterpSuite: A unified, reproducible framework for post-hoc interpretability methods.
"""

__version__ = "1.0.0"
__author__ = "Pratinav Seth (Lexsi Labs, AI Safety)"

from interpsuite.adapters.model_adapter import ModelAdapter
from interpsuite.adapters.data_adapter import DataAdapter
from interpsuite.core.target import (
    TargetSpec,
    LogitTarget,
    ContrastiveTarget,
    MaxLogitTarget,
    GenerationTarget,
    LogProbTarget,
    SpanLossTarget,
    RefusalMarginTarget,
    resolve_target_spec,
)
from interpsuite.core.methods.base import AttributionMethod
from interpsuite.core.methods.gradient import Saliency, GradientXInput, IntegratedGradients
from interpsuite.core.methods.perturbation import KernelSHAP
# LRPMethod and DLBacktraceMethod are imported lazily via __getattr__ below
from interpsuite.core.methods.generation import (
    GenerationAttributor,
    AttentionAttribution,
    ValueZeroingAttribution,
    get_attribution_matrix,
    inseq_src_tgt,  # deprecated alias — use get_attribution_matrix
    GENERATION_METHODS,
)
from interpsuite.core.run import ExplanationRun
from interpsuite.core.output import RawOutput, CanonicalOutput
from interpsuite.core.generation import GenerationConfig
from interpsuite.storage.artifact_manager import ArtifactManager, SaveOptions
from interpsuite.storage.manifest import RunManifest
from interpsuite.evaluation.faithfulness import FaithfulnessMetrics
from interpsuite.evaluation.sanity import SanityMetrics
from interpsuite.evaluation.stability import StabilityMetrics
from interpsuite.evaluation.run_metrics import run_evaluation
from interpsuite.evaluation.evaluator import (
    run_comprehensive_evaluation,
    display_evaluation_results,
    display_sequential_evaluation_results,
)
from interpsuite.evaluation.task_policy import (
    allowed_faithfulness_keys,
    default_evaluation_config,
    recommended_method_order,
)
from interpsuite.evaluation.agreement import (
    compare_canonical_attributions,
    compare_token_attributions,
)
from interpsuite.utils.canonical_values import (
    canonical_values_for_evaluation,
    canonical_to_flat_numpy,
    compare_canonical_flat_shape,
)
from interpsuite.utils.logging import configure_logging
from interpsuite.utils.device import unsupported_gpu_reason

# Query / scaling / multi-method comparison layer
from interpsuite.scaling.scalers import scale
from interpsuite.query.selector import InterpQuery
from interpsuite.query.aggregators import topk, threshold, percentile_filter, rank
from interpsuite.query.reshape import (
    reduce_layer_tensor,
    reduce_layer_tensors,
    split_by_heads,
    per_head_scores,
)
from interpsuite.multi.bundle import MultiMethodBundle
from interpsuite.multi.consensus import consensus
from interpsuite.multi.recommender import MethodRecommender, MethodRanking
from interpsuite.calibration.runner import CalibrationRunner, CalibrationResult
from interpsuite.sweep.summary import ModelSummary, build_summary
from interpsuite.sweep.sweep import (
    ModelSweep,
    compare_summaries,
    summaries_to_dataframe,
    fingerprint_matrix,
)
from interpsuite.sweep.advanced import (
    per_head_bundle,
    src_tgt_from_sequential,
    src_tgt_dataframe,
    class_conditioned_summaries,
    class_fingerprint_matrix,
)

from interpsuite.pruning_integration import (
    get_neuron_importance,
    ImportanceScorer,
    LRPImportanceScorer,
    IGImportanceScorer,
    DLBImportanceScorer,
)

__all__ = [
    "get_neuron_importance",
    "ImportanceScorer",
    "LRPImportanceScorer",
    "IGImportanceScorer",
    "DLBImportanceScorer",
    # ──
    "ModelAdapter",
    "DataAdapter",
    "TargetSpec",
    "LogitTarget",
    "ContrastiveTarget",
    "MaxLogitTarget",
    "GenerationTarget",
    "LogProbTarget",
    "SpanLossTarget",
    "RefusalMarginTarget",
    "resolve_target_spec",
    "AttributionMethod",
    "Saliency",
    "GradientXInput",
    "IntegratedGradients",
    "KernelSHAP",
    "LRPMethod",
    "DLBacktraceMethod",
    "GenerationAttributor",
    "AttentionAttribution",
    "ValueZeroingAttribution",
    "get_attribution_matrix",
    "inseq_src_tgt",  # deprecated alias
    "GENERATION_METHODS",
    "ExplanationRun",
    "GenerationConfig",
    "RawOutput",
    "CanonicalOutput",
    "ArtifactManager",
    "SaveOptions",
    "RunManifest",
    "FaithfulnessMetrics",
    "SanityMetrics",
    "StabilityMetrics",
    "run_evaluation",
    "run_comprehensive_evaluation",
    "display_evaluation_results",
    "display_sequential_evaluation_results",
    "allowed_faithfulness_keys",
    "default_evaluation_config",
    "recommended_method_order",
    "compare_canonical_attributions",
    "compare_token_attributions",
    "canonical_values_for_evaluation",
    "canonical_to_flat_numpy",
    "compare_canonical_flat_shape",
    "configure_logging",
    "unsupported_gpu_reason",
    "dlbacktrace_status",
    # Query / scaling / multi-method comparison layer
    "scale",
    "InterpQuery",
    "topk",
    "threshold",
    "percentile_filter",
    "rank",
    "reduce_layer_tensor",
    "reduce_layer_tensors",
    "split_by_heads",
    "per_head_scores",
    "MultiMethodBundle",
    "consensus",
    "MethodRecommender",
    "MethodRanking",
    "CalibrationRunner",
    "CalibrationResult",
    "ModelSummary",
    "build_summary",
    "ModelSweep",
    "compare_summaries",
    "summaries_to_dataframe",
    "fingerprint_matrix",
    "per_head_bundle",
    "src_tgt_from_sequential",
    "src_tgt_dataframe",
    "class_conditioned_summaries",
    "class_fingerprint_matrix",
    "__version__",
]


# Lazy import for optional dependencies
def __getattr__(name):
    """
    Lazy import for optional dependencies and methods that require heavy imports.
    
    This allows:
    - LRPMethod: Imported lazily to avoid loading relevance.py until needed
    - DLBacktraceMethod: Imported lazily to avoid loading dl-backtrace until needed
    """
    if name == "LRPMethod":
        from interpsuite.core.methods.relevance import LRPMethod
        return LRPMethod
    elif name == "dlbacktrace_status":
        from interpsuite.core.methods.relevance import dlbacktrace_status
        return dlbacktrace_status
    elif name == "DLBacktraceMethod":
        try:
            from interpsuite.core.methods.relevance import DLBacktraceMethod
            return DLBacktraceMethod
        except ImportError as e:
            raise ImportError(
                f"DLBacktraceMethod could not be imported. dl-backtrace is installed with InterpSuite but runs "
                f"only on an NVIDIA GPU machine with the CUDA toolkit; interpsuite.dlbacktrace_status() gives "
                f"the reason.\n"
                f"Original error: {e}"
            ) from e
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
