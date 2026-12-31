"""
Evaluation metrics for attribution methods.

Provides faithfulness, sanity, stability, and agreement metrics.
"""

from interpsuite.evaluation.faithfulness import FaithfulnessMetrics
from interpsuite.evaluation.sanity import SanityMetrics
from interpsuite.evaluation.stability import StabilityMetrics
from interpsuite.evaluation.run_metrics import run_evaluation
from interpsuite.evaluation.task_policy import (
    allowed_faithfulness_keys,
    default_evaluation_config,
    recommended_method_order,
)
from interpsuite.evaluation.agreement import (
    compare_canonical_attributions,
    compare_token_attributions,
)

__all__ = [
    "FaithfulnessMetrics",
    "SanityMetrics",
    "StabilityMetrics",
    "run_evaluation",
    "allowed_faithfulness_keys",
    "default_evaluation_config",
    "recommended_method_order",
    "compare_canonical_attributions",
    "compare_token_attributions",
]
