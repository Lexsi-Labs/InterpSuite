"""
Task-aware defaults for evaluation and tooling.

Keeps dispatch logic out of callers; extend when adding modalities or eval types.
"""

from typing import Any, Dict, List, Optional

from interpsuite.core.modality import normalize_task_name


def allowed_faithfulness_keys(task_type: str) -> List[str]:
    """Faithfulness config keys applicable to this task (sequential vs not)."""
    t = normalize_task_name(task_type)
    if t == "generation":
        # Sequential path skips deletion/insertion; LOO may still apply with tokenizer.
        return ["loo_correlation", "loo_batch_size", "loo_patch_size"]
    return [
        "deletion_curve",
        "insertion_curve",
        "deletion_steps",
        "insertion_steps",
        "ranking",
        "topk_bins",
        "loo_correlation",
        "loo_batch_size",
        "loo_patch_size",
    ]


def default_evaluation_config(task_type: str, *, sequential: bool = False) -> Dict[str, Any]:
    """
    Sensible default evaluation_config fragment for YAML/CLI experiments.

    Args:
        task_type: Raw or canonical task name.
        sequential: True if `raw.metadata['sequential_attribution']` is set.
    """
    t = normalize_task_name(task_type)
    base: Dict[str, Any] = {
        "sanity_checks": {
            "numeric_validity": True,
            "sensitivity": True,
            "randomization": False,
        },
        "faithfulness": {},
        "stability": {"enabled": False},
    }

    if sequential or (t == "generation"):
        base["faithfulness"] = {"loo_correlation": False}
        base["dynamics"] = {"attribution_dynamics": True}
        return base

    base["faithfulness"] = {
        "deletion_curve": False,
        "insertion_curve": False,
        "loo_correlation": False,
    }
    return base


def recommended_method_order() -> List[str]:
    """Benchmark order when running multiple attribution methods in one process."""
    return ["DLBacktrace", "IntegratedGradients", "Saliency", "GradientXInput", "LRP"]
