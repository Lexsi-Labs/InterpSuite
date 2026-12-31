"""
Shared constants and aliases for the query / multi / calibration subsystems.

Lives in its own module to avoid circular imports between selector.py,
recommender.py, and calibration/runner.py.
"""

from typing import Dict, List

# Semantic layer-kind → LayerNameFormatter.get_layer_category() strings.
# See interpsuite/core/layer_naming.py:605-641 for the category taxonomy.
_KIND_TO_CATEGORIES: Dict[str, List[str]] = {
    "mlp":        ["MLP"],
    "attention":  ["Attention", "Cross-Attention"],
    "attn":       ["Attention", "Cross-Attention"],
    "norm":       ["Normalization"],
    "conv":       ["Convolution"],
    "embed":      ["Embedding"],
    "embedding":  ["Embedding"],
    "linear":     ["Linear"],
    "pool":       ["Pooling"],
    "activation": ["Activation"],
    "recurrent":  ["Recurrent"],
    "all":        [],  # sentinel for "no filter"
}

# User-friendly method name aliases → canonical names registered in
# interpsuite.core.methods (verified via MethodRegistry.register decorators).
_METHOD_ALIASES = {
    "lrp":                  "LRP",
    "dlb":                  "DLBacktrace",
    "dlbacktrace":          "DLBacktrace",
    "ig":                   "IntegratedGradients",
    "integrated_gradients": "IntegratedGradients",
    "saliency":             "Saliency",
    "gradxinput":           "GradientXInput",
    "gradient_x_input":     "GradientXInput",
    "gradientxinput":       "GradientXInput",
    # Native generation-attribution methods (in interpsuite.core.methods.generation)
    "attention":            "AttentionWeights",
    "attn":                 "AttentionWeights",
    "attention_weights":    "AttentionWeights",
    "value_zeroing":        "ValueZeroing",
    "vz":                   "ValueZeroing",
    # Perturbation-based (interpsuite.core.methods.perturbation)
    "kernel_shap":          "KernelSHAP",
    "kernelshap":           "KernelSHAP",
    "shap":                 "KernelSHAP",
}

# Methods that do NOT populate layer_wise_neuron_relevance and cannot participate
# in per-neuron analysis (CalibrationRunner / InterpQuery neuron-level aggregation).
#
# DLBacktrace is NOT listed here: it now extracts layer_wise_neuron_relevance from
# context.all_wt when collect_node_module_map=True succeeds.  If the mapping is
# unavailable for a given model, raw.metadata['layer_wise_neuron_relevance'] will be
# None and CalibrationRunner will skip that batch (same safe skip as LRP/IG would).
_NO_NEURON_SUPPORT = {"Saliency", "GradientXInput", "AttentionWeights", "ValueZeroing", "KernelSHAP"}


def _canonical_method_name(name: str) -> str:
    """Resolve a user-facing method name to the MethodRegistry key."""
    lower = name.lower()
    return _METHOD_ALIASES.get(lower, name)
