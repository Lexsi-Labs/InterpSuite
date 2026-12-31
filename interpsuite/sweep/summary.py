"""
ModelSummary: compact per-model attribution profile + architecture-agnostic
fingerprint vector for cross-model comparison.

Built from a CalibrationResult (per-layer neuron importance aggregated over a
calibration batch). The fingerprint vector's length depends on two axes —
layer kinds × depth buckets — which means BERT (12 layers), Llama (32
layers), and VGG (13 conv blocks) all produce vectors of the same shape and
can be compared directly (cosine similarity, clustering, routing, etc).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math

import torch

from interpsuite.calibration.runner import CalibrationResult
from interpsuite.core.layer_naming import LayerNameFormatter

# Layer-kind buckets used in the fingerprint (aligned with
# LayerNameFormatter.get_layer_category() return values).
_FINGERPRINT_KINDS: Tuple[str, ...] = (
    "MLP",
    "Attention",
    "Cross-Attention",
    "Normalization",
    "Embedding",
    "Convolution",
    "Linear",
    "Activation",
)


def _assign_depth_bucket(depth_idx: int, n_layers: int, n_buckets: int) -> int:
    """Map a depth index in [0, n_layers) to a bucket in [0, n_buckets)."""
    if n_layers <= 0:
        return 0
    frac = depth_idx / max(n_layers - 1, 1)
    b = int(math.floor(frac * n_buckets))
    return min(b, n_buckets - 1)


def _to_scalar(tensor: torch.Tensor) -> float:
    """Reduce any-shape tensor to a non-negative scalar (sum of abs)."""
    return float(tensor.abs().sum().item())


def _layer_depth_index(layer_name: str, all_names: List[str]) -> int:
    """Return the layer's position in the ordered layer list (insertion order)."""
    try:
        return all_names.index(layer_name)
    except ValueError:
        return 0


@dataclass
class ModelSummary:
    """
    Compact per-model attribution profile.

    Attributes:
        model_name: Human-readable model identifier.
        method_name: Attribution method used (e.g., "LRP", "IntegratedGradients").
        n_samples: Number of calibration samples aggregated.

        per_layer_importance: Dict[layer_name, float] — scalar importance per layer.
        per_layer_kind: Dict[kind, float] — importance aggregated by semantic kind.
        depth_profile: Tensor[n_layers] — importance indexed by layer depth.
        sparsity_per_layer: Dict[layer_name, float] — fraction of abs-mass held
            by top-10% of neurons (higher = more concentrated).

        fingerprint: Tensor[n_kinds * n_buckets] — L1-normalized probability
            vector, architecture-agnostic so BERT/Llama/VGG fingerprints can
            be directly compared.
        fingerprint_labels: List[str] — human-readable label per fingerprint cell.
        layer_type_map: {layer_name: torch_module_type_string}.
    """
    model_name: str
    method_name: str
    n_samples: int

    per_layer_importance: Dict[str, float] = field(default_factory=dict)
    per_layer_kind: Dict[str, float] = field(default_factory=dict)
    depth_profile: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    sparsity_per_layer: Dict[str, float] = field(default_factory=dict)

    fingerprint: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    fingerprint_labels: List[str] = field(default_factory=list)

    layer_type_map: Dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------ API

    def cosine_similarity(self, other: "ModelSummary") -> float:
        """Cosine similarity between this and another model's fingerprint."""
        if self.fingerprint.numel() == 0 or other.fingerprint.numel() == 0:
            return float("nan")
        if self.fingerprint.shape != other.fingerprint.shape:
            raise ValueError(
                f"Fingerprint shape mismatch: "
                f"{tuple(self.fingerprint.shape)} vs {tuple(other.fingerprint.shape)}. "
                "Were both built with the same n_depth_buckets?"
            )
        a = self.fingerprint.float()
        b = other.fingerprint.float()
        na = a.norm()
        nb = b.norm()
        if na.item() == 0 or nb.item() == 0:
            return float("nan")
        return float((a @ b) / (na * nb))

    def top_k_layers(self, k: int = 10) -> List[Tuple[str, float]]:
        """Return the top-k most important layers as (name, score) tuples."""
        sorted_layers = sorted(
            self.per_layer_importance.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return sorted_layers[:k]

    def to_dict(self) -> Dict:
        """Serialize to a plain dict (fingerprint → list)."""
        return {
            "model_name": self.model_name,
            "method_name": self.method_name,
            "n_samples": self.n_samples,
            "per_layer_importance": dict(self.per_layer_importance),
            "per_layer_kind": dict(self.per_layer_kind),
            "depth_profile": self.depth_profile.tolist(),
            "sparsity_per_layer": dict(self.sparsity_per_layer),
            "fingerprint": self.fingerprint.tolist(),
            "fingerprint_labels": list(self.fingerprint_labels),
            "layer_type_map": dict(self.layer_type_map),
        }

    def fingerprint_series(self):
        """Return fingerprint as a pandas Series keyed by label."""
        import pandas as pd
        return pd.Series(self.fingerprint.tolist(), index=self.fingerprint_labels)

    def __repr__(self) -> str:
        top = ", ".join(f"{k}={v:.2g}" for k, v in list(self.per_layer_kind.items())[:3])
        return (
            f"ModelSummary(model={self.model_name!r}, method={self.method_name!r}, "
            f"n_samples={self.n_samples}, layers={len(self.per_layer_importance)}, "
            f"top_kinds=[{top}])"
        )


# ---------------------------------------------------------------------------- build


def _sparsity(tensor: torch.Tensor, top_frac: float = 0.10) -> float:
    """Fraction of total abs-mass carried by the top-k% of entries."""
    flat = tensor.abs().flatten()
    if flat.numel() == 0:
        return float("nan")
    total = flat.sum().item()
    if total == 0:
        return 0.0
    k = max(1, int(round(top_frac * flat.numel())))
    topk_vals, _ = torch.topk(flat, k)
    return float(topk_vals.sum().item() / total)


def build_summary(
    calibration_result: CalibrationResult,
    model_name: str,
    *,
    n_depth_buckets: int = 3,
    top_mass_frac: float = 0.10,
) -> ModelSummary:
    """
    Build a ModelSummary from a CalibrationResult.

    Args:
        calibration_result: Output of CalibrationRunner.run().
        model_name: Human-readable label for this model.
        n_depth_buckets: How many depth bins (default 3 = early/mid/late).
        top_mass_frac: For sparsity, fraction of neurons to count as "top".

    Returns:
        ModelSummary with per-layer stats + fixed-size fingerprint vector.
    """
    layer_type_map = dict(calibration_result.layer_type_map or {})
    importance = calibration_result.neuron_importance  # Dict[name, Tensor]

    if not importance:
        return ModelSummary(
            model_name=model_name,
            method_name=calibration_result.method_name,
            n_samples=calibration_result.n_samples_seen,
            layer_type_map=layer_type_map,
        )

    all_names = list(importance.keys())
    n_layers = len(all_names)

    # --- per-layer scalar importance + sparsity -----------------------------
    per_layer_importance: Dict[str, float] = {}
    sparsity: Dict[str, float] = {}
    for name, tensor in importance.items():
        per_layer_importance[name] = _to_scalar(tensor)
        sparsity[name] = _sparsity(tensor, top_frac=top_mass_frac)

    # --- depth profile: one scalar per layer in insertion order ------------
    depth_profile = torch.tensor(
        [per_layer_importance[n] for n in all_names], dtype=torch.float32
    )

    # --- per-kind aggregate -------------------------------------------------
    kind_totals: Dict[str, float] = {}
    for name, score in per_layer_importance.items():
        cat = LayerNameFormatter.get_layer_category(name, layer_type_map.get(name))
        kind_totals[cat] = kind_totals.get(cat, 0.0) + score

    # --- fingerprint: kind × depth_bucket grid -----------------------------
    kind_bucket_matrix = torch.zeros(
        len(_FINGERPRINT_KINDS), n_depth_buckets, dtype=torch.float32
    )
    for depth_idx, name in enumerate(all_names):
        cat = LayerNameFormatter.get_layer_category(name, layer_type_map.get(name))
        if cat not in _FINGERPRINT_KINDS:
            continue
        kind_idx = _FINGERPRINT_KINDS.index(cat)
        bucket_idx = _assign_depth_bucket(depth_idx, n_layers, n_depth_buckets)
        kind_bucket_matrix[kind_idx, bucket_idx] += per_layer_importance[name]

    # L1-normalize so the vector is a probability distribution
    total = kind_bucket_matrix.sum().item()
    if total > 0:
        kind_bucket_matrix = kind_bucket_matrix / total

    fingerprint = kind_bucket_matrix.flatten()

    # Human-readable labels
    bucket_names = _bucket_labels(n_depth_buckets)
    fingerprint_labels = [
        f"{kind}/{bucket}"
        for kind in _FINGERPRINT_KINDS
        for bucket in bucket_names
    ]

    return ModelSummary(
        model_name=model_name,
        method_name=calibration_result.method_name,
        n_samples=calibration_result.n_samples_seen,
        per_layer_importance=per_layer_importance,
        per_layer_kind=kind_totals,
        depth_profile=depth_profile,
        sparsity_per_layer=sparsity,
        fingerprint=fingerprint,
        fingerprint_labels=fingerprint_labels,
        layer_type_map=layer_type_map,
    )


def _bucket_labels(n_buckets: int) -> List[str]:
    """Human-readable depth-bucket labels."""
    if n_buckets == 1:
        return ["all"]
    if n_buckets == 2:
        return ["early", "late"]
    if n_buckets == 3:
        return ["early", "mid", "late"]
    # Fall back to b0, b1, ...
    return [f"b{i}" for i in range(n_buckets)]
