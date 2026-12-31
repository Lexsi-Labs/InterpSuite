"""
MultiMethodBundle: aligns neuron-score outputs from N attribution methods on a
shared layer grid, computes pairwise agreement metrics, and flags disagreement.

Reuses:
    - RawOutput.metadata['layer_type_map'] for name reconciliation
    - RawOutput.metadata['layer_wise_neuron_relevance'] as the canonical neuron grid
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
import warnings

import torch

from interpsuite.core.output import RawOutput

AgreementMetric = Literal["spearman", "pearson", "rank_overlap", "jaccard"]
AgreementPer = Literal["layer", "neuron"]


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman rank correlation between two 1-D float tensors. Pure torch."""
    if a.numel() < 2 or b.numel() < 2:
        return float("nan")
    if a.numel() != b.numel():
        return float("nan")
    a_ranks = _rankdata(a)
    b_ranks = _rankdata(b)
    return _pearson(a_ranks, b_ranks)


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation between two 1-D float tensors."""
    if a.numel() < 2 or b.numel() < 2 or a.numel() != b.numel():
        return float("nan")
    a = a.float()
    b = b.float()
    a_mean = a.mean()
    b_mean = b.mean()
    a_c = a - a_mean
    b_c = b - b_mean
    denom = (a_c.pow(2).sum().sqrt() * b_c.pow(2).sum().sqrt())
    if denom.item() == 0.0:
        return float("nan")
    return float((a_c * b_c).sum() / denom)


def _rankdata(t: torch.Tensor) -> torch.Tensor:
    """
    Assign average ranks to tensor elements (like scipy.stats.rankdata(method='average')).
    Returns a float tensor of ranks (1-indexed by convention, but normalized such
    that Pearson on ranks = Spearman).
    """
    t = t.flatten().float()
    n = t.numel()
    # argsort + inverse gives dense ordinal ranks; handle ties by averaging
    order = torch.argsort(t, stable=True)
    ranks = torch.empty(n, dtype=torch.float32, device=t.device)
    ranks[order] = torch.arange(1, n + 1, dtype=torch.float32, device=t.device)
    # Average rank for ties
    sorted_t = t[order]
    # find groups of equal values
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_t[j].item() == sorted_t[i].item():
            j += 1
        if j - i > 1:
            avg = (i + 1 + j) / 2.0  # mean of ranks i+1..j
            for k in range(i, j):
                ranks[order[k]] = avg
        i = j
    return ranks


def _rank_overlap(a: torch.Tensor, b: torch.Tensor, top_frac: float = 0.1) -> float:
    """
    Rank-biased overlap proxy: Jaccard of the top-fraction sets by absolute value.
    """
    n = min(a.numel(), b.numel())
    if n < 2:
        return float("nan")
    k = max(1, int(round(top_frac * n)))
    a_top = set(torch.topk(a.abs().flatten(), k).indices.tolist())
    b_top = set(torch.topk(b.abs().flatten(), k).indices.tolist())
    if not a_top and not b_top:
        return float("nan")
    inter = len(a_top & b_top)
    union = len(a_top | b_top)
    return inter / union if union > 0 else float("nan")


def _jaccard_nonzero(a: torch.Tensor, b: torch.Tensor) -> float:
    """Jaccard similarity of non-zero support — for post-topk masked tensors."""
    a_nz = set((a.abs().flatten() > 0).nonzero(as_tuple=True)[0].tolist())
    b_nz = set((b.abs().flatten() > 0).nonzero(as_tuple=True)[0].tolist())
    if not a_nz and not b_nz:
        return float("nan")
    union = len(a_nz | b_nz)
    return len(a_nz & b_nz) / union if union > 0 else float("nan")


_METRICS = {
    "spearman": _spearman,
    "pearson": _pearson,
    "rank_overlap": _rank_overlap,
    "jaccard": _jaccard_nonzero,
}


@dataclass
class MultiMethodBundle:
    """
    Container for aligned neuron-score outputs from multiple attribution methods.

    Attributes:
        raw_outputs: The list of RawOutput objects, one per method.
        neuron_scores_per_method: Post-filter/scaling neuron scores per method.
            Shape: List[Dict[layer_name, Tensor[neurons]]].
        method_names: Names of the methods, aligned with the lists above.
        layer_type_map: Union of layer_type_maps from all methods' metadata.
        common_layer_names: Layers present in every method's score dict.
    """

    raw_outputs: List[RawOutput]
    neuron_scores_per_method: List[Dict[str, torch.Tensor]]
    method_names: List[str]
    layer_type_map: Dict[str, str] = field(default_factory=dict)
    common_layer_names: List[str] = field(default_factory=list)

    def __post_init__(self):
        if len(self.raw_outputs) != len(self.method_names) or \
           len(self.neuron_scores_per_method) != len(self.method_names):
            raise ValueError(
                "raw_outputs, neuron_scores_per_method, and method_names must "
                "all have the same length."
            )
        # Build layer_type_map from union of metadata
        if not self.layer_type_map:
            merged: Dict[str, str] = {}
            for raw in self.raw_outputs:
                lm = raw.metadata.get("layer_type_map", {}) or {}
                for k, v in lm.items():
                    merged.setdefault(k, v)
            self.layer_type_map = merged

        if not self.common_layer_names:
            self._compute_common_layers()

    def _compute_common_layers(self) -> None:
        if not self.neuron_scores_per_method:
            self.common_layer_names = []
            return
        # Methods may have empty dicts (Saliency / GradXInput do not emit
        # layer_wise_neuron_relevance; DLBacktrace and LRP do). Skip empty dicts when intersecting,
        # but warn once.
        non_empty = [d for d in self.neuron_scores_per_method if d]
        if not non_empty:
            warnings.warn(
                "MultiMethodBundle: no method produced layer-wise neuron scores. "
                "Layer-level comparison is unavailable.",
                RuntimeWarning,
            )
            self.common_layer_names = []
            return
        if len(non_empty) < len(self.neuron_scores_per_method):
            missing = [
                n for n, d in zip(self.method_names, self.neuron_scores_per_method) if not d
            ]
            warnings.warn(
                f"MultiMethodBundle: methods {missing} did not produce layer-wise "
                "neuron scores (Saliency/GradientXInput do not support layer-wise "
                "extraction; DLBacktrace requires collect_node_module_map=True and a "
                "compatible model). Excluded from alignment.",
                RuntimeWarning,
            )
        common: Optional[set] = None
        for d in non_empty:
            keys = set(d.keys())
            common = keys if common is None else common & keys
        # Preserve a deterministic order using the first non-empty dict's key order
        first_keys = list(non_empty[0].keys())
        self.common_layer_names = [k for k in first_keys if k in (common or set())]

    # ------------------------------------------------------------------ access

    def method_index(self, name: str) -> int:
        try:
            return self.method_names.index(name)
        except ValueError as exc:
            raise KeyError(
                f"Method '{name}' not in bundle. Available: {self.method_names}"
            ) from exc

    def common_layers(self) -> List[str]:
        return list(self.common_layer_names)

    def neuron_score(self, method: str, layer: str) -> torch.Tensor:
        idx = self.method_index(method)
        d = self.neuron_scores_per_method[idx]
        if layer not in d:
            raise KeyError(
                f"Layer '{layer}' not found for method '{method}'. "
                f"Available: {list(d.keys())[:5]}{'...' if len(d) > 5 else ''}"
            )
        return d[layer]

    # ------------------------------------------------------------------ export

    def to_dataframe(self, *, layer_only: bool = True):
        """
        Return a long-format pandas DataFrame of (method, layer, score) triples.

        If layer_only=True, each layer produces one scalar score (sum of abs neurons).
        If layer_only=False, each row is (method, layer, neuron_idx, score).
        Requires pandas (already a core dep of InterpSuite).
        """
        import pandas as pd

        rows = []
        if layer_only:
            for method_name, d in zip(self.method_names, self.neuron_scores_per_method):
                for layer_name, tensor in d.items():
                    score = float(tensor.abs().sum().item())
                    rows.append({
                        "method": method_name,
                        "layer": layer_name,
                        "layer_kind": self.layer_type_map.get(layer_name, ""),
                        "score": score,
                    })
            return pd.DataFrame(rows)

        for method_name, d in zip(self.method_names, self.neuron_scores_per_method):
            for layer_name, tensor in d.items():
                flat = tensor.flatten()
                for i in range(flat.numel()):
                    rows.append({
                        "method": method_name,
                        "layer": layer_name,
                        "neuron_idx": i,
                        "score": float(flat[i].item()),
                    })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ agreement

    def agreement(
        self,
        metric: AgreementMetric = "spearman",
        per: AgreementPer = "layer",
    ):
        """
        Compute pairwise agreement between methods.

        Args:
            metric: Correlation metric to use.
            per: 'layer' reduces each layer to a scalar (sum |.|) and correlates
                the resulting per-layer-score vector across methods.
                'neuron' correlates the full per-neuron vector per layer and
                returns the mean across layers.

        Returns:
            pandas.DataFrame indexed by method names with pairwise values.
        """
        import pandas as pd

        if metric not in _METRICS:
            raise ValueError(
                f"Unknown agreement metric {metric!r}. Valid: {list(_METRICS.keys())}"
            )
        fn = _METRICS[metric]

        # Only include methods with non-empty neuron score dicts
        usable = [
            (name, d)
            for name, d in zip(self.method_names, self.neuron_scores_per_method)
            if d
        ]
        names = [n for n, _ in usable]
        dicts = [d for _, d in usable]
        n_methods = len(names)
        layers = self.common_layer_names

        result = torch.full((n_methods, n_methods), float("nan"))

        if not layers or n_methods == 0:
            return pd.DataFrame(result.numpy(), index=names, columns=names)

        if per == "layer":
            # Build per-method vector of layer scalars (sum of abs per layer)
            vecs: List[torch.Tensor] = []
            for d in dicts:
                scalars = [
                    d[layer].abs().sum().float() for layer in layers
                ]
                vecs.append(torch.stack(scalars))
            for i in range(n_methods):
                for j in range(n_methods):
                    if i == j:
                        result[i, j] = 1.0
                    else:
                        result[i, j] = fn(vecs[i], vecs[j])

        elif per == "neuron":
            # Average per-layer correlation across layers
            for i in range(n_methods):
                for j in range(n_methods):
                    if i == j:
                        result[i, j] = 1.0
                        continue
                    vals = []
                    for layer in layers:
                        a = dicts[i][layer].flatten()
                        b = dicts[j][layer].flatten()
                        if a.numel() != b.numel() or a.numel() < 2:
                            continue
                        v = fn(a, b)
                        if v == v:  # not NaN
                            vals.append(v)
                    result[i, j] = (sum(vals) / len(vals)) if vals else float("nan")
        else:
            raise ValueError(f"per must be 'layer' or 'neuron', got {per!r}")

        return pd.DataFrame(result.numpy(), index=names, columns=names)

    def disagreement_zones(
        self,
        threshold: float = 0.3,
        metric: AgreementMetric = "spearman",
    ) -> List[str]:
        """
        Return layer names where mean pairwise cross-method correlation
        (per-neuron, per layer) falls below `threshold`.

        Useful to flag layers where methods fundamentally disagree.
        """
        fn = _METRICS[metric]
        usable = [
            (name, d)
            for name, d in zip(self.method_names, self.neuron_scores_per_method)
            if d
        ]
        dicts = [d for _, d in usable]
        low_layers: List[str] = []
        if len(dicts) < 2:
            return low_layers
        for layer in self.common_layer_names:
            vals = []
            for i in range(len(dicts)):
                for j in range(i + 1, len(dicts)):
                    a = dicts[i][layer].flatten()
                    b = dicts[j][layer].flatten()
                    if a.numel() != b.numel() or a.numel() < 2:
                        continue
                    v = fn(a, b)
                    if v == v:
                        vals.append(v)
            if vals:
                mean_corr = sum(vals) / len(vals)
                if mean_corr < threshold:
                    low_layers.append(layer)
        return low_layers

    # ------------------------------------------------------------------ repr

    def __repr__(self) -> str:
        return (
            f"MultiMethodBundle(methods={self.method_names}, "
            f"common_layers={len(self.common_layer_names)})"
        )
