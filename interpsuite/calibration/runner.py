"""
CalibrationRunner — runs one attribution method over a dataset of inputs,
aggregating per-layer / per-neuron importance into a single dict. This is
the primitive needed for attribution-guided pruning workflows (cf. Malik,
Seth et al. 2025, "Interpretability-Aware Pruning for Efficient Medical
Image Analysis", arXiv:2507.08330).

Reuses ExplanationRun + MethodRegistry + layer filters — no new attribution math.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional

import torch
import torch.nn as nn

from interpsuite.core.target import TargetSpec
from interpsuite.core.run import ExplanationRun
from interpsuite.core.methods.base import MethodRegistry
from interpsuite.core.layer_utils import filter_layer_wise
from interpsuite.core.layer_naming import LayerNameFormatter
from interpsuite.query._constants import (
    _canonical_method_name,
    _KIND_TO_CATEGORIES,
    _NO_NEURON_SUPPORT,
)
from interpsuite.query.reshape import reduce_layer_tensor, _VALID_MODES

ReduceMode = Literal["mean", "median", "sum", "topk_freq"]


@dataclass
class CalibrationResult:
    neuron_importance: Dict[str, torch.Tensor]  # layer -> Tensor[neurons]
    n_samples_seen: int
    method_name: str
    reduce_mode: str
    per_layer_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    layer_type_map: Dict[str, str] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"CalibrationResult(method={self.method_name!r}, "
            f"n_samples={self.n_samples_seen}, "
            f"layers={len(self.neuron_importance)}, "
            f"reduce={self.reduce_mode!r})"
        )


def _filter_by_kind(
    scores: Dict[str, torch.Tensor],
    layer_type_map: Dict[str, str],
    kind: str,
) -> Dict[str, torch.Tensor]:
    categories = set(_KIND_TO_CATEGORIES[kind])
    if not categories:
        return scores
    out: Dict[str, torch.Tensor] = {}
    for name, tensor in scores.items():
        cat = LayerNameFormatter.get_layer_category(name, layer_type_map.get(name))
        if cat in categories:
            out[name] = tensor
    return out


def _apply_shape(
    layer_wise_neuron: Dict[str, torch.Tensor],
    shape_mode: str,
    *,
    signed: bool,
    aggregate: str,
    layer_types: Optional[Dict[str, str]] = None,
) -> Dict[str, torch.Tensor]:
    """Apply the user-selected shape contract to each layer's tensor."""
    types = layer_types or {}
    return {
        name: reduce_layer_tensor(t, shape_mode, signed=signed, aggregate=aggregate, layer_type=types.get(name))
        for name, t in layer_wise_neuron.items()
    }


class CalibrationRunner:
    """
    Runs `method_name` on every batch yielded by an iterable, aggregating
    per-layer neuron scores across the dataset.

    Example:
        from interpsuite.adapters.data_adapter import DataAdapter
        runner = CalibrationRunner(
            method_name="LRP",
            target_spec=LogitTarget(class_idx=1),
            task_type="text-classification",
            reduce="mean",
        )
        batches = DataAdapter.batch_prepare(texts, tokenizer, batch_size=8, device="cuda")
        result = runner.run(model, batches, layer_kind="mlp", max_batches=50)
        print(result.neuron_importance["bert.encoder.layer.0.attention.self.query"])
    """

    def __init__(
        self,
        method_name: str,
        target_spec: TargetSpec,
        task_type: str,
        *,
        reduce: ReduceMode = "mean",
        topk_freq_k: int = 100,
        method_config: Optional[Dict[str, Any]] = None,
        neuron_aggregate: str = "sum",
        shape_mode: str = "neuron_1d",
        signed: bool = True,
    ):
        self.method_name = _canonical_method_name(method_name)
        self.target_spec = target_spec
        self.task_type = task_type
        self.reduce = reduce
        self.topk_freq_k = int(topk_freq_k)
        self.neuron_aggregate = neuron_aggregate
        self.shape_mode = shape_mode
        self.signed = bool(signed)

        if shape_mode not in _VALID_MODES:
            raise ValueError(
                f"Unknown shape_mode={shape_mode!r}. Valid: {_VALID_MODES}"
            )
        if self.method_name in _NO_NEURON_SUPPORT:
            raise ValueError(
                f"Method '{self.method_name}' does not emit layer_wise_neuron_relevance "
                "and therefore cannot be used with CalibrationRunner (which needs "
                "per-neuron scores to aggregate). "
                "Use 'LRP', 'IntegratedGradients', or 'DLBacktrace'."
            )

        self.method_config = dict(method_config or {})
        self.method_config.setdefault("return_layer_wise", True)

        if reduce not in ("mean", "median", "sum", "topk_freq"):
            raise ValueError(f"Unknown reduce={reduce!r}")
        if reduce == "topk_freq" and self.topk_freq_k <= 0:
            raise ValueError(f"topk_freq_k must be > 0, got {self.topk_freq_k}")

    def run(
        self,
        model: nn.Module,
        batches: Iterable[Dict[str, torch.Tensor]],
        *,
        layer_kind: Optional[str] = None,
        layer_pattern: Optional[str] = None,
        layer_explicit: Optional[List[str]] = None,
        max_batches: Optional[int] = None,
        tokenizer: Optional[Any] = None,
        seed: int = 42,
        layer_filter: str = "all",   # for DLB: "all" or "prunable"
    ) -> CalibrationResult:
        if layer_kind is not None and layer_kind.lower() not in _KIND_TO_CATEGORIES:
            raise ValueError(
                f"Unknown layer_kind={layer_kind!r}. "
                f"Valid: {list(_KIND_TO_CATEGORIES.keys())}"
            )

        is_dlb = self.method_name == "DLBacktrace"

        running: Dict[str, torch.Tensor] = {}
        running_count: Dict[str, int] = {}
        median_store: Dict[str, List[torch.Tensor]] = {}
        topk_counts: Dict[str, torch.Tensor] = {}
        layer_type_map: Dict[str, str] = {}
        n_samples = 0
        batch_i = 0

        for batch in batches:
            if max_batches is not None and batch_i >= max_batches:
                break
            batch_i += 1

            method = MethodRegistry.get_method(self.method_name, config=dict(self.method_config))
            run = ExplanationRun(
                model=model,
                inputs=batch,
                target_spec=self.target_spec,
                method=method,
                task_type=self.task_type,
                seed=seed,
                tokenizer=tokenizer,
            )
            result = run.execute()
            raw = result["raw"]

            if is_dlb:
                # DLB: layer_wise_neuron_relevance stores INPUT activations — wrong
                # for pruning. Use get_output_neuron_scores() which resolves output
                # activations via FX graph child BFS (confirmed 114/114 for LLaMA).
                # model is passed for weight.shape[0] channel-count verification.
                try:
                    scores_raw = raw.get_output_neuron_scores(
                        aggregate=self.neuron_aggregate,
                        model=model,
                        layer_filter=layer_filter,
                    )
                except Exception:
                    continue

                if not scores_raw:
                    continue

                # get_output_neuron_scores already returns 1D tensors — no _apply_shape needed.
                # Build a minimal layer_type_map from fx_map for filtering support.
                if not layer_type_map:
                    dlb_context = raw.metadata.get("dlbacktrace_context")
                    fx_map = getattr(dlb_context, 'fx_node_to_module', {}) if dlb_context else {}
                    import re as _re
                    for node_name, info in fx_map.items():
                        if isinstance(info, tuple) and len(info) >= 2:
                            path = _re.sub(r'\.slice\([^)]*\)\._modules\.', '.', info[0])
                            type_name = info[1].rsplit('.', 1)[-1]
                            if path:
                                layer_type_map[path] = type_name

                scores = {k: v.detach().cpu().float() for k, v in scores_raw.items()}

            else:
                # LRP and IG: layer_wise_neuron_relevance stores output activations directly.
                if not layer_type_map:
                    layer_type_map = dict(raw.metadata.get("layer_type_map", {}) or {})

                layer_wise_neuron = raw.metadata.get("layer_wise_neuron_relevance", None)
                if not layer_wise_neuron:
                    continue

                scores = _apply_shape(
                    layer_wise_neuron,
                    shape_mode=self.shape_mode,
                    signed=self.signed,
                    aggregate=self.neuron_aggregate,
                    layer_types=layer_type_map,
                )

                # Apply layer filters
                if layer_explicit or layer_pattern:
                    scores = filter_layer_wise(
                        scores, layers_list=layer_explicit, pattern=layer_pattern
                    )
                if layer_kind and layer_kind.lower() != "all":
                    scores = _filter_by_kind(scores, layer_type_map, layer_kind.lower())

                scores = {k: v.detach().cpu().float() for k, v in scores.items()}

            batch_size = int(next(iter(batch.values())).shape[0]) if batch else 1
            n_samples += batch_size

            if self.reduce in ("mean", "sum"):
                for name, t in scores.items():
                    if name not in running:
                        running[name] = torch.zeros_like(t)
                        running_count[name] = 0
                    if running[name].shape != t.shape:
                        raise ValueError(
                            f"CalibrationRunner cannot add the scores of layer {name!r}: this batch gives shape "
                            f"{tuple(t.shape)} and earlier batches gave {tuple(running[name].shape)}. With "
                            f"shape_mode={self.shape_mode!r} every batch must reduce to the same shape; a shape "
                            "that follows the prompt length means the layer kept its token axis. Use "
                            "shape_mode='neuron_1d', or pad every batch to one length."
                        )
                    running[name] = running[name] + t
                    running_count[name] += batch_size

            elif self.reduce == "median":
                for name, t in scores.items():
                    median_store.setdefault(name, []).append(t)

            elif self.reduce == "topk_freq":
                for name, t in scores.items():
                    if name not in topk_counts:
                        topk_counts[name] = torch.zeros_like(t)
                    k = min(self.topk_freq_k, t.numel())
                    if k > 0:
                        _, idx = torch.topk(t.abs(), k, largest=True)
                        mask = torch.zeros_like(t)
                        mask.flatten()[idx] = 1.0
                        topk_counts[name] = topk_counts[name] + mask

        # Finalize reduction
        final: Dict[str, torch.Tensor] = {}
        if self.reduce == "mean":
            for name, tsum in running.items():
                c = running_count[name] or 1
                final[name] = tsum / float(c)
        elif self.reduce == "sum":
            final = running
        elif self.reduce == "median":
            for name, tensors in median_store.items():
                stacked = torch.stack(tensors, dim=0)
                final[name] = torch.median(stacked, dim=0).values
        elif self.reduce == "topk_freq":
            final = topk_counts

        # Per-layer summary stats
        per_layer_stats: Dict[str, Dict[str, float]] = {}
        for name, t in final.items():
            per_layer_stats[name] = {
                "mean": float(t.mean().item()),
                "std": float(t.std(unbiased=False).item()),
                "max": float(t.max().item()),
                "min": float(t.min().item()),
                "n_neurons": int(t.numel()),
            }

        return CalibrationResult(
            neuron_importance=final,
            n_samples_seen=n_samples,
            method_name=self.method_name,
            reduce_mode=self.reduce,
            per_layer_stats=per_layer_stats,
            layer_type_map=layer_type_map,
        )
