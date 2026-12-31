"""
InterpQuery — fluent builder that composes existing InterpSuite primitives
(ExplanationRun, MethodRegistry, filter_layer_wise, LayerNameFormatter,
scalers, aggregators) into a single declarative call.

No new attribution math: this is pure orchestration.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import warnings

import torch
import torch.nn as nn  # noqa: F401 — part of the public signature docstring

from interpsuite.core.target import TargetSpec
from interpsuite.core.run import ExplanationRun
from interpsuite.core.methods.base import MethodRegistry
from interpsuite.core.layer_utils import filter_layer_wise
from interpsuite.core.layer_naming import LayerNameFormatter
from interpsuite.query.aggregators import topk as _topk, threshold as _threshold
from interpsuite.query._constants import (
    _KIND_TO_CATEGORIES,
    _NO_NEURON_SUPPORT,
    _canonical_method_name,
)
from interpsuite.query.reshape import reduce_layer_tensor, _VALID_MODES
from interpsuite.scaling.scalers import scale as _scale
from interpsuite.multi.bundle import MultiMethodBundle


@dataclass
class _QueryState:
    method_names: List[str] = field(default_factory=list)
    method_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    target_spec: Optional[TargetSpec] = None
    task_type: str = "text-classification"
    tokenizer: Optional[Any] = None
    # Layer selection
    layer_kind: Optional[str] = None
    layer_pattern: Optional[str] = None
    layer_explicit: Optional[List[str]] = None
    # Row/position selection
    batch_idx: Optional[int] = None
    seq_range: Optional[Tuple[int, int]] = None
    # Neuron selection
    neuron_topk: Optional[int] = None
    neuron_threshold: Optional[float] = None
    neuron_by: str = "absolute"
    # Scaling
    scale_fn: Optional[str] = None
    scale_mode: str = "per_layer"
    # Aggregation for get_neuron_scores
    neuron_aggregate: str = "sum"
    # Output shape contract — default is lossless (full tensor, signs preserved).
    # Reduction is opt-in via .shape(mode=..., signed=False).
    shape_mode: str = "full"
    shape_signed: bool = True


class InterpQuery:
    """
    Fluent query builder for multi-method attribution.

    Examples:
        # Default: lossless — full [batch, seq, hidden] tensors, signs preserved.
        q = InterpQuery(model=model, inputs=batch)
        q.methods(["lrp", "ig"]).target(LogitTarget(3)).task("text-classification")
        q.layers(kind="mlp")
        bundle = q.run()
        # Each `bundle.neuron_scores_per_method[i][layer]` is the raw tensor.

        # Opt-in reduction for pruning:
        q.shape("neuron_1d", signed=False).neurons(topk=64).scale("minmax")
        bundle = q.run()
        print(bundle.agreement(metric="spearman"))

        # Token heatmaps (signed):
        q.shape("position_1d", signed=True)

        # Per-token probing features:
        q.shape("position_neuron_2d", signed=True)
    """

    def __init__(
        self,
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
    ):
        self.model = model
        self.inputs = inputs
        self._state = _QueryState()

    # ---------------------------------------------------------- configuration

    def methods(
        self,
        names: List[str],
        configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> "InterpQuery":
        self._state.method_names = [_canonical_method_name(n) for n in names]
        if configs:
            self._state.method_configs = {
                _canonical_method_name(k): v for k, v in configs.items()
            }
        return self

    def target(self, spec: TargetSpec) -> "InterpQuery":
        self._state.target_spec = spec
        return self

    def task(self, task_type: str, tokenizer: Optional[Any] = None) -> "InterpQuery":
        self._state.task_type = task_type
        self._state.tokenizer = tokenizer
        return self

    def layers(
        self,
        kind: Optional[str] = None,
        pattern: Optional[str] = None,
        explicit: Optional[List[str]] = None,
    ) -> "InterpQuery":
        if kind is not None and kind.lower() not in _KIND_TO_CATEGORIES:
            raise ValueError(
                f"Unknown layer kind {kind!r}. "
                f"Valid: {list(_KIND_TO_CATEGORIES.keys())}"
            )
        self._state.layer_kind = kind.lower() if kind else None
        self._state.layer_pattern = pattern
        self._state.layer_explicit = list(explicit) if explicit else None
        return self

    def rows(
        self,
        batch_idx: Optional[int] = None,
        seq: Optional[Tuple[int, int]] = None,
    ) -> "InterpQuery":
        """
        Row/position selection applied to layer_wise_neuron_relevance BEFORE
        reducing to per-neuron scores. seq is a (start, end) half-open range.
        """
        if seq is not None:
            if not (isinstance(seq, tuple) and len(seq) == 2):
                raise ValueError("seq must be a (start, end) tuple")
        self._state.batch_idx = batch_idx
        self._state.seq_range = seq
        return self

    def neurons(
        self,
        topk: Optional[int] = None,
        threshold: Optional[float] = None,
        by: str = "absolute",
        aggregate: str = "sum",
    ) -> "InterpQuery":
        if by not in ("absolute", "signed"):
            raise ValueError(f"neurons(by=...) must be 'absolute' or 'signed', got {by!r}")
        if aggregate not in ("sum", "mean", "max"):
            raise ValueError(f"aggregate must be sum/mean/max, got {aggregate!r}")
        self._state.neuron_topk = topk
        self._state.neuron_threshold = threshold
        self._state.neuron_by = by
        self._state.neuron_aggregate = aggregate
        return self

    def scale(self, fn: str = "minmax", mode: str = "per_layer") -> "InterpQuery":
        self._state.scale_fn = fn
        self._state.scale_mode = mode
        return self

    def shape(
        self,
        mode: str = "full",
        *,
        signed: bool = True,
    ) -> "InterpQuery":
        """
        Set the output shape contract for per-layer tensors.

        **Default is 'full' + signed=True — no reduction, no abs.**
        Reduction is opt-in: only what the user asks for is applied.

        Modes (opt-in reduction):
            full                — untouched tensor (default; mech-interp, circuits, probing)
            neuron_1d           — Tensor[neurons] per layer (pruning, ranking)
            signed_neuron_1d    — Tensor[neurons] with sign preserved (counterfactual)
            position_1d         — Tensor[seq] per layer (token/pixel heatmaps)
            position_neuron_2d  — Tensor[seq, hidden] (probing, per-token dissection)
            spatial_2d          — Tensor[channels, H, W] (CNN saliency, Grad-CAM)
            channel_spatial_2d  — Tensor[channels, H*W] (flattened spatial)

        Args:
            mode: One of the shape modes above. Default 'full'.
            signed: If True (default), preserve sign; if False, take abs() first.
                Ignored by 'signed_neuron_1d' (always signed) and 'full' (no reduction).
        """
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Unknown shape mode {mode!r}. Valid: {_VALID_MODES}"
            )
        self._state.shape_mode = mode
        self._state.shape_signed = bool(signed)
        return self

    # -------------------------------------------------------------- execution

    def run(self, *, seed: int = 42) -> MultiMethodBundle:
        if not self._state.method_names:
            raise ValueError("Call .methods([...]) before .run().")
        if self._state.target_spec is None:
            raise ValueError("Call .target(...) before .run().")

        raw_outputs = []
        neuron_scores_per_method: List[Dict[str, torch.Tensor]] = []

        for method_name in self._state.method_names:
            # Merge user-provided config with our forced return_layer_wise flag
            user_cfg = dict(self._state.method_configs.get(method_name, {}))
            user_cfg.setdefault("return_layer_wise", True)

            method = MethodRegistry.get_method(method_name, config=user_cfg)

            run = ExplanationRun(
                model=self.model,
                inputs=self.inputs,
                target_spec=self._state.target_spec,
                method=method,
                task_type=self._state.task_type,
                seed=seed,
                tokenizer=self._state.tokenizer,
            )
            result = run.execute()
            raw = result["raw"]
            raw_outputs.append(raw)

            # Extract and filter neuron scores
            neuron_scores = self._extract_neuron_scores(raw, method_name)
            neuron_scores_per_method.append(neuron_scores)

        bundle = MultiMethodBundle(
            raw_outputs=raw_outputs,
            neuron_scores_per_method=neuron_scores_per_method,
            method_names=list(self._state.method_names),
        )
        return bundle

    # ---------------------------------------------------------- internal helpers

    def _extract_neuron_scores(
        self,
        raw,
        method_name: str,
    ) -> Dict[str, torch.Tensor]:
        """
        Pull layer_wise_neuron_relevance from the RawOutput, apply row slicing,
        reduce to per-neuron scores, then apply layer/neuron/scaling filters.
        """
        if method_name in _NO_NEURON_SUPPORT:
            warnings.warn(
                f"Method '{method_name}' does not emit layer_wise_neuron_relevance. "
                "Its entry in the bundle will be empty; it will be excluded from "
                "per-neuron alignment, consensus, and agreement calculations. "
                "Use LRP or IntegratedGradients for neuron-level analysis.",
                RuntimeWarning,
            )
            return {}

        layer_wise_neuron = raw.metadata.get("layer_wise_neuron_relevance", None)
        if not layer_wise_neuron:
            warnings.warn(
                f"Method '{method_name}' did not populate layer_wise_neuron_relevance "
                "(likely return_layer_wise=False). Skipping neuron extraction.",
                RuntimeWarning,
            )
            return {}

        # Apply row/position slicing on the full tensors BEFORE reducing
        sliced = self._apply_row_slicing(layer_wise_neuron)

        # Apply the user-selected shape contract (default: neuron_1d).
        # signed=True keeps the raw sign; signed=False applies abs() first.
        agg = self._state.neuron_aggregate
        mode = self._state.shape_mode
        signed = self._state.shape_signed
        layer_types = raw.metadata.get("layer_type_map", {}) or {}
        neuron_scores: Dict[str, torch.Tensor] = {
            layer_name: reduce_layer_tensor(
                layer_rel, mode, signed=signed, aggregate=agg, layer_type=layer_types.get(layer_name)
            )
            for layer_name, layer_rel in sliced.items()
        }

        # Layer filtering (explicit / pattern)
        if self._state.layer_explicit or self._state.layer_pattern:
            neuron_scores = filter_layer_wise(
                neuron_scores,
                layers_list=self._state.layer_explicit,
                pattern=self._state.layer_pattern,
            )

        # Kind filtering (by semantic category from LayerNameFormatter)
        if self._state.layer_kind and self._state.layer_kind != "all":
            neuron_scores = self._filter_by_kind(
                neuron_scores,
                raw.metadata.get("layer_type_map", {}) or {},
            )

        # Neuron-level filtering
        if self._state.neuron_topk is not None:
            neuron_scores = _topk(
                neuron_scores,
                k=self._state.neuron_topk,
                by=self._state.neuron_by,
                per_layer=True,
            )
        if self._state.neuron_threshold is not None:
            neuron_scores = _threshold(
                neuron_scores,
                value=self._state.neuron_threshold,
                by=self._state.neuron_by,
            )

        # Scaling (last step so it composes over filtered values)
        if self._state.scale_fn:
            neuron_scores = _scale(
                neuron_scores,
                fn=self._state.scale_fn,
                mode=self._state.scale_mode,
            )

        return neuron_scores

    def _apply_row_slicing(
        self,
        layer_wise_neuron: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Slice batch/sequence dims if the user requested row/seq selection.

        Layer tensors are shaped:
          - Transformers: [batch, seq_len, hidden_dim]
          - CNNs:         [batch, channels, H, W]
          - Linear:       [batch, neurons]
        We slice the first dim (batch) and second dim (seq) when applicable.
        seq slicing only applies to tensors with at least 3 dims (transformer-style).
        """
        bi = self._state.batch_idx
        sr = self._state.seq_range

        if bi is None and sr is None:
            return layer_wise_neuron

        sliced: Dict[str, torch.Tensor] = {}
        for name, tensor in layer_wise_neuron.items():
            t = tensor
            if bi is not None and t.dim() >= 1:
                if bi >= t.shape[0]:
                    raise IndexError(
                        f"batch_idx={bi} out of range for layer '{name}' "
                        f"with batch size {t.shape[0]}."
                    )
                t = t[bi : bi + 1]  # keep batch dim as 1 for consistent downstream shape
            if sr is not None and t.dim() >= 3:
                start, end = sr
                seq_len = t.shape[1]
                start = max(0, min(start, seq_len))
                end = max(start, min(end, seq_len))
                t = t[:, start:end, ...]
            sliced[name] = t
        return sliced

    def _filter_by_kind(
        self,
        neuron_scores: Dict[str, torch.Tensor],
        layer_type_map: Dict[str, str],
    ) -> Dict[str, torch.Tensor]:
        """
        Keep only layers whose LayerNameFormatter.get_layer_category() matches
        one of the categories mapped from self._state.layer_kind.
        """
        categories = set(_KIND_TO_CATEGORIES[self._state.layer_kind])
        if not categories:
            return neuron_scores  # 'all'
        out: Dict[str, torch.Tensor] = {}
        for name, tensor in neuron_scores.items():
            layer_type = layer_type_map.get(name)
            cat = LayerNameFormatter.get_layer_category(name, layer_type)
            if cat in categories:
                out[name] = tensor
        return out
