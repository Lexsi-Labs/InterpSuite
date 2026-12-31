"""
ModelSweep: run the same attribution method on the same samples across N models,
produce a ModelSummary per model. Reuses CalibrationRunner for per-model
aggregation — no new attribution math.

Typical workflow:

    sweep = ModelSweep(
        models={"bert-base": bert, "llama-1b": llama, "vgg16": vgg},
        method_name="LRP",
        target_spec=LogitTarget(class_idx=0),
        task_type="text-classification",
    )
    summaries = sweep.run(sample_batches, n_samples=30)
    comparison = compare_summaries(summaries)   # cosine-sim DataFrame
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Callable

import torch
import torch.nn as nn

from interpsuite.core.target import TargetSpec
from interpsuite.calibration.runner import CalibrationRunner, CalibrationResult
from interpsuite.sweep.summary import ModelSummary, build_summary


@dataclass
class ModelSweep:
    """
    Orchestrator for multi-model attribution sweeps.

    Args:
        models: Dict[model_name, nn.Module].
        method_name: One of InterpSuite's registered methods
            (e.g., "LRP", "IntegratedGradients").
        target_spec: Target spec shared across all models (e.g., LogitTarget(0)).
            Per-input dynamic targets are supported via `target_spec_fn`.
        task_type: "text-classification", "image-classification", "generation".
        n_samples: How many samples/batches to iterate through per model.
        method_config: Optional per-method config; forced with return_layer_wise=True.
        method_configs_per_model: Optional override per model
            (e.g., different LRP rule per backend).
        reduce: How to aggregate across the calibration batches ("mean"/"median"/etc).
        shape_mode: Which CalibrationRunner shape mode to use for aggregation
            (default "neuron_1d" — appropriate for fingerprinting).
        signed: Whether aggregated scores keep sign (default True).
    """
    models: Dict[str, nn.Module]
    method_name: str
    target_spec: TargetSpec
    task_type: str
    n_samples: int = 30
    method_config: Optional[Dict[str, Any]] = None
    method_configs_per_model: Optional[Dict[str, Dict[str, Any]]] = None
    reduce: str = "mean"
    shape_mode: str = "neuron_1d"
    signed: bool = True
    neuron_aggregate: str = "sum"

    def __post_init__(self):
        if not self.models:
            raise ValueError("ModelSweep requires at least one model.")
        if self.n_samples <= 0:
            raise ValueError(f"n_samples must be > 0, got {self.n_samples}")

    def run(
        self,
        sample_batches: Iterable[Dict[str, torch.Tensor]],
        *,
        layer_kind: Optional[str] = None,
        layer_pattern: Optional[str] = None,
        layer_explicit: Optional[List[str]] = None,
        tokenizer: Optional[Any] = None,
        seed: int = 42,
        n_depth_buckets: int = 3,
        sample_prep: Optional[Callable[[Dict, nn.Module], Dict]] = None,
    ) -> Dict[str, ModelSummary]:
        """
        Run the sweep: each model sees the same sample_batches generator.

        Because many Python iterables/generators are single-use, we
        materialize sample_batches into a list once, up-front, so that every
        model in the sweep sees the same inputs.

        Args:
            sample_batches: Iterable[Dict[str, Tensor]] of input batches.
            layer_kind: Layer kind filter applied during calibration (forwarded to CalibrationRunner.run).
            layer_pattern: Layer name pattern filter (forwarded to CalibrationRunner.run).
            layer_explicit: Explicit list of layer names (forwarded to CalibrationRunner.run).
            tokenizer: Forwarded to CalibrationRunner.
            seed: Seed for deterministic per-sample attribution.
            n_depth_buckets: How many depth bins the fingerprint uses.
            sample_prep: Optional callable to adapt a batch for each model
                (e.g., re-tokenize for a different tokenizer). Called as
                sample_prep(batch, model) per (batch, model) combination.

        Returns:
            Dict[model_name, ModelSummary].
        """
        # Materialize batches once so all models see identical inputs
        batches = list(sample_batches)
        if self.n_samples < len(batches):
            batches = batches[: self.n_samples]

        results: Dict[str, ModelSummary] = {}
        for model_name, model in self.models.items():
            per_model_cfg = dict(self.method_config or {})
            if self.method_configs_per_model and model_name in self.method_configs_per_model:
                per_model_cfg.update(self.method_configs_per_model[model_name])

            runner = CalibrationRunner(
                method_name=self.method_name,
                target_spec=self.target_spec,
                task_type=self.task_type,
                reduce=self.reduce,
                method_config=per_model_cfg,
                neuron_aggregate=self.neuron_aggregate,
                shape_mode=self.shape_mode,
                signed=self.signed,
            )

            # Per-model sample adaptation if requested
            if sample_prep is not None:
                iter_batches = (sample_prep(b, model) for b in batches)
            else:
                iter_batches = iter(batches)

            calib_result: CalibrationResult = runner.run(
                model=model,
                batches=iter_batches,
                layer_kind=layer_kind,
                layer_pattern=layer_pattern,
                layer_explicit=layer_explicit,
                max_batches=self.n_samples,
                tokenizer=tokenizer,
                seed=seed,
            )

            summary = build_summary(
                calib_result,
                model_name=model_name,
                n_depth_buckets=n_depth_buckets,
            )
            results[model_name] = summary

        return results


def compare_summaries(
    summaries: Dict[str, ModelSummary],
    *,
    metric: str = "cosine",
):
    """
    Compute pairwise similarity between model fingerprints.

    Args:
        summaries: Dict[model_name, ModelSummary], e.g. output of ModelSweep.run().
        metric: 'cosine' (default), 'l1', or 'l2'.

    Returns:
        pandas.DataFrame square matrix indexed by model names.
    """
    import pandas as pd

    names = list(summaries.keys())
    n = len(names)
    mat = torch.zeros(n, n, dtype=torch.float32)

    for i, a_name in enumerate(names):
        for j, b_name in enumerate(names):
            a = summaries[a_name]
            b = summaries[b_name]
            if metric == "cosine":
                mat[i, j] = a.cosine_similarity(b)
            elif metric == "l1":
                if a.fingerprint.shape != b.fingerprint.shape:
                    mat[i, j] = float("nan")
                else:
                    mat[i, j] = -(a.fingerprint - b.fingerprint).abs().sum().item()
            elif metric == "l2":
                if a.fingerprint.shape != b.fingerprint.shape:
                    mat[i, j] = float("nan")
                else:
                    mat[i, j] = -(a.fingerprint - b.fingerprint).pow(2).sum().sqrt().item()
            else:
                raise ValueError(f"Unknown metric {metric!r}. Use cosine/l1/l2.")

    return pd.DataFrame(mat.numpy(), index=names, columns=names)


def summaries_to_dataframe(summaries: Dict[str, ModelSummary]):
    """
    Flatten a dict of ModelSummary into a DataFrame where each row is a
    (model, layer) pair with importance, kind, and sparsity columns.
    """
    import pandas as pd
    rows = []
    for model_name, s in summaries.items():
        for layer_name, score in s.per_layer_importance.items():
            from interpsuite.core.layer_naming import LayerNameFormatter
            cat = LayerNameFormatter.get_layer_category(
                layer_name, s.layer_type_map.get(layer_name)
            )
            rows.append({
                "model": model_name,
                "layer": layer_name,
                "kind": cat,
                "importance": score,
                "sparsity_top10": s.sparsity_per_layer.get(layer_name, float("nan")),
            })
    return pd.DataFrame(rows)


def fingerprint_matrix(summaries: Dict[str, ModelSummary]):
    """
    Stack all fingerprints into a DataFrame of shape [n_models, n_fingerprint_dims].
    Useful for clustering or PCA across models.
    """
    import pandas as pd
    names = list(summaries.keys())
    first = summaries[names[0]]
    if first.fingerprint.numel() == 0:
        return pd.DataFrame()
    rows = torch.stack([summaries[n].fingerprint for n in names], dim=0)
    return pd.DataFrame(
        rows.numpy(),
        index=names,
        columns=first.fingerprint_labels,
    )
