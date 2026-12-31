"""
Advanced extractors for narrower-but-important use-cases:

    - per_head_bundle(bundle, n_heads)        : attention-head importance matrix
                                                [n_attn_layers, n_heads] signed
    - src_tgt_from_sequential(raw_output)     : [src_len, tgt_len] matrix from
                                                a sequential-generation run
                                                (Inseq-style)
    - class_conditioned_summaries(...)        : loop CalibrationRunner over
                                                per-class targets and return
                                                Dict[class_idx, ModelSummary]

These sit on top of existing primitives — no new attribution math.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from interpsuite.core.target import TargetSpec, LogitTarget
from interpsuite.core.layer_naming import LayerNameFormatter
from interpsuite.core.output import RawOutput
from interpsuite.calibration.runner import CalibrationRunner
from interpsuite.multi.bundle import MultiMethodBundle
from interpsuite.sweep.summary import ModelSummary, build_summary


# --------------------------------------------------------------------------- heads

# Heuristic patterns that identify attention projection layers emitting
# [batch, seq, hidden] tensors where hidden = n_heads * d_head.
# Covers HF BERT, Llama, Mistral, Qwen (q_proj/k_proj/v_proj/o_proj) and
# GPT-2 / GPT-NeoX / BLOOM (c_attn / c_proj in attn scope).
_ATTN_PROJ_SUBSTRINGS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "query", "key", "value",
    "attn.q", "attn.k", "attn.v", "attn.o",
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "attention.self.query", "attention.self.key", "attention.self.value",
    "attention.output.dense",
    "attn.c_attn", "attn.c_proj",  # GPT-2 / BLOOM style
    "attention.c_attn", "attention.c_proj",
)


def _is_attention_projection(layer_name: str, layer_type_map: Dict[str, str]) -> bool:
    """Heuristic: does the layer name look like an attention Q/K/V/O projection?"""
    cat = LayerNameFormatter.get_layer_category(
        layer_name, layer_type_map.get(layer_name)
    )
    if cat == "Attention" or cat == "Cross-Attention":
        return True
    lower = layer_name.lower()
    return any(sub in lower for sub in _ATTN_PROJ_SUBSTRINGS)


def per_head_bundle(
    bundle: MultiMethodBundle,
    n_heads: int,
    method_idx: int = 0,
    *,
    signed: bool = True,
    aggregate: str = "sum",
):
    """
    Extract per-head importance for every attention-projection layer in the bundle.

    Args:
        bundle: A MultiMethodBundle where scores were captured at .shape("full").
        n_heads: Number of attention heads. Must divide the hidden dim.
        method_idx: Which method in the bundle to extract from.
        signed: Keep sign (True) or take abs (False).
        aggregate: 'sum' | 'mean' | 'max' across batch/seq/d_head.

    Returns:
        pandas.DataFrame with rows=attention layers, cols=head_0..head_{n-1},
        values = per-head importance scalar.
    """
    import pandas as pd
    from interpsuite.query.reshape import per_head_scores

    if method_idx >= len(bundle.method_names):
        raise IndexError(f"method_idx={method_idx} >= {len(bundle.method_names)}")

    scores = bundle.neuron_scores_per_method[method_idx]
    layer_type_map = bundle.layer_type_map

    rows: List[str] = []
    data: List[List[float]] = []

    for layer_name, tensor in scores.items():
        if not _is_attention_projection(layer_name, layer_type_map):
            continue
        # Need last dim == hidden_dim divisible by n_heads
        hidden = tensor.shape[-1]
        if hidden % n_heads != 0:
            continue
        head_vec = per_head_scores(
            tensor, n_heads=n_heads, signed=signed, aggregate=aggregate
        )
        rows.append(layer_name)
        data.append(head_vec.tolist())

    if not rows:
        return pd.DataFrame()

    cols = [f"head_{i}" for i in range(n_heads)]
    return pd.DataFrame(data, index=rows, columns=cols)


# --------------------------------------------------------------------------- src/tgt


def src_tgt_from_sequential(
    raw_output: RawOutput,
) -> torch.Tensor:
    """
    Extract an [src_len, tgt_len] attribution matrix from a sequential
    generation run (ExplanationRun with generation_config set, producing
    raw.metadata['sequential_attribution']=True and the values dict with
    'attribution_matrix' key).

    This mirrors the Inseq convention: rows = source (input) tokens,
    columns = generated (target) tokens; cell (i, j) = how much input
    token i influenced generation of token j.

    Args:
        raw_output: RawOutput from a sequential-generation ExplanationRun.

    Returns:
        Tensor[src_len, tgt_len]. Signs are preserved.
    """
    if not raw_output.metadata.get("sequential_attribution", False):
        raise ValueError(
            "src_tgt_from_sequential requires a RawOutput from a sequential "
            "generation run (raw.metadata['sequential_attribution'] is False or absent). "
            "Pass generation_config=GenerationConfig(...) to ExplanationRun."
        )

    values = raw_output.values
    if not isinstance(values, dict) or "attribution_matrix" not in values:
        raise ValueError(
            "Expected RawOutput.values['attribution_matrix'] from sequential run; "
            f"got values of type {type(values).__name__}."
        )

    matrix = values["attribution_matrix"]
    if not isinstance(matrix, torch.Tensor):
        raise TypeError(
            f"attribution_matrix must be torch.Tensor, got {type(matrix).__name__}"
        )
    return matrix.detach()


def src_tgt_dataframe(
    raw_output: RawOutput,
    *,
    src_tokens: Optional[List[str]] = None,
    tgt_tokens: Optional[List[str]] = None,
):
    """
    Wrap src_tgt_from_sequential into a pandas DataFrame with token labels.

    Args:
        raw_output: Sequential-generation RawOutput.
        src_tokens: Optional list of source token strings (len == src_len).
        tgt_tokens: Optional list of generated token strings (len == tgt_len).
            If omitted, uses raw.metadata['step_metadata'] token_text entries.

    Returns:
        pandas.DataFrame indexed by source tokens, columns by target tokens.
    """
    import pandas as pd

    mat = src_tgt_from_sequential(raw_output)
    src_len, tgt_len = mat.shape

    if tgt_tokens is None:
        step_meta = raw_output.metadata.get("step_metadata", [])
        tgt_tokens = [step.get("token_text", f"tgt_{i}") for i, step in enumerate(step_meta)]
        tgt_tokens = tgt_tokens[:tgt_len] or [f"tgt_{i}" for i in range(tgt_len)]
    if src_tokens is None:
        src_tokens = [f"src_{i}" for i in range(src_len)]

    return pd.DataFrame(mat.cpu().numpy(), index=src_tokens[:src_len], columns=tgt_tokens[:tgt_len])


# ----------------------------------------------------------------- class-conditioned


def class_conditioned_summaries(
    model: nn.Module,
    class_indices: List[int],
    batches: Iterable[Dict[str, torch.Tensor]],
    *,
    method_name: str = "IntegratedGradients",
    task_type: str = "text-classification",
    reduce: str = "mean",
    shape_mode: str = "neuron_1d",
    signed: bool = True,
    neuron_aggregate: str = "sum",
    layer_kind: Optional[str] = None,
    layer_pattern: Optional[str] = None,
    max_batches: Optional[int] = None,
    tokenizer: Optional[Any] = None,
    method_config: Optional[Dict[str, Any]] = None,
    n_depth_buckets: int = 3,
    model_name: str = "model",
    seed: int = 42,
) -> Dict[int, ModelSummary]:
    """
    Loop a CalibrationRunner over N different class targets on the same model
    and batches. Each class gets its own ModelSummary, enabling per-class
    attribution fingerprints (useful for TCAV-style concept analysis,
    calibration-based quantization per class, etc.).

    Args:
        model: The model to attribute.
        class_indices: List of class indices to explain, one summary per class.
        batches: Iterable of input batches (materialized once, reused per class).
        method_name, task_type, reduce, shape_mode, signed: CalibrationRunner args.
        neuron_aggregate, layer_kind, layer_pattern, max_batches, tokenizer,
            method_config: CalibrationRunner args.
        n_depth_buckets: Fingerprint depth resolution.
        model_name: Used for the ModelSummary model_name field.
        seed: Reproducibility seed.

    Returns:
        Dict[class_idx, ModelSummary].
    """
    batches_list = list(batches)
    results: Dict[int, ModelSummary] = {}

    for class_idx in class_indices:
        runner = CalibrationRunner(
            method_name=method_name,
            target_spec=LogitTarget(class_idx=class_idx),
            task_type=task_type,
            reduce=reduce,
            method_config=dict(method_config or {}),
            neuron_aggregate=neuron_aggregate,
            shape_mode=shape_mode,
            signed=signed,
        )
        calib = runner.run(
            model=model,
            batches=iter(batches_list),
            layer_kind=layer_kind,
            layer_pattern=layer_pattern,
            max_batches=max_batches,
            tokenizer=tokenizer,
            seed=seed,
        )
        summary = build_summary(
            calib,
            model_name=f"{model_name}/class{class_idx}",
            n_depth_buckets=n_depth_buckets,
        )
        results[class_idx] = summary

    return results


def class_fingerprint_matrix(
    summaries: Dict[int, ModelSummary],
):
    """Stack per-class fingerprints into a DataFrame [n_classes, fingerprint_dims]."""
    import pandas as pd
    if not summaries:
        return pd.DataFrame()
    first = next(iter(summaries.values()))
    rows = torch.stack(
        [summaries[c].fingerprint for c in summaries], dim=0
    )
    return pd.DataFrame(
        rows.numpy(),
        index=[f"class_{c}" for c in summaries],
        columns=first.fingerprint_labels,
    )
