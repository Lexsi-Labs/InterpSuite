"""
InterpSuite → Neuron-Level Pruning Integration

Provides get_neuron_importance() — a single callable that runs an attribution
method over a calibration dataset and returns per-neuron importance scores
ready for neuron-level pruning.

Your teammate's pruning library calls this function directly:

    from interpsuite import get_neuron_importance, LRPImportanceScorer, IGImportanceScorer

    # Low-level: any method, any dataset
    importance = get_neuron_importance(
        model=model,
        dataset=dataset,           # any iterable of (inputs_dict, label) pairs
        method="LRP",              # "LRP", "IntegratedGradients", or "DLBacktrace"
        task_type="generation",    # "generation", "text-classification", "image-classification"
        n_samples=500,
        layer_filter="all",        # "all" or "prunable"
    )

    # High-level scorer classes — drop-in replaceable:
    scorer = LRPImportanceScorer(model=model, dataset="wikitext-2", tokenizer=tok, n_samples=128)
    scorer = IGImportanceScorer(model=model, dataset="wikitext-2", tokenizer=tok, n_samples=128, n_steps=50)
    importance = scorer.run()
    # importance: {layer_name: Tensor[neurons]}  — ready for pruning

No files, no transfer. The dict lives in memory and is passed directly to
the pruning library's mask-generation function.

Layer filter options:
  "all"      — every layer the method tracked (Linear, Conv, Embedding, RMSNorm, SiLU, etc.)
  "prunable" — weight-bearing layers only (Linear, Conv*, Embedding) — for neuron-level pruning

Supported built-in datasets:
  "wikitext-2" — WikiText-2 train split (generation). Small, fast, good for quick tests.
  "c4"         — C4 English train split (generation). Large web corpus, streamed.
                 Truncated to max_length (default 256) — C4 docs are long.
  "sst2"       — SST-2 validation split (text-classification).



Aggregation:
  Within each sample (neuron_aggregate):
    abs().mean(dim=(batch, seq)) → [neurons]  — default "mean"
    abs().sum(dim=(batch, seq)) → [neurons]   — use "sum" for fixed-length inputs
    "mean" is the correct default for variable-length text: a neuron firing equally
    strongly on a 5-token and 50-token sentence gets the same score. For fixed-size
    images, mean and sum differ only by a constant factor so ranking is identical.

  Across samples (sample_reduce):
    "mean"      — straight mean of per-sample vectors (default). Stable, fast.
    "median"    — median across samples. Robust to outlier sentences (e.g. C4).
    "topk_freq" — counts how often each neuron appears in the top-k most important
                  neurons per sample. Identifies consistently important neurons.
                  Set topk_freq_k to control k (default 50).

  Per-sample normalization (normalize_per_sample):
    If True: divide each sample's total absolute relevance to 1 before accumulating.
    Ensures every sample contributes equal mass regardless of model confidence.
    Default True for LRP/IG, False for DLB (no conservation guarantee).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, Literal, Optional, Tuple

import torch
import torch.nn as nn


Method      = Literal["LRP", "IntegratedGradients", "DLBacktrace"]
TaskType    = Literal["generation", "text-classification", "image-classification"]
LayerFilter = Literal["all", "prunable"]


def get_neuron_importance(
    model: nn.Module,
    dataset: Iterable[Tuple[dict, int]],
    method: Method = "LRP",
    task_type: TaskType = "generation",
    n_samples: Optional[int] = None,
    layer_filter: LayerFilter = "prunable",
    normalize_per_sample: bool = True,
    n_steps: int = 50,
    ig_baseline="auto",
    dlb_tokenizer=None,
    neuron_aggregate: str = "mean",
    sample_reduce: str = "mean",
    topk_freq_k: int = 50,
    target_spec=None,
) -> Dict[str, torch.Tensor]:
    """
    Run an attribution method over a dataset and return per-neuron importance
    scores for neuron-level pruning.

    Args:
        model:
            The nn.Module to explain. Set to eval mode automatically.

        dataset:
            Any iterable yielding (inputs_dict, label) pairs.
            - inputs_dict: dict with "input_ids"/"attention_mask" (text) or
                           "pixel_values" (image)
            - label: int class index (ignored for generation tasks)

        method:
            "LRP"                 — Layer-wise Relevance Propagation
            "IntegratedGradients" — Integrated Gradients
            "DLBacktrace"         — DLBacktrace (requires dl-backtrace package)

        task_type:
            "generation"           — next-token prediction (LLaMA, GPT-2, Qwen)
            "text-classification"  — sequence classification (BERT, RoBERTa)
            "image-classification" — image classification (VGG, ResNet)

        n_samples:
            Max samples to process. None = process all.

        layer_filter:
            "all"      — every layer tracked (Linear, Conv, Embedding, RMSNorm, SiLU...)
            "prunable" — weight-bearing layers only (Linear, Conv*, Embedding)
                         Use this for neuron-level pruning.

        normalize_per_sample:
            If True (default): normalize each sample's scores by its total
            absolute relevance before averaging. This ensures every sample
            contributes equal total mass regardless of model confidence.
            If False: simple mean without normalization (faster, less stable).

        n_steps:
            Integration steps for IntegratedGradients. Ignored for LRP/DLB.

        ig_baseline:
            Where IntegratedGradients starts: "auto" (default), "pad", "eos", "bos", "zero" or a token id,
            as for ``IntegratedGradients(config={"baseline": ...})``. Ignored for LRP/DLB.

        dlb_tokenizer:
            Required when method="DLBacktrace" and task_type="generation".

        neuron_aggregate:
            How to reduce the batch+sequence dimensions to a 1D score per neuron
            within each sample. Applied inside get_neuron_scores().
            "mean" (default) — abs().mean() across batch and sequence positions.
                               Length-independent: a neuron firing equally strongly
                               on a 5-token and 50-token sentence gets the same score.
                               Correct for variable-length text (LLMs, BERT, Qwen).
                               Equivalent to "sum" for fixed-size inputs (images).
            "sum"            — abs().sum() — length-dependent. Only use if all
                               inputs in your dataset have the same sequence length.
            "max"            — abs().max() — peak activation per neuron.

        sample_reduce:
            How to combine per-sample score vectors into a single final vector.
            "mean"      (default) — straight mean across all samples.
            "median"              — median across samples. Robust to outlier sentences
                                    (useful for noisy datasets like C4).
            "topk_freq"           — counts how often each neuron appears in the top-k
                                    most important neurons per sample. Identifies
                                    consistently important neurons. Set topk_freq_k.

        topk_freq_k:
            k for sample_reduce="topk_freq". Default 50.

        target_spec:
            Optional TargetSpec instance overriding the default attribution
            target. When None (default), behaviour is unchanged: generation
            uses MaxLogitTarget (LRP/IG) or GenerationTarget (DLB), and
            classification uses LogitTarget(predicted class). When provided,
            the same TargetSpec is used for every sample (e.g. a
            RefusalMarginTarget for contrastive refusal attribution).

    Returns:
        Dict[str, Tensor] — {layer_name: Tensor[neurons]}
        Higher score = more important = keep when pruning.
        Lower score = less important = prune first.
    """
    if sample_reduce not in ("mean", "median", "topk_freq"):
        raise ValueError(
            f"Unknown sample_reduce={sample_reduce!r}. "
            "Choose from: 'mean', 'median', 'topk_freq'."
        )
    if neuron_aggregate not in ("sum", "mean", "max",
                                "signed_sum", "signed_mean", "signed_max"):
        raise ValueError(
            f"Unknown neuron_aggregate={neuron_aggregate!r}. "
            "Choose from: 'sum', 'mean', 'max', "
            "'signed_sum', 'signed_mean', 'signed_max'."
        )

    model.eval()

    # Build the attribution method ONCE and reuse across all samples.
    # For LRP: LXTBackend patches the model class on first call and caches
    # self.backend — reusing the same LRPMethod instance avoids re-running
    # BackendSelector and re-patching on every sample.
    # For DLB: a fresh method is still created per sample inside _run_one_sample
    # because DLB re-traces the model graph for each new seq_len.
    if method == "LRP":
        from interpsuite import LRPMethod
        _shared_method = LRPMethod(config={"return_layer_wise": True})
    elif method == "IntegratedGradients":
        from interpsuite.core.methods.gradient import IntegratedGradients
        _shared_method = IntegratedGradients(config={
            "return_layer_wise": True,
            "n_steps": n_steps,
            "baseline": ig_baseline,
        })
    else:
        _shared_method = None  # DLB creates fresh per sample

    # Storage depends on reduce mode
    accumulated: Dict[str, torch.Tensor] = OrderedDict()   # mean/sum running total
    median_store: Dict[str, list] = {}                      # median: list of tensors
    topk_counts: Dict[str, torch.Tensor] = {}               # topk_freq: hit counts
    n_processed = 0
    n_skipped   = 0
    first_error = None      # the first sample failure, reported if samples are skipped

    for item in dataset:
        if n_samples is not None and n_processed >= n_samples:
            break

        # Unpack (inputs_dict, label) or just inputs_dict
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            inputs, label = item[0], item[1]
        else:
            inputs = item
            label  = 0

        if not isinstance(inputs, dict):
            raise TypeError(
                f"dataset must yield (inputs_dict, label) pairs. Got: {type(inputs)}"
            )

        try:
            scores = _run_one_sample(
                model=model,
                inputs=inputs,
                label=int(label),
                method=method,
                task_type=task_type,
                layer_filter=layer_filter,
                n_steps=n_steps,
                ig_baseline=ig_baseline,
                dlb_tokenizer=dlb_tokenizer,
                shared_method=_shared_method,
                neuron_aggregate=neuron_aggregate,
                target_spec=target_spec,
            )
        except Exception as e:
            n_skipped += 1
            if first_error is None:
                first_error = f"{type(e).__name__}: {e}"
            if n_processed == 0 and n_skipped == 1:
                # Surface the first error so it's not silently swallowed
                import warnings
                warnings.warn(
                    f"First sample failed with: {type(e).__name__}: {e}. "
                    "Subsequent failures will be silently skipped.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            continue

        if not scores:
            n_skipped += 1
            continue

        # Per-sample normalization: divide by total absolute relevance mass
        # so every sample contributes equally regardless of model confidence.
        if normalize_per_sample:
            total = sum(s.abs().sum().item() for s in scores.values())
            if total > 1e-12:
                scores = {k: v / total for k, v in scores.items()}

        for layer_name, s in scores.items():
            t = s.detach().cpu().float()
            if sample_reduce in ("mean", "sum"):
                if layer_name not in accumulated:
                    accumulated[layer_name] = t.clone()
                elif accumulated[layer_name].shape == t.shape:
                    accumulated[layer_name] += t
                else:
                    # A neuron score must have the same size for every sample. Skipping the sample would
                    # silently drop data and still divide by n_processed.
                    raise RuntimeError(
                        f"Neuron scores for layer {layer_name!r} changed size between samples "
                        f"({tuple(accumulated[layer_name].shape)} vs {tuple(t.shape)}): they are not "
                        "per-neuron scores (e.g. per-token). Check get_neuron_scores() for this layer type."
                    )
            elif sample_reduce == "median":
                median_store.setdefault(layer_name, []).append(t)
            elif sample_reduce == "topk_freq":
                if layer_name not in topk_counts:
                    topk_counts[layer_name] = torch.zeros_like(t)
                k = min(topk_freq_k, t.numel())
                if k > 0:
                    _, idx = torch.topk(t.abs(), k, largest=True)
                    topk_counts[layer_name].flatten()[idx] += 1.0

        n_processed += 1

    if n_processed == 0:
        raise RuntimeError(
            "No samples processed successfully. "
            "Check that your dataset yields valid (inputs_dict, label) pairs "
            "and that the model and method are compatible."
            + (f" All {n_skipped} samples failed; the first error was: {first_error}" if first_error else "")
        )
    if n_skipped and first_error:
        import warnings
        warnings.warn(
            f"{n_skipped} sample(s) failed and were left out; the scores are from the {n_processed} that ran. "
            f"First error: {first_error}", RuntimeWarning, stacklevel=2)

    # Finalize across-sample reduction
    if sample_reduce == "mean":
        return {name: t / n_processed for name, t in accumulated.items()}
    elif sample_reduce == "sum":
        return accumulated
    elif sample_reduce == "median":
        return {
            name: torch.stack(tensors).median(dim=0).values
            for name, tensors in median_store.items()
        }
    else:  # topk_freq
        return topk_counts


# ── Internal helpers ──────────────────────────────────────────────────────────

def _run_one_sample(
    model: nn.Module,
    inputs: dict,
    label: int,
    method: str,
    task_type: str,
    layer_filter: str,
    n_steps: int,
    dlb_tokenizer,
    shared_method=None,
    ig_baseline="auto",
    neuron_aggregate: str = "mean",
    target_spec=None,
) -> Dict[str, torch.Tensor]:
    """
    Run attribution on one sample and return per-layer 1D scores.

    Aggregation within sample: abs().mean(dim=(batch, seq)) → [neurons]
    This is length-independent — a neuron firing equally strongly on a
    10-token and 100-token sentence gets the same score.

    For DLB: uses get_output_neuron_scores() which resolves output activations
    via FX graph child BFS (not linear index shift). Handles prunable layers
    (Linear, Conv*, Embedding) and shape-preserving leaves (SiLU, ReLU, etc.).
    For LRP/IG: uses get_neuron_scores() or get_prunable_neuron_scores() since
    they store output activations directly via forward hooks.
    """
    from interpsuite import ExplanationRun
    from interpsuite.core.target import LogitTarget, MaxLogitTarget, GenerationTarget

    # ── Wrap model per method ─────────────────────────────────────────────
    # Each method needs a different wrapper. We detect raw HF causal LMs
    # (has .config and .generate) and wrap them appropriately.
    # Already-wrapped models (no .config) are passed through unchanged.
    # Image models (task_type="image-classification") are never wrapped.

    _is_raw_hf_causal_lm = (
        hasattr(model, 'config') and
        hasattr(model, 'generate') and
        task_type != 'image-classification'
    )
    # Also handle the case where model is an LRP/IG _AutoWrapper from a previous
    # scorer construction — it has self.model pointing to the raw HF model.
    _inner_hf = getattr(model, 'model', None)
    _is_wrapped_hf = (
        _inner_hf is not None and
        hasattr(_inner_hf, 'config') and
        hasattr(_inner_hf, 'generate') and
        not hasattr(model, 'config')  # wrapper itself has no .config
    )
    # The actual HF causal LM to wrap
    _hf_model = (model if _is_raw_hf_causal_lm
                 else _inner_hf if _is_wrapped_hf
                 else None)

    if method in ("LRP", "IntegratedGradients") and _hf_model is not None:
        # LRP needs:
        #   1. forward() → plain logits (not HF dataclass)
        #   2. get_input_embeddings() for embedding-space gradient computation
        #   3. use_cache=False to avoid KV-cache side effects
        #   4. inputs_embeds support (LRP/IG operate in embedding space)
        #   5. self.model for LXT's _get_model_module to unwrap and find arch type
        # bfloat16 is fine — LXT patches work with bfloat16.
        # IG has the same requirements as LRP for the wrapper.
        #
        # For multimodal models (e.g. Gemma3ForConditionalGeneration), the
        # top-level forward() doesn't cleanly support inputs_embeds for IG's
        # interpolation loop. We detect this and route through the text
        # backbone (model.model) + lm_head directly.
        _is_multimodal = (
            'ConditionalGeneration' in type(_hf_model).__name__ and
            hasattr(_hf_model, 'model') and hasattr(_hf_model, 'lm_head')
        )

        # Fix: Disable padding_idx on embeddings to prevent CUDA asserts
        # from _no_grad_embedding_renorm_ when requires_grad=True.
        # Must be done on the raw model BEFORE wrapping, because
        # prepare_for_explanation may not traverse into the wrapper correctly.
        import torch.nn as _nn
        for _module in _hf_model.modules():
            if isinstance(_module, _nn.Embedding) and _module.padding_idx is not None:
                _module.padding_idx = None

        class _LRPIGWrapper(nn.Module):
            def __init__(self, hf_model, multimodal=False):
                super().__init__()
                self.model = hf_model  # LXT unwraps via self.model
                self._multimodal = multimodal

            def forward(self, input_ids=None, attention_mask=None,
                        inputs_embeds=None, **kwargs):
                if self._multimodal and inputs_embeds is not None:
                    # Route through text backbone directly, bypassing
                    # multimodal routing that doesn't handle inputs_embeds
                    text_model = self.model.model  # e.g. Gemma3TextModel
                    hidden = text_model(
                        input_ids=None,
                        attention_mask=attention_mask,
                        inputs_embeds=inputs_embeds,
                        use_cache=False,
                    )
                    # text_model returns BaseModelOutputWithPast or similar
                    last_hidden = hidden[0] if isinstance(hidden, tuple) else hidden.last_hidden_state
                    return self.model.lm_head(last_hidden)
                else:
                    return self.model(
                        input_ids=input_ids if inputs_embeds is None else None,
                        attention_mask=attention_mask,
                        inputs_embeds=inputs_embeds,
                        use_cache=False,
                    ).logits

            def get_input_embeddings(self):
                return self.model.get_input_embeddings()

        _active_model = _LRPIGWrapper(_hf_model, multimodal=_is_multimodal).to(
            next(_hf_model.parameters()).device
        ).eval()

    elif method == "DLBacktrace" and _hf_model is not None:
        # DLB needs:
        #   1. forward(input_ids, attention_mask) → plain logits tensor (no dataclass)
        #   2. float32 — DLB's relevance propagation calls .numpy() internally
        #   3. Positional args only — torch.export cannot handle **kwargs
        # DLBacktraceMethod.explain() checks hasattr(model, 'generate') to decide
        # whether to wrap. _DLBWrapper has no .generate, so it's used as-is.
        _hf_model.float()  # in-place cast to float32

        class _DLBWrapper(nn.Module):
            def __init__(self, hf_model):
                super().__init__()
                self.model = hf_model

            def forward(self, input_ids, attention_mask):
                return self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits

            def get_input_embeddings(self):
                return self.model.get_input_embeddings()

        _active_model = _DLBWrapper(_hf_model).to(
            next(_hf_model.parameters()).device
        ).eval()

    else:
        # Already a compatible wrapper, or image model — use as-is
        _active_model = model

    # ── Build method ──────────────────────────────────────────────────────
    # Use shared_method if provided (LRP/IG) — avoids re-patching on every sample.
    # DLB always creates a fresh instance (re-traces graph for each seq_len).
    if shared_method is not None and method != "DLBacktrace":
        attr_method = shared_method
    elif method == "LRP":
        from interpsuite import LRPMethod
        attr_method = LRPMethod(config={"return_layer_wise": True})
    elif method == "IntegratedGradients":
        from interpsuite.core.methods.gradient import IntegratedGradients
        attr_method = IntegratedGradients(config={
            "return_layer_wise": True,
            "n_steps": n_steps,
            "baseline": ig_baseline,
        })
    elif method == "DLBacktrace":
        from interpsuite import DLBacktraceMethod
        # Fresh DLBacktraceMethod per sample — DLB re-traces the model graph
        # for each new input shape (seq_len changes between sentences).
        cfg: dict = {"dl_task": task_type}
        if task_type == "generation":
            if dlb_tokenizer is None:
                raise ValueError(
                    "DLBacktrace generation requires dlb_tokenizer. "
                    "Pass dlb_tokenizer=your_tokenizer to get_neuron_importance()."
                )
            cfg["tokenizer"] = dlb_tokenizer
            cfg["max_new_tokens"] = 1
        attr_method = DLBacktraceMethod(config=cfg)
    else:
        raise ValueError(
            f"Unknown method '{method}'. "
            "Choose from: 'LRP', 'IntegratedGradients', 'DLBacktrace'."
        )

    # ── Build target ──────────────────────────────────────────────────────
    # An explicit target_spec (e.g. RefusalMarginTarget) overrides the default.
    if target_spec is None:
        if task_type == "generation":
            if method == "DLBacktrace":
                target_spec = GenerationTarget()
            else:
                target_spec = MaxLogitTarget()
        else:
            # Classification: use predicted class for faithful attribution
            device = next(_active_model.parameters()).device
            moved = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            with torch.no_grad():
                out = _active_model(**moved)
                if hasattr(out, 'logits'):
                    out = out.logits
                pred = int(out.argmax(dim=-1).item() if out.dim() <= 2 else
                           out[0, -1].argmax().item())
            target_spec = LogitTarget(class_idx=pred)

    # ── Run explanation ───────────────────────────────────────────────────
    run = ExplanationRun(
        model=_active_model,
        inputs=inputs,
        target_spec=target_spec,
        method=attr_method,
        task_type=task_type,
        seed=0,
    )
    raw = run.execute()["raw"]

    # ── Extract scores ────────────────────────────────────────────────────
    if method == "DLBacktrace":
        return raw.get_output_neuron_scores(
            aggregate=neuron_aggregate,
            model=_active_model,
            layer_filter=layer_filter,
        )
    else:
        # LRP and IG store output activations directly.
        if layer_filter == "all":
            return raw.get_neuron_scores(aggregate=neuron_aggregate)
        else:
            return raw.get_prunable_neuron_scores(aggregate=neuron_aggregate)


# ── Dataset helpers ───────────────────────────────────────────────────────────

_SUPPORTED_DATASETS = {
    "wikitext-2":  ("wikitext", "wikitext-2-raw-v1", "generation"),
    "c4":          ("c4",       "en",                 "generation"),
    "sst2":        ("sst2",     None,                 "text-classification"),
    "sst-2":       ("sst2",     None,                 "text-classification"),
}

# Hub repository of each dataset. The short names ("wikitext", "sst2") are legacy aliases that huggingface_hub 1.0
# and newer reject ("Repository id must be 'namespace/name'"); transformers 5 brings such a hub in.
_DATASET_REPOS = {"wikitext": "Salesforce/wikitext", "c4": "allenai/c4", "sst2": "stanfordnlp/sst2"}


def _build_batches(
    dataset_name: str,
    tokenizer,
    n_samples: int,
    device,
    seed: int = 42,
    max_length: Optional[int] = None,
):
    """
    Load a named dataset and yield (inputs_dict, label) pairs.

    Supported names:
      "wikitext-2"  — WikiText-2 train split, generation task
      "c4"          — C4 English train split (streaming), generation task
      "sst2"        — SST-2 validation split, text-classification task

    Filters empty lines and section headers. Shuffles with fixed seed.
    Skips sequences shorter than 2 tokens.

    C4 notes:
      - Loaded with streaming=True — the full dataset is ~750GB and cannot
        be loaded into memory. A shuffle buffer of 10000 is used to randomise
        the sample without loading the full split.
      - C4 documents are typically much longer than WikiText-2 sentences.
        Set max_length (e.g. 128 or 256) to cap sequence length, otherwise
        a single document may be thousands of tokens — slow for all methods
        and especially for DLB which re-traces the FX graph per sequence length.
    """
    import random
    from datasets import load_dataset as _load_dataset

    if dataset_name.lower() not in _SUPPORTED_DATASETS:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Supported: {list(_SUPPORTED_DATASETS.keys())}. "
            "Or pass batches= directly for custom datasets."
        )

    hf_name, hf_config, _ = _SUPPORTED_DATASETS[dataset_name.lower()]

    if hf_name == "wikitext":
        raw = _load_dataset(_DATASET_REPOS[hf_name], hf_config, split="train")
        texts = [
            r["text"].strip() for r in raw
            if r["text"].strip() and not r["text"].strip().startswith("=")
        ]
        random.seed(seed)
        random.shuffle(texts)

        def _gen():
            for text in texts[:n_samples]:
                enc = tokenizer(
                    text,
                    return_tensors="pt",
                    padding=False,
                    truncation=(max_length is not None),
                    max_length=max_length,
                )
                if enc["input_ids"].shape[1] < 2:
                    continue
                yield {k: v.to(device) for k, v in enc.items()}, 0

        return _gen()

    elif hf_name == "c4":
        # Load C4 directly — HuggingFace has auto-converted it to Parquet.
        # Do NOT pass trust_remote_code (removed in recent datasets versions).
        # Without it, load_dataset routes to the Parquet version, not c4.py.
        raw = _load_dataset(
            "allenai/c4",
            "en",
            split="train",
            streaming=True,
        )
        raw = raw.shuffle(seed=seed, buffer_size=10_000)
        
        def _gen():
            n_yielded = 0
            for row in raw:
                if n_yielded >= n_samples:
                    break
                text = row["text"].strip()
                if not text:
                    continue
                enc = tokenizer(
                    text,
                    return_tensors="pt",
                    padding=False,
                    truncation=True,                    # always truncate for C4
                    max_length=max_length or 256,       # default 256 — C4 docs are long
                )
                if enc["input_ids"].shape[1] < 2:
                    continue
                yield {k: v.to(device) for k, v in enc.items()}, 0
                n_yielded += 1

        return _gen()

    elif hf_name == "sst2":
        raw = _load_dataset(_DATASET_REPOS[hf_name], split="validation")
        samples = list(raw)
        random.seed(seed)
        random.shuffle(samples)

        def _gen():
            for item in samples[:n_samples]:
                enc = tokenizer(
                    item["sentence"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=128,
                    padding=False,
                )
                yield {k: v.to(device) for k, v in enc.items()}, int(item["label"])

        return _gen()

    else:
        raise ValueError(f"Unhandled dataset: {hf_name}")


# ── Scorer classes ────────────────────────────────────────────────────────────

class _BaseImportanceScorer:
    """
    Base class for importance scorers.

    Accepts either:
      - batches: pre-built iterable of (inputs_dict, label) pairs
      - dataset: string name ("wikitext-2", "sst2") — auto-loaded internally
                 requires tokenizer to be passed

    Handles model auto-wrapping for raw HuggingFace models.
    """

    def __init__(
        self,
        model: nn.Module,
        batches=None,
        n_samples: int = 128,
        task_type: TaskType = "generation",
        layer_filter: LayerFilter = "prunable",
        normalize_per_sample: bool = True,
        dataset: str = None,
        tokenizer=None,
        dataset_seed: int = 42,
        max_length: Optional[int] = None,
        neuron_aggregate: str = "mean",
        sample_reduce: str = "mean",
        topk_freq_k: int = 50,
    ):
        if batches is None and dataset is None:
            raise ValueError(
                "Provide either batches= (pre-built iterable) or "
                "dataset= (string name like 'wikitext-2' or 'sst2')."
            )
        if dataset is not None and tokenizer is None:
            raise ValueError(
                "tokenizer= is required when using dataset= for auto-loading."
            )

        self.model = self._maybe_wrap(model, task_type)
        self.n_samples = n_samples
        self.task_type = task_type
        self.layer_filter = layer_filter
        self.normalize_per_sample = normalize_per_sample
        self.dataset_seed = dataset_seed
        self.max_length = max_length
        self.neuron_aggregate = neuron_aggregate
        self.sample_reduce = sample_reduce
        self.topk_freq_k = topk_freq_k

        if dataset is not None:
            # Auto-load dataset — build batches lazily in run()
            self._dataset_name = dataset
            self._tokenizer = tokenizer
            self._batches = None
        else:
            self._dataset_name = None
            self._tokenizer = tokenizer
            self._batches = batches

    def _get_batches(self):
        """Return batches — either pre-built or auto-loaded from dataset name."""
        if self._batches is not None:
            return self._batches
        device = next(self.model.parameters()).device
        return _build_batches(
            self._dataset_name,
            self._tokenizer,
            self.n_samples,
            device,
            seed=self.dataset_seed,
            max_length=self.max_length,
        )

    @staticmethod
    def _maybe_wrap(model: nn.Module, task_type: str) -> nn.Module:
        """
        Passthrough — wrapping is handled per-method in _run_one_sample.
        Each method (LRP, IG, DLB) needs different wrapper properties,
        so wrapping is deferred to run time rather than scorer construction.
        """
        return model

    def run(self) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


class LRPImportanceScorer(_BaseImportanceScorer):
    """
    Compute LRP-based neuron importance scores over a dataset.

    Usage with pre-built batches:
        scorer = LRPImportanceScorer(
            model=model,
            batches=my_batches,
            n_samples=128,
            task_type="generation",
        )

    Usage with built-in dataset (auto-loads and tokenizes):
        scorer = LRPImportanceScorer(
            model=model,
            dataset="wikitext-2",    # or "sst2"
            tokenizer=tokenizer,
            n_samples=128,
            task_type="generation",
        )

    importance = scorer.run()
    # {layer_name: Tensor[neurons]}
    """

    def __init__(
        self,
        model: nn.Module,
        batches=None,
        n_samples: int = 128,
        task_type: TaskType = "generation",
        layer_filter: LayerFilter = "prunable",
        normalize_per_sample: bool = True,
        dataset: str = None,
        tokenizer=None,
        dataset_seed: int = 42,
        max_length: Optional[int] = None,
        neuron_aggregate: str = "mean",
        sample_reduce: str = "mean",
        topk_freq_k: int = 50,
    ):
        super().__init__(
            model=model, batches=batches, n_samples=n_samples,
            task_type=task_type, layer_filter=layer_filter,
            normalize_per_sample=normalize_per_sample,
            dataset=dataset, tokenizer=tokenizer, dataset_seed=dataset_seed,
            max_length=max_length, neuron_aggregate=neuron_aggregate,
            sample_reduce=sample_reduce, topk_freq_k=topk_freq_k,
        )

    def run(self) -> Dict[str, torch.Tensor]:
        return get_neuron_importance(
            model=self.model,
            dataset=self._get_batches(),
            method="LRP",
            task_type=self.task_type,
            n_samples=self.n_samples,
            layer_filter=self.layer_filter,
            normalize_per_sample=self.normalize_per_sample,
            neuron_aggregate=self.neuron_aggregate,
            sample_reduce=self.sample_reduce,
            topk_freq_k=self.topk_freq_k,
        )


class IGImportanceScorer(_BaseImportanceScorer):
    """
    Compute Integrated Gradients neuron importance scores over a dataset.

    IG formula per layer:
        contribution = (output - baseline) × avg_gradient_along_path
        baseline = zero-embedding (PAD token id=0) for text; zero tensor for images
        path = n_steps linear interpolations from baseline to input

    Drop-in replacement for LRPImportanceScorer — same interface, same output format.
    No LXT monkey-patch required. n_steps forward+backward passes per sample
    (default 50), so IG is ~50x slower than LRP per sample.

    Usage with pre-built batches:
        scorer = IGImportanceScorer(
            model=model,
            batches=my_batches,          # iterable of (inputs_dict, label)
            n_samples=128,
            task_type="generation",      # or "text-classification" / "image-classification"
            n_steps=50,
        )

    Usage with built-in dataset (auto-loads and tokenizes):
        scorer = IGImportanceScorer(
            model=model,
            dataset="wikitext-2",        # or "sst2"
            tokenizer=tokenizer,
            n_samples=128,
            task_type="generation",
            n_steps=50,
        )

    importance = scorer.run()
    # {layer_name: Tensor[neurons]} — same format as LRPImportanceScorer
    # layer_filter="prunable" → Linear, Conv*, Embedding only (for neuron-level pruning)
    # layer_filter="all"      → every layer IG tracked (Linear, RMSNorm, SiLU, etc.)
    """

    def __init__(
        self,
        model: nn.Module,
        batches=None,
        n_samples: int = 128,
        task_type: TaskType = "generation",
        layer_filter: LayerFilter = "prunable",
        normalize_per_sample: bool = True,
        n_steps: int = 50,
        ig_baseline="auto",
        dataset: str = None,
        tokenizer=None,
        dataset_seed: int = 42,
        max_length: Optional[int] = None,
        neuron_aggregate: str = "mean",
        sample_reduce: str = "mean",
        topk_freq_k: int = 50,
    ):
        super().__init__(
            model=model, batches=batches, n_samples=n_samples,
            task_type=task_type, layer_filter=layer_filter,
            normalize_per_sample=normalize_per_sample,
            dataset=dataset, tokenizer=tokenizer, dataset_seed=dataset_seed,
            max_length=max_length, neuron_aggregate=neuron_aggregate,
            sample_reduce=sample_reduce, topk_freq_k=topk_freq_k,
        )
        self.n_steps = n_steps
        self.ig_baseline = ig_baseline

    def run(self) -> Dict[str, torch.Tensor]:
        return get_neuron_importance(
            model=self.model,
            dataset=self._get_batches(),
            method="IntegratedGradients",
            task_type=self.task_type,
            n_samples=self.n_samples,
            layer_filter=self.layer_filter,
            normalize_per_sample=self.normalize_per_sample,
            n_steps=self.n_steps,
            ig_baseline=self.ig_baseline,
            neuron_aggregate=self.neuron_aggregate,
            sample_reduce=self.sample_reduce,
            topk_freq_k=self.topk_freq_k,
        )


class DLBImportanceScorer(_BaseImportanceScorer):
    """
    Compute DLBacktrace neuron importance scores over a dataset.

    Pass a raw AutoModelForCausalLM — DLB wrapping (float32 cast, self.model
    structure) is handled internally per sample in _run_one_sample.

    normalize_per_sample defaults to False — DLB does not propagate a
    per-sample scalar output backwards, so total attribution mass is not
    tied to model confidence and normalizing it has no principled basis.

    layer_filter options:
      "prunable" (default) — Linear, Conv*, Embedding only.
      "all" — also includes shape-preserving leaf types (SiLU, ReLU, GELU, etc.)
              that have exactly 1 FX node per module path. Container types
              (LlamaAttention, LlamaDecoderLayer, LlamaRMSNorm) are always
              excluded since they map to multiple FX nodes per path.

    Usage with built-in dataset:
        scorer = DLBImportanceScorer(
            model=model,              # raw AutoModelForCausalLM — auto-wrapped internally
            dataset="wikitext-2",
            tokenizer=tokenizer,
            n_samples=128,
            task_type="generation",
            layer_filter="all",
        )
        importance = scorer.run()
    """

    def __init__(
        self,
        model: nn.Module,
        batches=None,
        n_samples: int = 128,
        task_type: TaskType = "generation",
        layer_filter: LayerFilter = "prunable",
        normalize_per_sample: bool = False,
        dlb_tokenizer=None,
        dataset: str = None,
        tokenizer=None,
        dataset_seed: int = 42,
        max_length: Optional[int] = None,
        neuron_aggregate: str = "mean",
        sample_reduce: str = "mean",
        topk_freq_k: int = 50,
    ):
        # normalize_per_sample defaults to False for DLB: DLB does not start
        # from a per-sample scalar output and propagate it back, so total mass
        # in all_wt is not tied to model confidence the way LRP/IG totals are.
        # Normalizing would distort scores without a principled justification.
        super().__init__(
            model=model, batches=batches, n_samples=n_samples,
            task_type=task_type, layer_filter=layer_filter,
            normalize_per_sample=normalize_per_sample,
            dataset=dataset, tokenizer=tokenizer, dataset_seed=dataset_seed,
            max_length=max_length, neuron_aggregate=neuron_aggregate,
            sample_reduce=sample_reduce, topk_freq_k=topk_freq_k,
        )
        # dlb_tokenizer for generation (separate from dataset tokenizer)
        self.dlb_tokenizer = dlb_tokenizer or tokenizer

    def run(self) -> Dict[str, torch.Tensor]:
        return get_neuron_importance(
            model=self.model,
            dataset=self._get_batches(),
            method="DLBacktrace",
            task_type=self.task_type,
            n_samples=self.n_samples,
            layer_filter=self.layer_filter,
            normalize_per_sample=self.normalize_per_sample,
            dlb_tokenizer=self.dlb_tokenizer,
            neuron_aggregate=self.neuron_aggregate,
            sample_reduce=self.sample_reduce,
            topk_freq_k=self.topk_freq_k,
        )


class ImportanceScorer(_BaseImportanceScorer):
    """
    Unified importance scorer — pass method as a string instead of using
    three separate scorer classes.

    Replaces LRPImportanceScorer, IGImportanceScorer, DLBImportanceScorer.

    Usage:
        scorer = ImportanceScorer(
            model=model,
            method="LRP",              # "LRP", "IntegratedGradients", "DLBacktrace"
            dataset="wikitext-2",
            tokenizer=tokenizer,
            n_samples=128,
            task_type="generation",
            layer_filter="all",
        )
        importance = scorer.run()
        # {layer_name: Tensor[neurons]}

    method-specific notes:
      "LRP"                — normalize_per_sample=True by default
      "IntegratedGradients"— normalize_per_sample=True by default; n_steps=50
      "DLBacktrace"        — normalize_per_sample=False by default (no conservation
                             guarantee); layer_filter="prunable" returns Linear/Conv/
                             Embedding; layer_filter="all" also adds SiLU/ReLU/GELU
                             etc. (single-node-per-path leaf types only); requires
                             dlb_tokenizer for generation tasks; DLB wrapping
                             (float32 cast, self.model structure) is handled
                             internally — pass raw AutoModelForCausalLM directly
    """

    def __init__(
        self,
        model: nn.Module,
        method: Method = "LRP",
        batches=None,
        n_samples: int = 128,
        task_type: TaskType = "generation",
        layer_filter: LayerFilter = "prunable",
        normalize_per_sample: bool = None,
        n_steps: int = 50,
        ig_baseline="auto",
        dlb_tokenizer=None,
        dataset: str = None,
        tokenizer=None,
        dataset_seed: int = 42,
        max_length: Optional[int] = None,
        neuron_aggregate: str = "mean",
        sample_reduce: str = "mean",
        topk_freq_k: int = 50,
        save_path: Optional[str] = None,
    ):
        if method not in ("LRP", "IntegratedGradients", "DLBacktrace"):
            raise ValueError(
                f"Unknown method '{method}'. "
                "Choose from: 'LRP', 'IntegratedGradients', 'DLBacktrace'."
            )

        if normalize_per_sample is None:
            normalize_per_sample = False if method == "DLBacktrace" else True

        super().__init__(
            model=model, batches=batches, n_samples=n_samples,
            task_type=task_type, layer_filter=layer_filter,
            normalize_per_sample=normalize_per_sample,
            dataset=dataset, tokenizer=tokenizer, dataset_seed=dataset_seed,
            max_length=max_length, neuron_aggregate=neuron_aggregate,
            sample_reduce=sample_reduce, topk_freq_k=topk_freq_k,
        )
        self.method = method
        self.n_steps = n_steps
        self.ig_baseline = ig_baseline
        self.dlb_tokenizer = dlb_tokenizer or tokenizer
        self.save_path = save_path

    def run(self) -> Dict[str, torch.Tensor]:
        result = get_neuron_importance(
            model=self.model,
            dataset=self._get_batches(),
            method=self.method,
            task_type=self.task_type,
            n_samples=self.n_samples,
            layer_filter=self.layer_filter,
            normalize_per_sample=self.normalize_per_sample,
            n_steps=self.n_steps,
            ig_baseline=self.ig_baseline,
            dlb_tokenizer=self.dlb_tokenizer,
            neuron_aggregate=self.neuron_aggregate,
            sample_reduce=self.sample_reduce,
            topk_freq_k=self.topk_freq_k,
        )
        if self.save_path is not None:
            torch.save(result, self.save_path)
            print(f"Importance scores saved to: {self.save_path}")
        return result
