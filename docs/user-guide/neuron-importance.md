# Neuron Importance Scoring

`ImportanceScorer` runs an attribution method over a calibration dataset and aggregates per-neuron importance scores across all samples. The output can be used directly in pruning, quantization sensitivity analysis, or any other compression workflow.

---

## ImportanceScorer

```python
from interpsuite import ImportanceScorer
import torch

scorer = ImportanceScorer(
    model=model,
    method="LRP",               # "LRP", "IntegratedGradients", or "DLBacktrace" (GPU only)
    dataset="wikitext-2",       # built-in: "wikitext-2" | "c4" | "sst2"
    tokenizer=tokenizer,
    n_samples=128,
    task_type="generation",
    layer_filter="prunable",    # "prunable" (weight-bearing) | "all" (every tracked layer)
    neuron_aggregate="mean",    # length-independent, correct for variable-length text
    sample_reduce="mean",       # "mean" | "median" | "topk_freq"
    normalize_per_sample=True,  # equal mass per sample regardless of model confidence
)

importance = scorer.run()
# {layer_name: Tensor[neurons]}; higher score = more important to the model's predictions

torch.save(importance, "neuron_importance.pt")
```

The result is a plain dict held in memory. Pass it directly to a pruning library's mask-generation function; nothing has to be written to disk first.

<figure markdown>
  ![Stability vs. causal validity and contrastive refusal-editing specificity on LLaMA-3.1-8B](../assets/fig-case-study.png)
  <figcaption>Companion causal audit on LLaMA-3.1-8B using InterpSuite importance scores: <strong>(a)</strong> attribution selectors (LRP, IG, Consensus-2) achieve 2–4 orders of magnitude lower 30% LeRF perplexity than highly rank-stable baselines (Wanda, MeanActivation); <strong>(b)</strong> signed contrastive LRP masks lift harmful-prompt refusal by +0.46 to +0.77 over layer-matched random controls across all five harm domains.</figcaption>
</figure>

---

## Aggregation Options

Two reductions happen: within each sample (`neuron_aggregate`) and across samples (`sample_reduce`).

| Parameter | Options | Notes |
|---|---|---|
| `neuron_aggregate` | `"mean"` (default), `"sum"`, `"max"` | `"mean"` is length-independent: a neuron firing equally strongly on a 5-token and a 50-token sentence gets the same score. Correct for variable-length text. Use `"sum"` only for fixed-length inputs. |
| `sample_reduce` | `"mean"` (default), `"median"`, `"topk_freq"` | `"median"` is robust to long-tail outliers (e.g. C4); `"topk_freq"` counts how often each neuron appears in the top-k per sample, identifying consistently important neurons. |
| `layer_filter` | `"prunable"` (default), `"all"` | `"prunable"` returns weight-bearing layers (Linear, Conv*, Embedding); `"all"` returns every tracked layer. |

### Per-sample normalization

`normalize_per_sample=True` divides each sample's total absolute relevance to a fixed mass before accumulating, so every sample contributes equally regardless of model confidence. It defaults to `True` for LRP/IG and `False` for DLBacktrace (which has no conservation guarantee, so total mass is not tied to confidence).

---

## Scorer Variants

`ImportanceScorer` is the unified entry point. Three method-specific subclasses exist with the same interface and method-appropriate defaults:

```python
from interpsuite import LRPImportanceScorer, IGImportanceScorer, DLBImportanceScorer

scorer = LRPImportanceScorer(model=model, dataset="wikitext-2",
                             tokenizer=tokenizer, n_samples=128)
scorer = IGImportanceScorer(model=model, dataset="wikitext-2",
                            tokenizer=tokenizer, n_samples=128, n_steps=50)
scorer = DLBImportanceScorer(model=model, dataset="wikitext-2",
                             tokenizer=tokenizer, n_samples=128)  # raw HF model — wrapping handled internally
```

For Integrated Gradients, `ig_baseline` chooses where the path starts (`"auto"` by default; `"pad"`, `"eos"`, `"bos"`, `"zero"` or a token id), as `baseline` does on the method itself:

```python
scorer = IGImportanceScorer(model=model, dataset="wikitext-2", tokenizer=tokenizer,
                            n_samples=128, n_steps=50, ig_baseline="zero")
```

DLBacktrace is GPU only: see [its requirements](../methods/dlbacktrace.md#requirements).

You can also pass pre-built `batches=` (an iterable of `(inputs_dict, label)` pairs) instead of a dataset name.

---

## Built-in Datasets

| Name | Task | Notes |
|---|---|---|
| `"wikitext-2"` | generation | WikiText-2 train split, shuffled |
| `"c4"` | generation | C4 streamed; truncated to `max_length` (default 256 tokens) |
| `"sst2"` | text-classification | SST-2 validation split |

C4 is loaded with streaming (the full split is ~750 GB) and a shuffle buffer of 10,000. Because C4 documents are long, sequences are always truncated to `max_length` (default 256). This matters for DLBacktrace, which re-traces the FX graph per sequence length.

---

## Low-level Function

For custom datasets, use `get_neuron_importance` directly:

```python
from interpsuite import get_neuron_importance

importance = get_neuron_importance(
    model=model,
    dataset=my_dataset,          # iterable of ({"input_ids": ..., "attention_mask": ...}, label)
    method="LRP",
    task_type="text-classification",
    n_samples=500,
    layer_filter="prunable",
)
```

A custom `target_spec` can be passed to override the default (e.g. a `RefusalMarginTarget` for contrastive refusal attribution). When `None`, generation uses `MaxLogitTarget` (LRP/IG) or `GenerationTarget` (DLBacktrace), and classification uses the predicted class.

---

## Dataset-scale Considerations

For large models, layer-wise tensors can reach hundreds of MB per run. Combine importance scoring with [chunked artifact storage](artifact-storage.md#chunked-layer-wise-storage) and [resumable runs](artifact-storage.md#resumable-dataset-loops) to make full-dataset scoring practical.

---

## Next Steps

- [Artifact Storage](artifact-storage.md): persist and resume large scoring runs
