# Pruning Integration API

Run an attribution method over a calibration dataset and aggregate per-neuron importance scores for pruning, quantization, or any compression workflow. The output is a plain `{layer_name: Tensor[neurons]}` dict held in memory. Pass it directly to a pruning library.

---

## get_neuron_importance

The low-level callable: LRP, Integrated Gradients or DLBacktrace, on any dataset.

!!! warning "Scores must be one per neuron"
    Scores are accumulated across calibration samples, so every layer must give the same number of scores for
    every sample. If a layer's score size changes between samples (its scores are per token, not per neuron,
    so inputs of different lengths give different sizes), `get_neuron_importance` raises `RuntimeError`. Earlier
    versions skipped such layers without a message. Hugging Face `Conv1D` (GPT-2) is handled; if another layer
    type hits this error with variable-length inputs, pad the inputs to one length (or use `layer_filter="prunable"`,
    which keeps weight-bearing layers only), and please open an issue.

::: interpsuite.pruning_integration.get_neuron_importance

---

## ImportanceScorer

The unified, high-level scorer. Pass the method as a string.

::: interpsuite.pruning_integration.ImportanceScorer
    options:
      show_root_heading: false
      members:
        - __init__
        - run

---

## Method-specific Scorers

Drop-in replaceable subclasses with method-appropriate defaults.

::: interpsuite.pruning_integration.LRPImportanceScorer

::: interpsuite.pruning_integration.IGImportanceScorer

::: interpsuite.pruning_integration.DLBImportanceScorer

---

## Built-in Datasets

| Name | Task | Notes |
|---|---|---|
| `"wikitext-2"` | generation | WikiText-2 train split, shuffled |
| `"c4"` | generation | C4 streamed; truncated to `max_length` (default 256) |
| `"sst2"` | text-classification | SST-2 validation split |

For custom data, pass `batches=` (an iterable of `(inputs_dict, label)` pairs) or call `get_neuron_importance` with your own `dataset` iterable.
