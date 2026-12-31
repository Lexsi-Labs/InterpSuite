# Configuration

InterpSuite is configured through two objects: the **method config** (a dict passed to each method) and the **target specification** (an explicit object passed to each run). This page lists the most used keys; each method page has the full table.

---

## Method Configuration

Every method takes an optional `config` dict. The keys vary by method.

### LRP

```python
from interpsuite import LRPMethod

method = LRPMethod(config={
    "return_layer_wise": True,   # collect per-layer neuron relevance tensors
    "verbose": True,             # print LXT patching info on first run
})
```

| Key | Type | Default | Description |
|---|---|---|---|
| `return_layer_wise` | bool | `False` | Collect per-layer neuron relevance tensors into `raw.metadata` |
| `verbose` | bool | `False` | Print LXT monkey-patch info on the first run |

### Integrated Gradients

```python
from interpsuite import IntegratedGradients

method = IntegratedGradients(config={
    "n_steps": 50,               # integration steps; higher = more accurate, slower
    "return_layer_wise": True,
})
```

| Key | Type | Default | Description |
|---|---|---|---|
| `n_steps` | int | `50` | Number of interpolation steps along the integration path |
| `return_layer_wise` | bool | `False` | Collect per-layer neuron relevance tensors |

### DLBacktrace

`dl_task` must match the run's `task_type`.

```python
from interpsuite import DLBacktraceMethod

# Classification
method = DLBacktraceMethod(config={"dl_task": "text-classification"})

# Generation
method = DLBacktraceMethod(config={
    "dl_task": "generation",
    "tokenizer": tokenizer,      # required for generation
    "max_new_tokens": 5,
})
```

| Key | Type | Description |
|---|---|---|
| `dl_task` | str | One of `text-classification`, `image-classification`, `generation`. Must match `task_type` |
| `tokenizer` | tokenizer | Required when `dl_task="generation"` |
| `max_new_tokens` | int | Tokens to generate (multi-token generation) |
| `attention_implementation` | str | `"auto"` (default): for a generation run the mask step that `dl-backtrace` mis-executes is neutralised (unpadded inputs), the run is checked against the model's logits, and it is repeated with eager attention if it does not reproduce them. A run that still does not reproduce the model raises a `RuntimeError`; `allow_mismatch: True` returns the scores with a warning instead. `"loaded"`: switches this off and keeps the loaded implementation |

DLBacktrace needs an NVIDIA GPU machine with the CUDA toolkit; it does not run on CPU. Generation runs compare its
logits with the model's (`results["raw"].metadata["first_token_check"]["reproduces_model"]`). See
[DLBacktrace requirements](../methods/dlbacktrace.md#requirements).

### Saliency and Gradient×Input

Lightweight gradient baselines with no config required:

```python
from interpsuite import Saliency, GradientXInput

method = Saliency()
method = GradientXInput()
```

### KernelSHAP, Attention Weights and Value Zeroing

The other three methods are built the same way. Their config keys are on their method pages:
[KernelSHAP](../methods/kernel-shap.md) and [Attention Weights & Value Zeroing](../methods/attention-value-zeroing.md).

```python
from interpsuite import KernelSHAP, AttentionAttribution, ValueZeroingAttribution

method = KernelSHAP()                # perturbation-based Shapley values
method = AttentionAttribution()      # attention weights, registry name AttentionWeights
method = ValueZeroingAttribution()   # occlusion, registry name ValueZeroing
```

---

## Target Specifications

Every `ExplanationRun` requires an explicit target; there are no implicit defaults. Six targets are usable in a run.

| Target | Description | Valid tasks |
|---|---|---|
| `LogitTarget(class_idx)` | Logit of a specific class | text-classification, image-classification, generation |
| `ContrastiveTarget(pos_idx, neg_idx)` | Difference between two class logits | text-classification, image-classification |
| `MaxLogitTarget()` | Max logit at the last token position | generation |
| `GenerationTarget()` | No scalar: explicit marker for DLBacktrace generation | generation |
| `LogProbTarget(position, token_id)` | Log-probability of a token at a position | generation |
| `SpanLossTarget(start_idx, end_idx)` | Mean cross-entropy over a token span. Not usable through `ExplanationRun` in 1.0.0: no method passes it labels | none |
| `RefusalMarginTarget(safe_token_ids, helpful_token_ids)` | Refusal vs. compliance logit margin | generation |

See [Target Specifications](../user-guide/target-specifications.md) for usage of each.

### Resolving targets from config strings

For config-driven pipelines (e.g. YAML), `resolve_target_spec` maps a string key to a target instance:

```python
from interpsuite import resolve_target_spec

target = resolve_target_spec(
    "logit_diff_true_vs_foil",
    task_type="text-classification",
    true_class=1,
    foil_class=0,
)   # → ContrastiveTarget(pos_idx=1, neg_idx=0)
```

Supported keys: `logit_predicted`, `logit_true`, `logit_diff_true_vs_foil` (and aliases).

---

## Generation Configuration

For sequential (multi-token) attribution, pass a `GenerationConfig`:

```python
from interpsuite import GenerationConfig

gen_config = GenerationConfig(max_new_tokens=5)
```

`max_new_tokens` must be a positive integer; values over 50 emit a memory warning, since sequential attribution stores per-step tensors. See [Sequential Attribution](../user-guide/sequential-attribution.md).

---

## Seeds

Pass `seed=` to `ExplanationRun` for reproducible runs. Set `seed=None` to skip seeding (e.g. when you want fresh randomness per call inside a stability check). The seed is applied via `set_seed`, covering Python, NumPy, and PyTorch RNGs.

---

## Next Steps

- [User Guide: Attribution Methods](../user-guide/attribution-methods.md)
- [User Guide: Target Specifications](../user-guide/target-specifications.md)
