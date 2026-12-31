# Basic Concepts

This page introduces the core concepts behind InterpSuite. Understanding the **run contract** and the **two output objects** is enough to use every feature in the library.


## The Run Contract

Every attribution in InterpSuite is an `ExplanationRun`: the experimental unit that bundles everything needed for a reproducible, auditable run.

```python
ExplanationRun(
    model,                  # PyTorch nn.Module to explain
    inputs,                 # dict of input tensors (input_ids / pixel_values)
    target_spec,            # explicit target: which scalar to explain
    method,                 # AttributionMethod instance
    task_type,              # text-classification | image-classification | generation
    seed=42,                # seed for reproducibility
    tokenizer=None,         # required for sequential generation
    generation_config=None, # GenerationConfig for multi-token generation
)
```

Calling `.execute()` runs the method under a `ResourceMonitor`, projects the result into canonical form, and returns:

```python
{
    "raw":            RawOutput,        # method-native, immutable
    "canonical":      CanonicalOutput,  # standardized projection
    "resource_usage": dict,             # cost of the explanation pass
}
```

The contract is the same for every method and task. The only things that change between two runs are the model, the target, and the method, which is what makes runs comparable.


## RawOutput vs. CanonicalOutput

InterpSuite returns two representations of every attribution.

### RawOutput: method-native, immutable

`RawOutput` preserves exactly what the method returned, with no modification:

```python
raw = results["raw"]

raw.values               # the native relevance tensor / structure
raw.method_name          # "LRP", "IntegratedGradients", "DLBacktrace", ...
raw.target_scalar_value  # the scalar that was explained (None for DLBacktrace)
raw.metadata             # layer-wise tensors, conservation info, audit signals
```

It is a frozen dataclass, so you cannot mutate it. All the layer-wise analysis methods (`get_neuron_scores`, `get_layer_scores`, `print_layer_wise_summary`, …) live on `RawOutput` because they operate on the method's native detail. See [Layer-wise Analysis](../user-guide/layer-wise-analysis.md).

### CanonicalOutput: standardized, cross-comparable

`CanonicalOutput` is the projection of the raw output into one shared feature space:

```python
canonical = results["canonical"]

canonical.values            # one score per feature (token / pixel)
canonical.feature_space     # "token" or "pixel"
canonical.provenance        # projection rule and default view
canonical.to_numpy()        # numpy array (classification / image)
canonical.view("signed")    # evidence for minus evidence against
canonical.view("magnitude") # total importance, regardless of sign
```

The projection rule depends on the modality:

- **Text**: `(batch, seq, dim)` becomes `(seq,)` by a sum over the embedding dimension
- **Image**: `(batch, C, H, W)` becomes `(H, W)` by a sum/abs-sum over channels

#### Signed and magnitude views

A score can mean two different things. For three features with scores `[+0.3, −0.1, +0.2]`, the **signed** total
`+0.4` is the evidence *for* the prediction; the **magnitude** total `0.6` is how much the features matter, for or
against. `values` (the default view) is chosen per method, so it is not the same kind of number for
every method:

| Method | `values` on text | `values` on images |
|---|---|---|
| Saliency | magnitude | magnitude |
| Gradient × Input, Integrated Gradients | **signed** | **magnitude** (abs-sum over channels) |
| LRP, KernelSHAP | signed | signed |
| DLBacktrace | signed | signed (channels kept: `(C, H, W)`) |

So for token and pixel outputs every method except DLBacktrace also provides both views explicitly: `canonical.view("signed")` and
`canonical.view("magnitude")` (also `canonical.signed_values` / `canonical.magnitude_values`).
`canonical.provenance["default_view"]` says which one `values` is. Saliency and attention weights have no signed view
(Saliency measures sensitivity, attention weights are never negative); asking for it raises a `ValueError` that says
why. DLBacktrace has neither view; use its `values` directly.
The evaluation helpers in `interpsuite.utils.canonical_values` take the same `view=` argument.

Because every method projects into the same space, shapes always match. To compare methods, compare them in the same
view (`view="signed"` for methods that have a sign, `view="magnitude"` otherwise). Comparing the default `values` of
IG on images (a magnitude) with LRP on images (signed) mixes two different quantities, and part of their disagreement
then comes from that choice rather than from the methods.


## Explicit Targets

InterpSuite has no implicit default target. Every run must declare exactly what scalar it explains: a relevance map is meaningless unless you know *what* the model was asked to explain.

```python
from interpsuite import LogitTarget, ContrastiveTarget, MaxLogitTarget

LogitTarget(class_idx=1)                 # logit of class 1
ContrastiveTarget(pos_idx=1, neg_idx=0)  # logit difference between two classes
MaxLogitTarget()                         # max logit at last position (generation)
```

A run is therefore a statement about a specific quantity, such as "the relevance of these tokens to the class-1 logit", rather than the vague "we explained the prediction." See [Target Specifications](../user-guide/target-specifications.md) for all seven targets.


## Methods

All attribution methods implement the same `AttributionMethod` interface: construct with an optional `config` dict, then pass to `ExplanationRun`.

| Method | Import | Patches the model? |
|---|---|---|
| LRP | `LRPMethod` | Yes: LXT monkey-patch (transformers) |
| Integrated Gradients | `IntegratedGradients` | No |
| DLBacktrace | `DLBacktraceMethod` | No: re-traces the FX graph per call (GPU only) |
| Saliency | `Saliency` | No |
| Gradient×Input | `GradientXInput` | No |
| KernelSHAP | `KernelSHAP` | No |
| Attention Weights | `AttentionAttribution` | No |
| Value Zeroing (occlusion) | `ValueZeroingAttribution` | No |

`LRPMethod` and `DLBacktraceMethod` are imported lazily. `dl-backtrace` is installed with InterpSuite but runs only on an NVIDIA GPU machine with the CUDA toolkit; `interpsuite.dlbacktrace_status()` says whether it can run. See [DLBacktrace requirements](../methods/dlbacktrace.md#requirements). Switching methods is a one-line change to the `method=` argument. See [Methods: Overview](../methods/overview.md).


## Task Types

InterpSuite recognizes three canonical task types, with aliases normalized internally:

| Canonical | Accepted aliases |
|---|---|
| `text-classification` | `text_classification` |
| `image-classification` | `image_classification` |
| `generation` | `causal_lm`, `causal-lm`, `text_generation`, `text-generation` |

The task type determines the canonical feature space and which targets are valid.


## Reproducibility & Provenance

Every run can be seeded and saved with the full record needed to reproduce it. A [`RunManifest`](../user-guide/artifact-storage.md) records the run ID, model name, seed, method config, target spec, library versions (`torch`, `transformers`, `lxt`, `dl_backtrace`), resource usage, and an auto-computed input hash. The [`ArtifactManager`](../user-guide/artifact-storage.md) persists raw and canonical outputs and supports chunked, on-demand loading of individual layer tensors.


## Next Steps

- [Configuration](configuration.md): Method configs and target specs in detail
- [User Guide: Overview](../user-guide/overview.md): Tour of every capability
- [Quick Start](quickstart.md): Run your first attribution
