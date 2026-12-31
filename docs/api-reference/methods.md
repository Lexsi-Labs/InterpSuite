# Attribution Methods API

All methods implement the `AttributionMethod` interface: construct with an optional `config` dict, then pass to `ExplanationRun`.


## AttributionMethod

The abstract base class all methods implement.

::: interpsuite.core.methods.base.AttributionMethod
    options:
      show_root_heading: false


## LRPMethod

Multi-backend LRP (LXT for transformers, Zennit for CNNs).

::: interpsuite.core.methods.relevance.LRPMethod
    options:
      show_root_heading: false
      members:
        - __init__
        - explain


## IntegratedGradients

Pure-PyTorch Integrated Gradients.

::: interpsuite.core.methods.gradient.IntegratedGradients
    options:
      show_root_heading: false
      members:
        - __init__
        - explain


## Saliency

Vanilla gradients.

::: interpsuite.core.methods.gradient.Saliency
    options:
      show_root_heading: false


## GradientXInput

Gradient × Input.

::: interpsuite.core.methods.gradient.GradientXInput
    options:
      show_root_heading: false


## KernelSHAP

Perturbation-based Shapley values over input tokens or image patches.

::: interpsuite.core.methods.perturbation.KernelSHAP
    options:
      show_root_heading: false


## AttentionAttribution

Attention-weights attribution, registry name `AttentionWeights`. See
[Attention Weights & Value Zeroing](../methods/attention-value-zeroing.md).

::: interpsuite.core.methods.generation.AttentionAttribution
    options:
      show_root_heading: false


## ValueZeroingAttribution

Occlusion (leave-one-out) attribution, registry name `ValueZeroing`.

::: interpsuite.core.methods.generation.ValueZeroingAttribution
    options:
      show_root_heading: false


## GenerationAttributor

One attribution per generated token, stacked into a `[src_len, tgt_len]` matrix. `GENERATION_METHODS` is the set of
method names it accepts: `"saliency"`, `"input_x_gradient"`, `"integrated_gradients"`, `"attention"` and
`"value_zeroing"`.

::: interpsuite.core.methods.generation.GenerationAttributor
    options:
      show_root_heading: false

::: interpsuite.core.methods.generation.get_attribution_matrix

::: interpsuite.core.methods.generation.inseq_src_tgt


## DLBacktraceMethod

FX graph-based relevance propagation (Lexsi Labs). Imported lazily; `dl-backtrace` requires an NVIDIA GPU with the CUDA toolkit (`interpsuite.dlbacktrace_status()` checks availability).

::: interpsuite.core.methods.relevance.DLBacktraceMethod
    options:
      show_root_heading: false
      members:
        - __init__
        - explain

See the [DLBacktrace](../methods/dlbacktrace.md) method page for causal-mask verification, output-channel pruning resolution, and requirements.


## MethodRegistry

Methods register under canonical names used by `InterpQuery`, `CalibrationRunner`, and `MethodRecommender`:

| Registry name | Aliases |
|---|---|
| `LRP` | `lrp` |
| `IntegratedGradients` | `ig`, `integrated_gradients` |
| `DLBacktrace` | `dlb`, `dlbacktrace` |
| `Saliency` | `saliency` |
| `GradientXInput` | `gradxinput`, `gradient_x_input`, `gradientxinput` |
| `KernelSHAP` | `kernel_shap`, `kernelshap`, `shap` |
| `AttentionWeights` | `attention`, `attn`, `attention_weights` |
| `ValueZeroing` | `value_zeroing`, `vz` |

The `interpsuite` command line has its own, shorter list of names: see [Command Line](../user-guide/command-line.md#method-names).
