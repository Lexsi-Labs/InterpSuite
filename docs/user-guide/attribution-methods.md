# Attribution Methods

All methods share one interface: construct with an optional `config` dict, then pass to `ExplanationRun`. Switching methods is a one-line change.

For the theory and internals of each method, see the [Methods](../methods/overview.md) section. This page is the practical usage guide.

---

## LRP (Layer-wise Relevance Propagation)

InterpSuite automatically selects the LRP backend based on model architecture:

- **LXT** for transformer architectures (BERT, GPT-2, LLaMA, Qwen, Gemma3, ViT), using AttnLRP rules.
- **Zennit** for CNN architectures (VGG, ResNet, EfficientNet, MobileNet).

You do not choose the backend: `LRPMethod` detects the architecture and routes accordingly.

```python
from interpsuite import LRPMethod

method = LRPMethod(config={
    "return_layer_wise": True,   # collect per-layer neuron relevance tensors
    "verbose": True,             # print LXT patching info on first run
})
```


[Full LRP details](../methods/lrp.md)

---

## Integrated Gradients

A pure-PyTorch implementation. No model patching is required: it works on any architecture using standard autograd.

```python
from interpsuite import IntegratedGradients

method = IntegratedGradients(config={
    "n_steps": 50,               # integration steps; higher is more accurate but slower
    "return_layer_wise": True,
})
```

IG runs `n_steps` forward+backward passes per sample (default 50), so it is roughly 50× slower than LRP per sample. For text, `baseline="auto"` picks the model's `EOS`, `PAD`, then `BOS` token embedding for generation (`PAD`, `EOS`, then `BOS` for classification), falling back to a zero vector only when none exist; for images, the baseline is a zero tensor.

[Full IG details](../methods/integrated-gradients.md)

---

## DLBacktrace

FX graph tracing-based relevance propagation. `dl_task` must match `task_type`.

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

DLBacktrace does not explain a scalar target. It explains task-level behavior via the FX graph. It re-traces the model graph on each call, requires float32, and stores relevance for the data inputs of each node. Output-channel scores for pruning are resolved via FX graph child BFS (see [`get_output_neuron_scores`](layer-wise-analysis.md#dlbacktrace-output-neuron-scores)).

It needs an NVIDIA GPU machine with the CUDA toolkit and does not run on CPU. For generation, every run compares DLBacktrace's logits with the model's (`raw.metadata["first_token_check"]`); Gemma 3 cannot be exported.

[Full DLBacktrace details and what is known about its results](../methods/dlbacktrace.md#requirements)

---

## Saliency and Gradient×Input

Lightweight gradient baselines that follow the same interface:

```python
from interpsuite import Saliency, GradientXInput

method = Saliency()         # vanilla gradients
method = GradientXInput()   # gradient × input, summed over the embedding dim for text
```

!!! note "No layer-wise data"
    Saliency and Gradient×Input do not produce `layer_wise_neuron_relevance`. They are excluded from per-neuron alignment, consensus, and `CalibrationRunner`, but can still be run through `ExplanationRun` for input attributions and evaluated through the full evaluation pipeline.

[Full Saliency / Grad×Input details](../methods/saliency-gradient-input.md)

---

## KernelSHAP

Gradient-free Shapley values: it removes groups of tokens (or image patches) and fits their effect on the target,
using forward passes only. The scores add up to target(everything) − target(all features removed), and they are
exact Shapley values when every subset of features fits the sample budget.

```python
from interpsuite import KernelSHAP

method = KernelSHAP()                                   # n_samples="auto", tokens removed via PAD + attention mask
method = KernelSHAP(config={"patch_size": 16})          # images: 16 x 16 pixel patches (default)
```

!!! note "Cost"
    One forward pass per subset of features, so it is much slower than the gradient methods. It gives input
    scores only (no layer-wise data, no per-neuron scores).

[Full KernelSHAP details](../methods/kernel-shap.md)

---

## Choosing a Method

| If you want… | Use |
|---|---|
| Signed relevance with layer-wise detail | **LRP** |
| A method that works on any architecture with no patching | **Integrated Gradients** |
| Graph-structured relevance and output-channel pruning scores | **DLBacktrace** |
| A fast gradient baseline for input attribution | **Saliency** or **Gradient×Input** |
| A gradient-free reference that needs only forward passes | **KernelSHAP** |

To pick automatically based on faithfulness metrics, use the [`MethodRecommender`](multi-method-comparison.md#methodrecommender).

---

## Next Steps

- [Target Specifications](target-specifications.md): declare what each run explains
- [Methods: Overview](../methods/overview.md): how each method works internally
