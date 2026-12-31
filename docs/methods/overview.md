# Methods Overview

InterpSuite brings six general-purpose attribution methods under one interface, plus two generation-time methods for decoder models. This section explains how each works and when to use it. For practical usage, see [Attribution Methods](../user-guide/attribution-methods.md) in the User Guide.


## Method Comparison

| Method | Backend | Layer-wise | Target | Best for |
|---|---|:---:|---|---|
| **LRP** | LXT (patches) / Zennit | Yes | Scalar | Signed relevance, layer- and neuron-level analysis |
| **Integrated Gradients** | Pure PyTorch | Yes | Scalar | Architecture-agnostic path-integral attribution |
| **DLBacktrace** | Lexsi Labs FX tracing (GPU) | Yes | Task-level | Graph-aware relevance and output-channel pruning scores |
| **Saliency** | Pure PyTorch | No | Scalar | Fast vanilla-gradient baseline |
| **Gradient×Input** | Pure PyTorch | No | Scalar | Fast input-scaled baseline |
| **KernelSHAP** | Forward passes | No | Scalar | Gradient-free Shapley values; independent reference |

Two further methods were written for text generation and also work on classifiers. They share the same
`ExplanationRun` / `InterpQuery` interface (registry names `AttentionWeights`,
`ValueZeroing`; neither requires gradients; one input at a time; see
[Attention Weights & Value Zeroing](attention-value-zeroing.md)):

| Method | Backend | Target semantics | Best for |
|---|---|---|---|
| **Attention Weights** | Attention capture | Task-level (no scalar) | Source-to-target token attribution for generation. Reads the attention *from* the position the model predicts from: the last real token for generators and GPT-style classifiers, `[CLS]` for BERT-family classifiers (config `query_position`: `"auto"` (default), `"last"`, `"first"` or an index) |
| **Value Zeroing** (occlusion) | Perturbation | Scalar (logit, contrast, max logit, …) | Per-token effect of removing a token: zeroes each token's embedding and records the drop in the target; classifiers and generators. Despite the registry name, this is occlusion, not Value Zeroing as in Mohebbi et al. (2023), which zeroes value vectors inside attention |


## Selecting a Method

### Use LRP when

- You want signed relevance with full layer-wise detail
- You are working with a supported transformer (BERT, GPT-2, LLaMA, Qwen, Gemma3, ViT) or CNN (VGG, ResNet, EfficientNet, MobileNet)
- You need per-neuron scores for pruning or circuit analysis

### Use Integrated Gradients when

- You want a method that works on any architecture with no patching
- You need a principled path-integral attribution
- You can afford `n_steps` forward+backward passes per sample

### Use DLBacktrace when

- You want relevance that respects the model's computation graph structure
- You need output-channel scores for neuron-level pruning (resolved via FX graph)
- You are willing to run in float32
- You have an NVIDIA GPU machine with the CUDA toolkit, and your model is one it reproduces: check
  `raw.metadata["first_token_check"]` for generation and read [its requirements](dlbacktrace.md#requirements)
  (GPT-2, Llama-3.2-1B and Qwen3-0.6B match the model; Gemma 3 cannot be exported)

### Use Saliency / Gradient×Input when

- You want a fast gradient baseline for input attribution
- You do not need layer-wise or per-neuron decomposition

### Use KernelSHAP when

- You want token scores that do not depend on gradients or model patching (exact Shapley values for short inputs)
- You want an independent reference to check other methods against
- You can afford one forward pass per coalition (`2*M + 2048` by default)

To choose automatically by faithfulness, use the [`MethodRecommender`](../user-guide/multi-method-comparison.md#methodrecommender).


## A Shared Output Contract

Regardless of method, every run returns a `RawOutput` (method-native) and a `CanonicalOutput` (standardized projection). This is what lets you compare LRP against IG against DLBacktrace directly: they all project into the same per-feature space. See [Basic Concepts](../getting-started/basic-concepts.md#rawoutput-vs-canonicaloutput).


## Method Pages

- **[LRP](lrp.md)**: Layer-wise Relevance Propagation (LXT / Zennit)
- **[Integrated Gradients](integrated-gradients.md)**: path-integral attribution
- **[DLBacktrace](dlbacktrace.md)**: FX graph-based relevance
- **[Saliency & Gradient×Input](saliency-gradient-input.md)**: gradient baselines
- **[KernelSHAP](kernel-shap.md)**: perturbation-based Shapley values
- **[Attention Weights & Value Zeroing](attention-value-zeroing.md)**: the two generation-time methods, and
  `GenerationAttributor` for per-token attribution of generated text
