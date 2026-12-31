# Supported Models

This page lists what each method does on each model family. Every LRP result says which rules were applied, in
`results["raw"].metadata["backend"]` and `metadata["lrp_rules"]`, so you can always check a run against this page.


## Support Matrix

| Architecture | LRP (`backend`) | IG | Saliency / Grad×In / SHAP | DLBacktrace |
|---|---|:---:|:---:|:---:|
| **BERT** | `lxt` (`<=4.53`); <span class="is-part">`lxt_partial`</span> (`4.54+`) | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-part">runs</span> ¹ |
| **RoBERTa, DistilBERT, DeBERTa, ELECTRA, ALBERT** | <span class="is-part">`lxt_partial`</span> (LayerNorm) | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-part">runs</span> ¹ |
| **GPT-2** | `lxt` | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> ² |
| **GPT-Neo, GPT-NeoX, OPT** | <span class="is-part">`lxt_partial`</span> (LayerNorm) | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | – |
| **LLaMA** | `lxt` | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> (1B–3B; 8B needs more than 49 GB)² |
| **Mistral** | `lxt` (LLaMA rules) | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | – |
| **Mixtral** (MoE) | <span class="is-part">`lxt_partial`</span> (norm + attention; experts use plain gradients) | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | – |
| **Falcon** | <span class="is-part">`lxt_partial`</span> (LayerNorm) | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | – |
| **Qwen2, Qwen2.5, Qwen3** | `lxt` | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> (0.6B–1.7B)² |
| **Qwen-MoE** | <span class="is-part">`generic_input_x_grad`</span> | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | – |
| **Qwen3.5** (2026, `transformers` 5) | <span class="is-no">✗</span> ⁴ | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-no">✗</span> ⁴ |
| **LFM2.5** (2026, `transformers` 5) | <span class="is-no">✗</span> ⁴ | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-no">✗</span> ⁴ |
| **Gemma 4** (2026, `transformers` 5) | <span class="is-no">✗</span> ⁴ | <span class="is-part">12B only</span> ⁴ | <span class="is-ok">✓</span> | <span class="is-no">✗</span> ⁴ |
| **Gemma 3** | `lxt` | <span class="is-ok">✓</span> (zero start) | <span class="is-ok">✓</span> | <span class="is-no">✗</span> |
| **Gemma 1, Gemma 2** | <span class="is-part">`generic_input_x_grad`</span> | <span class="is-ok">✓</span> (zero start on `transformers>=5`) | <span class="is-ok">✓</span> | – |
| **Phi-1, Phi-2** | <span class="is-part">`lxt_partial`</span> (LayerNorm) | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | – |
| **Phi-3, Phi-4** | `lxt` if the installed LXT has Phi-3 rules, else <span class="is-part">`generic_input_x_grad`</span> | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-no">✗</span> (Phi-4-mini) |
| **ViT (torchvision)** | `lxt` | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> ³ |
| **ViT, DeiT, Swin (HF)** | <span class="is-part">`lxt_partial`</span> (LayerNorm) | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | – |
| **VGG, ResNet, EfficientNet, MobileNet** | `zennit` | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> ³ |
| **Anything else** | <span class="is-part">`generic_input_x_grad`</span> | <span class="is-ok">✓</span> | <span class="is-ok">✓</span> | – |

What the LRP labels mean:

- **`lxt`**: LXT's full AttnLRP rules (attention, normalisation, activations) for this family.
- **`lxt_partial`**: LXT has rules for only some of this family's layers, listed in `metadata["lrp_rules"]` (for
  example `"LayerNorm only"`). The other layers pass plain gradients, so the scores are between LRP and
  Gradient×Input. A `RuntimeWarning` says so.
- **`generic_input_x_grad`**: LXT has no rules for this model; the result is plain Gradient×Input, labelled as such.
- **`zennit`**: Zennit's LRP composite for CNNs. A normalised image needs its input range, and a model with
  BatchNorm or skip connections needs a canonizer; neither is set for you ([LRP](methods/lrp.md#backends)).

Integrated Gradients, Saliency and Gradient×Input need only autograd, so they work on any differentiable model,
including torchvision models and plain `nn.Sequential` networks. KernelSHAP needs only forward passes. A "–" in the
DLBacktrace column means the family has not been checked with DLBacktrace.

The DLBacktrace column was re-checked on 29 December 2026 with the pinned versions on a GPU
([details](methods/dlbacktrace.md#requirements)):

1. On DistilBERT, BERT and RoBERTa classifiers `dl-backtrace` returns zero relevance for the tokens; InterpSuite
   recovers token scores from an internal node. In a deletion test they were clearly above random only on BERT.
2. `dl-backtrace` 0.1.13 wipes the causal mask of the default fused attention on a GPU. InterpSuite prevents
   that for inputs without padding and checks every generation run against the model. On GPT-2, Llama-3.2-1B and
   Qwen3-0.6B, and on Llama-3.2-3B and Qwen3-1.7B, the result then matches the model exactly. An 8B model
   does not fit a 48 GB card: on 30 December 2026 Qwen3-8B loaded in float32 (30.5 GB) and DLBacktrace ran out
   of memory at 46.9 GB, with an error that says so. Sizes between these, and an 8B model on a
   larger card, were not run. With padding it differs:
   read `raw.metadata["first_token_check"]`.
3. Run on 29 December 2026 on torchvision VGG16, ResNet18, EfficientNet-B0, MobileNetV2 and ViT-B/16: DLBacktrace
   returned a full, non-zero relevance map on each.
4. Models released in 2026 require `transformers>=5`, with which LXT 2.1 and `dl-backtrace` 0.1.13 cannot be
   imported; see [Models released in 2026](#models-released-in-2026-transformers-5) below.


## Mixture-of-Experts (MoE)

Mixtral is routed: LLaMA's RMSNorm and attention rules are applied to Mixtral's own classes, and the result is
labelled `lxt_partial` with `lrp_rules = "RMSNorm and attention only"`, because LXT has no rule for the
mixture-of-experts block. Qwen-MoE gets the labelled `generic_input_x_grad` fallback. Two caveats apply to every MoE
model:

- **Per-neuron importance is hard to read.** In an MoE layer a per-token router sends each token through a small
  subset of expert FFNs. `ImportanceScorer` aggregates a neuron's relevance over a dataset as if every token passed
  through the same weights, so a low score mixes up "unimportant neuron" and "rarely chosen expert".
- **No method attributes through the router.** LRP and the gradient methods follow the dense computation path, not the
  discrete top-`k` expert choice. DLBacktrace ships an experimental MoE path (`dl_backtrace.moe_pytorch_backtrace`),
  reachable with `DLBacktraceMethod(config={"is_moe": True})`; it has not been checked against the metric suite.


## Backend Routing for LRP

InterpSuite picks the LRP backend from the model's classes:

- **LXT** for transformers. Rules are applied only to classes the model is actually built from: patching another
  family's module would change nothing in the model and give plain Gradient×Input under a full-LRP label.
- **Zennit** for CNNs (VGG, ResNet, EfficientNet, MobileNet).

You never select the backend by hand; check `metadata["backend"]` and `metadata["lrp_rules"]` instead.


## Notes and Caveats

- **BERT LRP needs `transformers<=4.53`.** LXT 2.1's BERT rules were written for 4.53 and older; with 4.54 or newer
  only the LayerNorm rule applies (`lxt_partial`). The `bert-lrp` extra pins the right version. See [LRP](methods/lrp.md).
- **Newer transformer versions.** LXT supports `transformers` only up to specific versions. Models that need
  `transformers>=5` (e.g. Qwen3.5) are not LXT-compatible; use Integrated Gradients for those.
- **Gemma and Integrated Gradients.** Models whose embedding layer scales its output (Gemma 3, and Gemma 1 and 2 on
  `transformers>=5`) always start IG from a zero vector; asking them for a token start raises a `ValueError`. See
  [Integrated Gradients](methods/integrated-gradients.md#which-start-to-use).
- **Gemma 3 and Phi-4 + DLBacktrace** are not supported: `dl-backtrace` cannot export the model ("All export
  strategies failed", checked on Gemma-3-1B and Phi-4-mini). The run stops with an error that says so. Use LRP or
  IG for these models.
- **DLBacktrace with padded inputs** is not protected against the lost causal mask (note 2 above); the run stops with an error when its logits differ from the model's. Use one prompt per run, without padding.
- **DLBacktrace requires float32**: bfloat16 breaks FX tracing. `ImportanceScorer` casts automatically; cast by hand
  for direct runs.
- **IG in `bfloat16`**: IG scores can shift sharply between `float32` and `bfloat16` (e.g. Gemma-4-12B, Qwen3-8B, Qwen3.5-2B/4B: ρ ≤ 0.80, top token flips on 34–58% of prompts); Saliency, KernelSHAP, and LRP (where it runs) barely move. Run IG in `float32` when its scores will be used (see [Integrated Gradients](methods/integrated-gradients.md#bfloat16)).

### Models released in 2026 (`transformers` 5)

Checked on 31 December 2026 with `transformers` 5.27.1 installed over the pins (one GPU, float32; Qwen3.5-0.8B and 4B, LFM2.5-1.2B, Gemma-4-E4B):

- LXT 2.1 cannot be imported (its BERT module imports a function `transformers` 5 removed), so `LRPMethod` raises an `ImportError` on every model.
- `dl-backtrace` 0.1.13 cannot be imported either (`transformers.generation.beam_search` is gone).
- Saliency, Gradient×Input, KernelSHAP, Integrated Gradients, ValueZeroing, and `GenerationAttributor` run on Qwen3.5 and LFM2.5. Attention weights need `attn_implementation="eager"`; the error says so.
- Gemma 4 E2B and E4B rebuild their per-layer embeddings from `input_ids` and reject `inputs_embeds` that differ from the embedding table, so Integrated Gradients and ValueZeroing stop with that model's `RuntimeError`; Saliency, Gradient×Input, KernelSHAP, and attention weights run.
- Gemma-4-12B runs Integrated Gradients from a zero vector only (scaled embeddings), and its scores did not add up (median gap about 100% at 16, 64, and 256 steps).
- Load these models with `USE_HUB_KERNELS=NO` so `transformers` 5 does not download compiled kernels.
- Nemotron Dory2.0 cannot be loaded by any released `transformers`.


## Adding a Model

For most Hugging Face transformers and torchvision CNNs no special handling is needed: the LRP router picks the
rules (or the labelled fallback), and IG, Saliency, Gradient×Input and KernelSHAP work through standard autograd or
forward passes. For models with non-standard embedding access, make sure the model exposes `get_input_embeddings()`
so the gradient methods can find the embedding layer.
