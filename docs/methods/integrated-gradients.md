# Integrated Gradients

Integrated Gradients (Sundararajan et al. 2017) attributes a prediction by integrating gradients along a straight-line path from a baseline to the input. InterpSuite implements it in pure PyTorch, without model patching, and it works on any architecture.

---

## Overview

IG addresses the saturation problem of raw gradients: a feature can be important even where the local gradient is near zero. By averaging gradients along the path from a baseline (an "absence" of signal) to the actual input, IG produces a complete, path-integral attribution.

### Key Features

- **No model patching**: uses standard PyTorch autograd only
- **Any architecture**: transformers, CNNs, anything differentiable
- **Layer-wise support**: per-layer neuron relevance like LRP
- **Principled baseline**: the model's own PAD, EOS or BOS token embedding for text (a zero vector only when it has none), zero tensor for images

---

## How It Works

Per layer, IG computes:

```
contribution = (output - baseline) × avg_gradient_along_path
```

where the path is `n_steps` linear interpolations from baseline to input.

For **images**, the baseline is a zero tensor. For **text**, `baseline="auto"` picks the embedding of one of the model's own special tokens:

- **Generation:** `EOS`, then `PAD`, then `BOS`.
- **Classification and other tasks:** `PAD`, then `EOS`, then `BOS`.
- **Fallback:** a zero vector (with a `RuntimeWarning`) only when the config defines none of those tokens. Models with scaled embeddings (such as Gemma 3, and Gemma 1/2 on `transformers` 5) always use a zero vector; asking them for a token baseline raises a `ValueError`.

IG never falls back to token id `0` (which is `"!"` in GPT-2, Qwen and Llama-3 vocabularies). Every run records the chosen baseline in `results["raw"].metadata["baseline"]` (e.g. `"token_id=0"` on BERT or `"zero_embedding"`) and its source in `metadata["baseline_source"]` (`"pad"`, `"eos"`, `"bos"`, `"explicit"`, or `"zero"`).

### Which output is explained with `MaxLogitTarget`

`MaxLogitTarget()` (and `LogProbTarget` without a `token_id`) means "the model's top output". Along the path from the baseline to the input the top output changes: near the baseline the model predicts something else entirely. IG therefore fixes the target to the prediction on the real input before integrating, so every step explains the same output and the scores can add up to `f(input) − f(baseline)` for it (completeness; but see "Scores do not add up" below for a zero-vector start on Llama, Qwen and Gemma). The chosen output is recorded in `results["raw"].metadata["frozen_token_id"]` (generation) or `["frozen_class_idx"]` (classification). Set `freeze_target=False` to re-pick the top output at every step instead.

---

## Usage

```python
from interpsuite import ExplanationRun, LogitTarget, IntegratedGradients

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),
    method=IntegratedGradients(config={
        "n_steps": 50,
        "return_layer_wise": True,
    }),
    task_type="text-classification",
    seed=42,
)
results = run.execute()
```

### Configuration

| Key | Type | Default | Description |
|---|---|---|---|
| `n_steps` | int | `50` | Number of interpolation steps along the path |
| `return_layer_wise` | bool | `False` | Collect per-layer neuron relevance tensors |
| `baseline` | str or int | `"auto"` | Text only. `"auto"`: for generation the model's EOS token, else PAD, else BOS; for classification PAD, else EOS, else BOS; a zero vector (with a `RuntimeWarning`) when the config has none; `"pad"`, `"eos"`, `"bos"`: that token (error if the model config has none, or if the model has scaled embeddings, e.g. Gemma 3); `"zero"`: a zero vector; or an explicit token id (same Gemma rule) |
| `freeze_target` | bool | `True` | With `MaxLogitTarget` / `LogProbTarget` without `token_id`: explain the prediction on the real input at every step. `False` re-picks the top output per step |

### Which start to use

`baseline="auto"` is the default, and every start can still be chosen. For generation `auto` starts from the EOS token; give it more steps than the default on decoder language models (such as Llama and Qwen):

```python
method = IntegratedGradients(config={"n_steps": 256})   # baseline="auto": EOS for generation
```

Why EOS: in a five-model check (12 prompts each), EOS gave a smaller completeness gap than PAD on all three Llama models at 64 and 256 steps, reaching a median gap of 0.4% on Llama-3.2-3B and 0.8% on Llama-3.1-8B at 256 steps. PAD was roughly as far off as a zero vector (`baseline="pad"` still selects it if needed).

EOS does not guarantee completeness on every model: Llama-3.2-1B stayed near 10%, Qwen3-8B at 43–90%, and Qwen3.5-2B at 21%, while LFM2.5-1.2B (0.2%) and Qwen3.5-9B (3.2%) added up at 256 steps. Always check the sum against `f(input) - f(baseline)`.

- **Gemma 3 and Gemma-4-12B:** leave on `"auto"` (they always start from a zero vector; Gemma 1/2 use a token unless `transformers` 5 is installed).
- **Gemma-4-E2B / E4B:** IG cannot run (the model rejects interpolated `inputs_embeds`).
- **BERT-style classifiers:** `auto` starts from `[PAD]`, as before.

---

## Cost

IG runs `n_steps` forward+backward passes per sample, so it is roughly 50× slower than LRP per sample at the default `n_steps=50`. Guidance:

- `n_steps=20`: fast, good for quick tests
- `n_steps=50`: the default. For decoder language models see [Which start to use](#which-start-to-use) (256 steps)

---

## Generation and Multimodal

IG supports `MaxLogitTarget` and `GenerationConfig` for sequential generation attribution, the same as LRP. For multimodal models (e.g. Gemma3ForConditionalGeneration) whose top-level `forward` does not cleanly accept `inputs_embeds`, IG detects this and routes through the text backbone + lm-head directly.

---

## Best Practices

- **Start with `n_steps=20`** to validate the pipeline, then raise to 50 for final results.
- **Decoder language models:** `baseline="auto"` already starts generation from EOS. Use `n_steps=256` and check the sum (see [Which start to use](#which-start-to-use)).
- **Use IG when LXT cannot patch your model**, e.g. newer transformer versions LXT does not support.
- **Pair with `return_layer_wise=True`** for the same neuron/layer analysis API as LRP.

---

## Common Issues

### Slow runs

This is expected: IG is `n_steps` passes per sample. Lower `n_steps`, or use LRP / Saliency for a faster baseline.

### bfloat16

Run IG in `float32` whenever you rely on its scores. While IG accumulates its path sum in `float32`, each step's gradient is still computed in the model's dtype, so IG is the method most sensitive to `bfloat16`.

In a precision check across nine models (six released in 2026: Qwen3.5-0.8B/2B/4B/9B, LFM2.5-1.2B, Gemma-4-12B; plus OLMo-3-7B, Qwen3-8B, Llama-3.1-8B; 100 WikiText-103 prompts each):

- **Saliency, KernelSHAP, and LRP** (LRP on the three earlier models, where it runs) barely moved (rank correlation ≥ 0.94, same top token on ≥ 87% of prompts). **Gradient×Input** matched them except on Gemma-4-12B (ρ = 0.72, top token changed on 37% of prompts).
- **Integrated Gradients** varied widely (ρ = 0.44–0.99). On Gemma-4-12B, Qwen3-8B, Qwen3.5-2B, and Qwen3.5-4B, ρ fell to 0.80 or lower and the top token flipped on 34–58% of prompts.
- **Faithfulness metrics missed the shift** (comprehensiveness and sufficiency moved by at most 0.038).

If you must run in `bfloat16`, compare IG's summed score against a `float32` run on a few prompts: models where IG's ranking shifted most were also those where the sum shifted most (ρ = −0.93 across the nine models).

<figure markdown>
  ![Float32 vs. bfloat16 precision agreement across 9 models and IG sum-change diagnostic](../assets/fig-precision.png)
  <figcaption><strong>(a)</strong> Token-attribution Spearman ρ between <code>float32</code> and <code>bfloat16</code> across nine models (<code>*</code> marks 2026 releases): Saliency, KernelSHAP, and LRP (on the three models where it runs) stay at ρ ≥ 0.94, while IG drops to ρ ≤ 0.80 on four models. <strong>(b)</strong> Median relative change in IG's summed score tracks IG rank drift (ρ = −0.93).</figcaption>
</figure>

### Scores do not add up (Llama, Qwen, Gemma)

On billion-parameter decoder models, IG from a **zero-vector baseline** does not satisfy completeness (`sum(scores) ≈ f(input) - f(baseline)`).

- **How big the gap is:** across five 1B–12B models (Llama-3.2-1B/3B, Llama-3.1-8B, Qwen3-8B, Gemma-3-12B), the median gap from zero was 28–95% at 16, 64, and 256 steps. On the two Llama models checked in `float32` the gap was as large as in `bfloat16`, and the library's sum matched a standalone reference implementation.
- **Why it happens:** at the zero vector the logit is `0`, but by `alpha = 1e-12` along the path it has already jumped by 2–12 (median 4.9 on Llama-3.2-1B, 6.6 on Llama-3.1-8B). At that scale, RMSNorm's `eps` dominates the root-mean-square and amplifies the residual stream 2–580× per layer until it reaches normal magnitude after layer 8 (Llama-3.2-1B) or layer 9 (Llama-3.1-8B), all before the first point of any uniform step grid. Using a separate fine grid per decade from `1e-12` to `1` closes most of that gap (0.8% on Llama-3.1-8B, 9% on Llama-3.2-1B).
- **How `baseline="auto"` mitigates it:** for generation, `auto` now picks `EOS` before `PAD` and `BOS`, avoiding the zero vector whenever possible. On Llama-3.2-3B, Llama-3.1-8B, LFM2.5-1.2B, and Qwen3.5-9B, `EOS` at 256 steps reaches completeness (median gap 0.2–3.2%). On Qwen3-8B (43–90%), Qwen3.5-2B (21%), and Gemma-4-12B (94–115%, zero-only), a gap remains.

Check `metadata["baseline"]` and verify the sum before interpreting IG scores as an exact decomposition of the logit. Full numbers are in the [release notes](../release-notes.md#known-limitations).

---

## References

- [Axiomatic Attribution for Deep Networks (Sundararajan et al. 2017)](https://arxiv.org/abs/1703.01365)

---

## Next Steps

- [LRP](lrp.md): an alternative with signed relevance and layer-wise detail
- [Layer-wise Analysis](../user-guide/layer-wise-analysis.md): use IG's decomposition
