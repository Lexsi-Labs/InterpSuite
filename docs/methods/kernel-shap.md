# KernelSHAP

KernelSHAP (Lundberg & Lee, NeurIPS 2017) scores each input feature (a token, or a patch of an image) by its **Shapley value**: the feature's average contribution to the target over every order in which the features could be added. It only runs the model forward, on copies of the input with some features removed. It takes no gradients and does not patch the model, so the activation, multiplication and normalisation steps that gradient methods must handle with special rules do not affect it. That makes it a useful independent reference for the other methods.

---

## Usage

**Text**

```python
from interpsuite import ExplanationRun, LogitTarget, KernelSHAP

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),
    method=KernelSHAP(),
    task_type="text-classification",
    tokenizer=tokenizer,   # used to keep special tokens fixed and to find the pad / mask token
    seed=42,
)
out = run.execute()
scores = out["canonical"].values           # one signed score per token
out["raw"].metadata["exact"]               # True if every coalition was evaluated
```

For generation, use `MaxLogitTarget()` (or `LogProbTarget`). The predicted token is fixed from the unperturbed input, so every coalition is scored on the same output token (`metadata["frozen_token_id"]`).

**Images**

```python
run = ExplanationRun(
    model=model,                                  # forward(pixel_values) -> logits
    inputs={"pixel_values": pixel_values},        # (1, C, H, W), already normalised
    target_spec=LogitTarget(class_idx=pred_class),
    method=KernelSHAP(config={"patch_size": 16}), # 196 patches on a 224 x 224 image
    task_type="image-classification",
)
out = run.execute()
heatmap = out["canonical"].values                 # (H, W), signed
out["raw"].metadata["segment_values"]             # one Shapley value per patch
```

To use your own segments (for example superpixels), pass an `(H, W)` integer map: `KernelSHAP().explain(model, inputs, target, segments=seg)` or `KernelSHAP(config={"segments": seg})`. Pixels with a negative id are never removed and get score 0.

---

## How it works

1. **Features**
    - Text: the input tokens. Special tokens (`[CLS]`, `[SEP]`, BOS, chat markers) and padding are kept fixed and get score 0.
    - Images: image segments, by default a grid of square patches (`patch_size`, 16 pixels: the patches ViT-B/16 sees). Single pixels would be far too many features (50,176 on a 224 x 224 image).
2. A **coalition** is a subset of features that are kept. The others are removed:
    - Text: by default with the pad token and `attention_mask = 0`, which is exactly how the library's deletion/insertion metrics remove a token.
    - Images: by default the removed patches are set to 0 in the model's input space. After a standard image processor that is the normalisation mean colour, which is also what the library's image deletion/insertion metrics use. `image_fill="blur"` uses a blurred copy of the image instead.
3. The model is run on many coalitions, batched. A linear model of the target is fitted with Shapley-kernel weights, under the constraint that the scores add up to `target(everything) - target(all features removed)`.
4. If all `2**M - 2` coalitions fit in the budget, they are all evaluated and the result is the **exact** Shapley value. This covers inputs of up to 11 features with the default budget. Otherwise coalitions are sampled from the Shapley kernel, each together with its complement.
5. For images, each pixel gets its segment's value divided by the segment's pixel count, so the heatmap adds up the same way as the segment values.

---

## Configuration

| Key | Default | Meaning |
|---|---|---|
| `n_samples` | `"auto"` | Coalition budget; `"auto"` = `2*M + 2048` (as in the `shap` library). |
| `batch_size` | `32` | Coalitions per forward pass. |
| `seed` | `0` | Sampling seed. |
| `absent` (text) | `"remove"` | How a token is removed: `"remove"` (pad id + attention mask 0), `"mask"` (the tokenizer's mask or unk token, attention kept), or an explicit token id. |
| `keep_special_tokens` (text) | `True` | Keep special tokens fixed (score 0). |
| `patch_size` (images) | `16` | Grid patch size in pixels, an int or `(height, width)`. Edge patches may be smaller. |
| `segments` (images) | `None` | Your own `(H, W)` integer segment map; overrides `patch_size`. |
| `image_fill` (images) | `"zero"` | What a removed segment is filled with: `"zero"`, `"blur"`, `"mean"` (the image's mean colour) or a number. |
| `blur_sigma` (images) | `8` | Gaussian blur width in pixels for `image_fill="blur"`. |

`RawOutput.metadata` records `n_features`, `n_coalitions`, `exact`, `base_value`, `full_value` and `efficiency_gap`; for text also `absent` and `fixed_positions`; for images also `segments`, `image_fill`, `segment_values` and `segment_sizes`.

---

## Limitations

- **Cost**: one forward pass per coalition, so it is much slower than the gradient methods. With the default budget a 224 x 224 image with 196 patches takes 2,442 forward passes (2 x 196 + 2,048 sampled coalitions, plus the full and empty inputs), so expect it to take on the order of 2,000 times as long as one forward pass, divided by `batch_size`.
- **Resolution (images)**: the map is only as fine as the segments (16 x 16 pixels by default).
- No per-neuron scores, and no inputs with both text and image (multimodal). Sequential attribution with `GenerationConfig` works, at one full KernelSHAP run per generated token.
- **Removal defines the answer**: a Shapley value explains the model *relative to how features are removed*. With the default removal it matches the deletion metric's removal, which also means deletion-based metrics are measuring the same kind of change KernelSHAP was fitted to. Keep this in mind when comparing it with other methods on those metrics (for images, compare with `image_fill="blur"`).
