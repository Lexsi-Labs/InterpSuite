# LRP (Layer-wise Relevance Propagation)

Layer-wise Relevance Propagation redistributes a model's output back through its layers to the input, aiming to conserve total relevance at each step. InterpSuite implements LRP with more than one backend and selects the one for your architecture automatically.

---

## Overview

LRP scores how much each input feature and each neuron contributed to an output by propagating relevance backward layer by layer, following conservation rules. Unlike raw gradients, it produces signed relevance that is meant to add up to the output and can be read down to the neuron level (how close it comes is recorded on every call; see "Conservation" below).

### Key Features

- **Automatic backend selection**: LXT for transformers, Zennit for CNNs
- **Layer-wise detail**: per-neuron and per-layer relevance for every tracked layer
- **Conservation recorded**: every call reports how far the relevances are from adding up to the output (`conservation_gap`)
- **Signed attribution**: preserves whether a neuron pushes toward or away from the target

---

## Backends

InterpSuite detects the architecture and routes automatically. You do not choose the backend.

| Backend | Architectures | Rules |
|---|---|---|
| **LXT** | BERT, GPT-2, LLaMA, Qwen, Gemma3, ViT (and other transformers) | AttnLRP |
| **Zennit** | VGG, ResNet, EfficientNet, MobileNet (and other CNNs) | LRP composites; see the CNN note below |

LXT applies a monkey-patch to the transformer's modules for each LRP call (set `verbose=True` to see the patching info) and InterpSuite removes it when the call returns, so methods run afterwards (IG, Saliency, Gradient×Input) are not affected. Set `keep_patched=True` to leave it installed (the old behaviour). Zennit attaches composite rules to the CNN.

!!! warning "Not thread-safe"
    Removing the patch restores the original `torch` / `transformers` attributes and re-assigns `__class__` on the model's submodules, and the patch is applied again on every call. Do not run LRP and another method on models of the same `transformers` family in parallel threads of one process. Separate processes are fine.

!!! note "Conservation"
    LXT's LRP is not exactly conservative on models with bias terms and normalization layers: the input relevances do not have to add up to the target logit. Every call records the sum as `raw.metadata["relevance_sum"]` and the relative gap as `raw.metadata["conservation_gap"]` ((sum - logit) / |logit|); the LXT backend also keeps the absolute `conservation_error`. Check the gap before reading LRP scores as a decomposition of the logit: on Llama-3.2-1B the relevances summed to 23-34% of the logit (6 prompts, bfloat16 and float32). The library's tests bound the gap only on tiny random models without bias terms (Llama, Qwen3); for models with biases (GPT-2, BERT) they only check that a finite gap is reported.

**ViT:** LXT's ViT rules are written for torchvision's `VisionTransformer` (full rules). A Hugging Face ViT / DeiT / Swin uses its own attention and GELU classes, so only the LayerNorm rule reaches it; its results are labelled `backend="lxt_partial"`, `lrp_rules="LayerNorm only"`.

!!! warning "BERT: use transformers 4.53 or older"
    LXT patches BERT by swapping in its own copies of BERT's classes; InterpSuite does this on the model you already loaded, for the length of the call. LXT 2.1's copy of BERT's attention matches `transformers` 4.53 and older. With 4.54 or newer, only the LayerNorm rule applies (attention and activation layers keep plain gradients), a `RuntimeWarning` says so, and the result is labelled `backend="lxt_partial"`, `lrp_rules="LayerNorm only (...)"`. Its relevances are far from the logit (on a 12-layer SST-2 BERT they summed to -10 to +14 times the logit, against -0.15 to +1.6 times with all rules on 4.53; check `conservation_gap`), so BERT LRP scores depend on the `transformers` version. For BERT LRP, install `"transformers>=4.52.3,<4.54"`.

**CNNs (Zennit):** two settings decide whether the map is the one LRP defines. Neither is set for you.

- **Input range.** The first layer uses the ZBox rule, which needs the range of the (normalised) input. Pass it with `config={"low": ..., "high": ...}` as tensors shaped like the input, e.g. `low = (0 - mean) / std`, `high = (1 - mean) / std` per channel. The defaults (0 and 1) are only right for unnormalised images. A `RuntimeWarning` is given when the input lies outside the range, and `raw.metadata["zbox_range_covers_input"]` records it.
- **Canonizer.** Zennit needs a canonizer to carry relevance through BatchNorm and skip connections. For a torchvision ResNet pass `config={"canonizers": [zennit.torchvision.ResNetCanonizer()]}`; for a VGG with BatchNorm, `zennit.torchvision.VGGCanonizer()`. Without one, relevance doubles at every skip connection, and a `RuntimeWarning` is given when the model has BatchNorm layers. Zennit ships canonizers for torchvision's VGG and ResNet only; the relevance on MobileNetV2 and EfficientNet-B0 was inflated in the same check, so treat LRP maps on those as unreliable. VGG16 without BatchNorm needs none.

```python
import torch
from zennit.torchvision import ResNetCanonizer

mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
low = ((0 - mean) / std).view(1, 3, 1, 1).expand_as(pixel_values)
high = ((1 - mean) / std).view(1, 3, 1, 1).expand_as(pixel_values)
method = LRPMethod(config={"low": low, "high": high, "canonizers": [ResNetCanonizer()]})
```

On an ImageNet-normalised photo with the defaults, the 50 highest pixels of a ResNet18 map held 20% of it and the relevance summed to 252, where a run that conserves relevance sums to at most 1; with both settings they held 3% and it summed to 0.11.

---

## Usage

```python
from interpsuite import ExplanationRun, LogitTarget, LRPMethod

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),
    method=LRPMethod(config={
        "return_layer_wise": True,
        "verbose": True,
    }),
    task_type="text-classification",
    seed=42,
)
results = run.execute()
```

### Configuration

| Key | Type | Default | Description |
|---|---|---|---|
| `return_layer_wise` | bool | `False` | Collect per-layer neuron relevance tensors |
| `verbose` | bool | `False` | Print LXT patching info on first run |
| `keep_patched` | bool | `False` | Leave LXT's patch installed after the call (old behaviour; affects every gradient method run afterwards in the same process) |

---

## Layer-wise Analysis

With `return_layer_wise=True`, the `RawOutput` exposes the full decomposition:

```python
raw = results["raw"]
raw.print_layer_wise_summary()

neuron_scores = raw.get_neuron_scores(aggregate="mean")
prunable      = raw.get_prunable_neuron_scores(aggregate="mean")
layer_scores  = raw.get_layer_scores(aggregate="sum")
```

See [Layer-wise Analysis](../user-guide/layer-wise-analysis.md) for the full API. LRP stores output activations directly, so its prunable scores come straight from forward hooks (no FX graph traversal needed).

---

## Best Practices

- **Set `return_layer_wise=True`** if you want neuron/layer scores. It is off by default to save memory.
- **Use `verbose=True` on the first run** to confirm the LXT patch applied to the right architecture.
- **For generation**, pair LRP with `MaxLogitTarget()` and `GenerationConfig` for sequential attribution.
- **Rank by magnitude when the target logit is negative.** LRP's relevances are meant to add up to the target value. GPT-2's next-token logits are negative (on all 40 prompts of the check below, between -123 and -46), and LRP's token scores there are mostly negative too: the tokens that matter carry the most negative relevance, and the highest signed scores point at the least important tokens. In a deletion test on GPT-2 (40 prompts), the top 20% of tokens by signed LRP lowered the prediction less than random tokens did, and the top 20% by magnitude lowered it as much as Integrated Gradients. The library's faithfulness curves use magnitude by default (`ranking="abs"`).
- **Check `conservation_gap`** in the metadata before reading relevances as a split of the logit; LXT's LRP does not conserve exactly (see the note above).

---

## Common Issues

### Patching warnings on repeated runs

LXT patches the model's code for each call and InterpSuite removes the patch afterwards. Re-running with the same `LRPMethod` instance reuses the cached backend. The "already patched" warning is benign.

### Transformers version too new

LXT supports `transformers` up to specific versions. Models requiring `transformers>=5` (e.g. Qwen3.5) are not supported by LXT; use Integrated Gradients for those. For BERT, LXT 2.1's attention rules need `transformers<=4.53`; newer versions give `backend="lxt_partial"` (see BERT above).

---

## References

- [LRP-eXplains-Transformers (LXT)](https://github.com/rachtibat/LRP-eXplains-Transformers): AttnLRP rules
- [Zennit](https://github.com/chr5tphr/zennit): LRP for CNNs

---

## Next Steps

- [Integrated Gradients](integrated-gradients.md): a no-patching alternative
- [Layer-wise Analysis](../user-guide/layer-wise-analysis.md): use LRP's decomposition
