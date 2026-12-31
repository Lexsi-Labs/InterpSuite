# Quick Start

This guide runs your first attribution end-to-end and explains what comes out.

---

## Text Classification (BERT)

```python
from interpsuite import ExplanationRun, LogitTarget, LRPMethod
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model     = AutoModelForSequenceClassification.from_pretrained(
                "textattack/bert-base-uncased-SST-2").eval()
tokenizer = AutoTokenizer.from_pretrained("textattack/bert-base-uncased-SST-2")
inputs    = tokenizer("This movie is great!", return_tensors="pt",
                      padding=True, truncation=True)

# An explicit target: explain the predicted class logit
with torch.no_grad():
    pred_class = model(**inputs).logits.argmax(dim=-1).item()

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),
    method=LRPMethod(config={"return_layer_wise": True}),
    task_type="text-classification",
    seed=42,
)

results = run.execute()
```

### What `execute()` returns

`run.execute()` returns a dict with exactly three keys:

```python
raw       = results["raw"]            # RawOutput — method-native, immutable
canonical = results["canonical"]      # CanonicalOutput — standardized projection
usage     = results["resource_usage"] # dict — wall time, RAM, VRAM, throughput

print(f"Method:        {raw.method_name}")
print(f"Target scalar: {raw.target_scalar_value:.4f}")
print(f"Attribution:   {canonical.values.shape}  [{canonical.feature_space}]")
print(f"Duration:      {usage['duration_sec']:.3f}s")
print(f"Peak GPU VRAM: {usage['peak_gpu_vram_gb']:.2f} GB")

# one line per token with its score
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
for token, score in zip(tokens, canonical.values.tolist()):
    print(f"{token:10s} {score:+.3f}")
```

The token lines it prints (CPU, pinned versions):

```text
[CLS]      +0.222
this       +0.376
movie      +0.323
is         +0.476
great      +1.860
!          +0.610
[SEP]      -2.014
```

- **`raw`** preserves exactly what the method returned: the LRP relevance tensor in its native shape, plus all metadata (layer-wise tensors, conservation info, target scalar).
- **`canonical`** is the standardized projection: one attribution score per input feature (per token for text, per pixel for images), so any two methods can be compared directly.
- **`resource_usage`** records the cost of the explanation pass. See [`ResourceMonitor`](../api-reference/core.md#resourcemonitor) for all fields.

---

## Image Classification (VGG)

The only change is the model, inputs, method, and `task_type`. The contract is identical.

```python
from interpsuite import ExplanationRun, LogitTarget, LRPMethod
from torchvision import models
import torch

model  = models.vgg16(weights="IMAGENET1K_V1").eval()
inputs = {"pixel_values": torch.randn(1, 3, 224, 224)}  # a preprocessed image

with torch.no_grad():
    pred_class = model(inputs["pixel_values"]).argmax(dim=-1).item()

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),
    method=LRPMethod(config={"return_layer_wise": True}),  # auto-selects Zennit for CNNs
    task_type="image-classification",
    seed=42,
)

canonical = run.execute()["canonical"]
print(canonical.values.shape)        # [H, W] pixel relevance map
print(canonical.feature_space)       # "pixel"
```

InterpSuite automatically selects the **Zennit** LRP backend for CNNs and **LXT** for transformers. You do not choose the backend.

---

## Switching Methods is One Line

Every method shares the same interface. To compare LRP against Integrated Gradients, change only the `method=` argument:

```python
from interpsuite import IntegratedGradients

run = ExplanationRun(
    model=model, inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),
    method=IntegratedGradients(config={"n_steps": 50, "return_layer_wise": True}),
    task_type="text-classification", seed=42,
)
```

---

## Batched Inputs

`batch_execute()` is a static method that processes batched inputs one sample at a time (so it also works with methods that do not support true batching):

```python
results_list = ExplanationRun.batch_execute(
    model=model, inputs=batched_inputs, target_spec=target_spec,
    method=method, task_type="text-classification",
)
# results_list[i] has the same {"raw", "canonical", "resource_usage"} keys
```

The seed is incremented per sample for reproducible per-sample diversity.

---

## Next Steps

- [Basic Concepts](basic-concepts.md): Understand the run contract and output objects
- [User Guide: Attribution Methods](../user-guide/attribution-methods.md): All methods
- [User Guide: Target Specifications](../user-guide/target-specifications.md): Every way to say what you explain
