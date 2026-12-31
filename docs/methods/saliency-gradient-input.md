# Saliency & Gradient×Input

Two lightweight gradient baselines that follow the same `ExplanationRun` interface as every other method. They are fast, require no configuration, and work on any differentiable model, but they do not produce layer-wise neuron data.

---

## Saliency

Saliency (vanilla gradients) attributes a prediction by the gradient of the target scalar with respect to the input:

```python
from interpsuite import ExplanationRun, LogitTarget, Saliency

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),
    method=Saliency(),
    task_type="text-classification",
    seed=42,
)
canonical = run.execute()["canonical"]
```

For text, the gradient is taken at the embedding layer (via a backward hook); for images (leaf inputs), it is taken directly on the pixels.

---

## Gradient×Input

Gradient×Input scales the gradient by the input itself, which sharpens attributions and satisfies a basic completeness intuition:

```python
from interpsuite import GradientXInput

method = GradientXInput()
```

For text, the per-token relevance is `(embedding × gradient)` summed over the embedding dimension, which gives one score per token. For images, it is the elementwise product of pixels and their gradients.

---

## When to Use

| Use a gradient baseline when… |
|---|
| You want a fast input-attribution sanity check |
| You are comparing a principled method (LRP/IG) against a simple baseline |
| You do not need per-neuron or per-layer decomposition |

Use these methods when you want a quick, dependency-free attribution and the saturation/conservation properties of IG and LRP are not required.

---

## Limitations

!!! note "No layer-wise data"
    Saliency and Gradient×Input do not populate `layer_wise_neuron_relevance`. Consequently they:

    - are excluded from `MultiMethodBundle` alignment, `consensus`, and `CalibrationRunner`
    - cannot be used with `ImportanceScorer`
    - still produce valid input attributions through `ExplanationRun`
    - can still be evaluated through the full [evaluation pipeline](../user-guide/evaluation.md) (sanity, faithfulness, stability)

If you need neuron-level analysis, use LRP, Integrated Gradients, or DLBacktrace instead.

---

## Comparison

| Feature | Saliency | Gradient×Input | LRP / IG |
|---|---|---|---|
| Speed | Fastest | Fast | Slower |
| Model patching | No | No | LRP: yes |
| Layer-wise data | No | No | Yes |
| Handles gradient saturation | No | Partially | IG: yes |

---

## Next Steps

- [Integrated Gradients](integrated-gradients.md): a principled upgrade from these baselines
- [Multi-Method Comparison](../user-guide/multi-method-comparison.md): compare baselines against LRP/IG attributions
