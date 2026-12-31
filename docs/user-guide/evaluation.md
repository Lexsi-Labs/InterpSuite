# Evaluation

An attribution is only worth acting on if it is faithful and reproducible. InterpSuite runs sanity, faithfulness, and stability checks against any result and prints a structured report.

---

## One-call Evaluation

```python
from interpsuite import run_comprehensive_evaluation, display_evaluation_results

eval_config = {
    "sanity_checks": {
        "numeric_validity": True,    # NaN/Inf detection + basic statistics
        "sensitivity":      True,    # non-trivial variance and sparsity check
        "randomization":    False,   # Adebayo model-randomization test (expensive)
    },
    "faithfulness": {
        "deletion_curve":  False,    # remove important features, confidence should drop
        "insertion_curve": False,    # add important features, confidence should rise
        "ranking":   "abs",          # order features by |score| ("abs", default) or signed score ("signed")
        "topk_bins": [0.01, 0.05, 0.10, 0.20, 0.50],   # top-k fractions for comprehensiveness / sufficiency
        "loo_correlation": True,     # leave-one-out Spearman correlation + p-value
        "loo_batch_size":  8,
    },
    "stability": {
        "enabled":   True,
        "num_seeds": 3,
        "base_seed": 42,
    },
}

def method_fn(model, inputs):
    return ExplanationRun(
        model=model, inputs=inputs, target_spec=target_spec,
        method=LRPMethod(config={"verbose": False}),
        task_type="text-classification", seed=None,
    ).execute()["canonical"]

metrics = run_comprehensive_evaluation(
    result=results,
    model=model,
    inputs=inputs,
    task_type="text-classification",
    config=eval_config,
    tokenizer=tokenizer,
    method_fn=method_fn,   # required for stability and randomization checks
)

display_evaluation_results(metrics, "text-classification")
```

`run_comprehensive_evaluation` and `display_evaluation_results` are both importable directly from `interpsuite`.

---

## Metric Categories

| Category | What it checks |
|---|---|
| **Sanity** | Numeric validity (NaN/Inf), sensitivity (non-trivial variance, non-zero), randomization (Adebayo et al.) |
| **Faithfulness** | Deletion curve AUC (lower = better), insertion curve AUC (higher = better), LOO Spearman correlation + p-value |
| **Stability** | Seed stability (Pearson + top-k Jaccard across runs), batch-order stability (optional, detects stateful side effects) |

### Sanity

- **Numeric validity**: checks for NaN/Inf and reports basic statistics (min, max, mean, std).
- **Sensitivity**: checks that the attribution has non-trivial variance and is not all-zeros or constant. Low variance is normal for some vision methods and is reported as info rather than failure.
- **Randomization**: the Adebayo et al. model-randomization test, which randomizes weights and checks whether the attribution changes. Expensive; requires a `method_fn` and model loader.

### Faithfulness

- **Deletion curve**: progressively removes the most important features; a faithful attribution makes confidence drop quickly (lower AUC is better).
- **Insertion curve**: progressively adds the most important features; confidence should rise quickly (higher AUC is better). Vision tasks use adjusted thresholds.
- **Comprehensiveness / sufficiency (top-k)**: the ERASER definitions (DeYoung et al., 2020), returned with the deletion and insertion curves as `comprehensiveness_topk` (confidence drop after removing only the top k% of features; higher is better) and `sufficiency_topk` (confidence lost when keeping only the top k%; lower is better), averaged over `topk_bins`. The keys `comprehensiveness` and `sufficiency` keep their original meaning (100% deleted / 100% inserted), which is the same for every method; use the `_topk` keys to compare methods.
- **LOO correlation**: leave-one-out, which masks each feature and correlates the resulting confidence change against the attribution, via Spearman with a p-value.

### Stability

- **Seed stability**: re-runs the attribution under several seeds and reports Pearson correlation and top-k Jaccard overlap. A result is "stable" when `min_correlation > 0.8` and `min_jaccard > 0.7`.
- **Batch-order stability** (opt-in): checks whether aggregated scores are invariant to input ordering, detecting stateful side effects. Enable with `config["stability"]["batch_order"] = True` and pass `batch_order_inputs` and `batch_order_method_fn`.

---

## Task Applicability

!!! note
    Deletion and insertion curves are not applicable for generation tasks: perturbing input tokens changes the prediction in ways that invalidate the curve. LOO correlation and stability still apply.

---

## Sequential Evaluation

For sequential attribution, `display_evaluation_results` automatically detects the sequential structure and routes to:

- **Per-token sanity checks**: numeric validity, sensitivity, and conservation aggregated across generated tokens
- **Attribution dynamics**: how attribution patterns evolve across generation steps (descriptive, not a quality metric)
- **Per-token stability**: stability of each generated token's attribution across seeds

Deletion/insertion curves are skipped, because perturbing inputs would change the generation trajectory and invalidate the attribution matrix.

---

## Lower-level API

`run_evaluation` (also exported from `interpsuite`) is the lower-level function that `run_comprehensive_evaluation` wraps with cleaner error handling. The individual metric classes (`FaithfulnessMetrics`, `SanityMetrics`, `StabilityMetrics`) are exported too, for building custom panels.

---

## Next Steps

- [Inside the Model](inside-the-model.md): activation patching and logit lens
- [Multi-Method Comparison](multi-method-comparison.md): use `MethodRecommender` to rank methods by these metrics
- [Artifact Storage](artifact-storage.md): store metrics in a `RunManifest`
