# User Guide Overview

The User Guide covers every capability of InterpSuite. Each page is self-contained.

---

## What InterpSuite Does

InterpSuite runs every attribution with a stated target, a seed and a recorded configuration. It provides:

- **Attribution**: six general-purpose methods (LRP, Integrated Gradients, DLBacktrace, Saliency, Gradient×Input, KernelSHAP) plus two generation-time methods (Attention Weights, Value Zeroing) through one interface
- **Decomposition**: per-neuron, per-layer, and per-head relevance, plus dataset-level importance scoring
- **Comparison**: multi-method agreement and consensus on one model, and cross-model fingerprints across architectures
- **Evaluation**: faithfulness, sanity, and stability checks against any run
- **Storage**: reproducible, resumable, chunked artifact storage

---

## Core Components

### ExplanationRun

The experimental unit. Bundles model, inputs, target, method, and seed; returns `raw`, `canonical`, and `resource_usage`. See [Basic Concepts](../getting-started/basic-concepts.md).

### Attribution Methods

Eight methods sharing the `AttributionMethod` interface: six general-purpose ones (LRP, Integrated Gradients, DLBacktrace, Saliency, Gradient×Input, KernelSHAP) and two generation-time ones (Attention Weights, Value Zeroing). See [Attribution Methods](attribution-methods.md).

### Target Specifications

Explicit targets declaring exactly what each run explains. Six are usable in a run; `SpanLossTarget` is not in 1.0.0. See [Target Specifications](target-specifications.md).

### RawOutput Analysis

Per-neuron and per-layer scores, attention-head decomposition, and sequential layer-wise access. See [Layer-wise Analysis](layer-wise-analysis.md).

### Comparison & Scaling Layer

`InterpQuery`, `MultiMethodBundle`, `consensus`, `ModelSweep`, `CalibrationRunner`, and `MethodRecommender` compose attribution into multi-method and multi-model studies. See [Multi-Method Comparison](multi-method-comparison.md) and [Cross-Model Comparison](cross-model-comparison.md).

### Evaluation System

`run_comprehensive_evaluation` and `display_evaluation_results` run and report sanity, faithfulness, and stability checks. See [Evaluation](evaluation.md).

### Storage System

`ArtifactManager`, `SaveOptions`, and `RunManifest` persist runs reproducibly with chunked layer storage. See [Artifact Storage](artifact-storage.md).

---

## Guide Structure

| Guide | What it covers |
|---|---|
| [Attribution Methods](attribution-methods.md) | The methods, their backends, and configs |
| [Target Specifications](target-specifications.md) | The six targets usable in a run, when to use them, and `SpanLossTarget` |
| [Sequential Attribution](sequential-attribution.md) | Multi-token generation attribution |
| [Layer-wise Analysis](layer-wise-analysis.md) | Per-neuron, per-layer, and per-head decomposition |
| [Neuron Importance Scoring](neuron-importance.md) | Dataset-level importance for pruning/quantization |
| [Evaluation](evaluation.md) | Faithfulness, sanity, and stability checks |
| [Artifact Storage](artifact-storage.md) | Saving, loading, and resuming runs |
| [Multi-Method Comparison](multi-method-comparison.md) | Agreement, disagreement, consensus |
| [Cross-Model Comparison](cross-model-comparison.md) | Fingerprints across architectures |
| [Troubleshooting](troubleshooting.md) | Common issues and fixes |

---

## Common Patterns

### Single attribution

```python
from interpsuite import ExplanationRun, LogitTarget, LRPMethod

run = ExplanationRun(
    model=model, inputs=inputs,
    target_spec=LogitTarget(class_idx=1),
    method=LRPMethod(config={"return_layer_wise": True}),
    task_type="text-classification", seed=42,
)
results = run.execute()
```

### Per-neuron importance for pruning

```python
prunable = results["raw"].get_prunable_neuron_scores(aggregate="mean")
# {layer_name: Tensor[neurons]} — pass directly to a pruning library
```

### Multi-method comparison

```python
from interpsuite import InterpQuery, consensus, LogitTarget

bundle = (InterpQuery(model, inputs)
          .methods(["LRP", "IntegratedGradients"])
          .target(LogitTarget(class_idx=1))
          .task("text-classification")
          .run())
agreement = bundle.agreement(metric="spearman")
```

---

## Next Steps

Start with [Attribution Methods](attribution-methods.md), then explore [Target Specifications](target-specifications.md).
