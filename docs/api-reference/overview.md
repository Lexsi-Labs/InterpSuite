# API Reference Overview

Most of the API is importable from the top-level `interpsuite` package; the mechanistic tools and the SAE helpers are in `interpsuite.mechanistic` and `interpsuite.sae`. This section documents the public API.

```python
import interpsuite
print(interpsuite.__version__)   # 1.0.0
```

---

## Core

The run contract and its outputs:

```python
from interpsuite import (
    ExplanationRun,      # the experimental unit
    RawOutput,           # method-native output
    CanonicalOutput,     # standardized projection
    GenerationConfig,    # sequential generation config
)
```

Targets:

```python
from interpsuite import (
    LogitTarget, ContrastiveTarget, MaxLogitTarget, GenerationTarget,
    LogProbTarget, SpanLossTarget, RefusalMarginTarget, resolve_target_spec,
)
```

See [Core API](core.md).

---

## Attribution Methods

```python
from interpsuite import (
    LRPMethod, IntegratedGradients, DLBacktraceMethod,
    Saliency, GradientXInput, KernelSHAP,
    AttentionAttribution, ValueZeroingAttribution,
    GenerationAttributor, AttributionMethod,
)
```

`LRPMethod` and `DLBacktraceMethod` are imported lazily. `dl-backtrace` is installed with InterpSuite but runs only on an NVIDIA GPU machine with the CUDA toolkit; `interpsuite.dlbacktrace_status()` says whether it can run. See [Attribution Methods](methods.md).

---

## Evaluation

```python
from interpsuite import (
    run_comprehensive_evaluation, display_evaluation_results,
    display_sequential_evaluation_results, run_evaluation,
    FaithfulnessMetrics, SanityMetrics, StabilityMetrics,
    compare_canonical_attributions, compare_token_attributions,
)
```

See [Evaluation API](evaluation.md).

---

## Storage

```python
from interpsuite import ArtifactManager, SaveOptions, RunManifest
```

See [Storage API](storage.md).

---

## Query & Comparison

```python
from interpsuite import (
    InterpQuery, MultiMethodBundle, consensus,
    MethodRecommender, MethodRanking,
    CalibrationRunner, CalibrationResult,
    ModelSweep, ModelSummary, build_summary,
    compare_summaries, summaries_to_dataframe, fingerprint_matrix,
    scale, topk, threshold, percentile_filter, rank,
    reduce_layer_tensor, reduce_layer_tensors, split_by_heads, per_head_scores,
)
```

See [Query & Comparison API](query-and-comparison.md).

---

## Pruning Integration

```python
from interpsuite import (
    get_neuron_importance, ImportanceScorer,
    LRPImportanceScorer, IGImportanceScorer, DLBImportanceScorer,
)
```

See [Pruning Integration API](pruning.md).

---

## Mechanistic Tools

```python
from interpsuite.mechanistic import activation_patching, logit_difference, target_metric, logit_lens
```

See [Mechanistic Tools API](mechanistic.md).

---

## Sparse Autoencoders

```python
from interpsuite.sae import SAE, attach_sae, sae_quality
```

See [Sparse Autoencoder API](sae.md).

---

## Adapters

```python
from interpsuite import ModelAdapter, DataAdapter
```

`ModelAdapter` provides model preparation helpers (e.g. embedding-layer resolution, model/architecture hashing). `DataAdapter` provides input-batch helpers.

---

## Quick Reference

```python
from interpsuite import ExplanationRun, LogitTarget, LRPMethod

run = ExplanationRun(
    model=model, inputs=inputs,
    target_spec=LogitTarget(class_idx=1),
    method=LRPMethod(config={"return_layer_wise": True}),
    task_type="text-classification", seed=42,
)
results = run.execute()
raw, canonical, usage = results["raw"], results["canonical"], results["resource_usage"]
```
