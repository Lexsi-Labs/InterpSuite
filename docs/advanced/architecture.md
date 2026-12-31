# Architecture

InterpSuite is organized around a single contract: an `ExplanationRun` returns a `RawOutput` and a `CanonicalOutput`. Every other capability is built on top of it. This page describes the data flow and module layout.


## The Run Pipeline

Every attribution, regardless of method or task, flows through the same run contract:

<figure markdown>
  ![InterpSuite run contract](../assets/fig-run-contract.png)
  <figcaption>Three recurring failure modes in ad-hoc scripts (top) and the unified <code>ExplanationRun</code> contract (bottom).</figcaption>
</figure>

1. **Validate**: the target is checked against the task; for generation with a non-scalar method (DLBacktrace), a `GenerationTarget` is enforced.
2. **Monitor**: a `ResourceMonitor` wraps the method call, recording wall time, peak CPU RAM, and peak GPU VRAM.
3. **Explain**: the method produces a `RawOutput` in its native format.
4. **Audit**: audit metadata is merged in (task type, target type, whether target semantics were applied).
5. **Project**: the `CanonicalProjector` standardizes the raw output into a `CanonicalOutput` for cross-method comparison.


## Why Two Outputs

The split between `RawOutput` and `CanonicalOutput` is the central design decision:

- **`RawOutput`** keeps the method's full native detail: the relevance tensor in its original shape, layer-wise tensors, conservation info. All neuron/layer analysis operates here.
- **`CanonicalOutput`** projects everything into one shared per-feature space (token or pixel), so any two methods can be compared directly.

Because both LRP and IG project into the same canonical space, a disagreement between their canonical outputs is a real methodological difference, not a formatting artifact. The comparison, consensus, and cross-model tooling rely on this:

<figure markdown>
  ![Downstream consumers of RawOutput and CanonicalOutput](../assets/fig-consumers.png)
  <figcaption>Four downstream tool families read the exact same <code>RawOutput</code> and <code>CanonicalOutput</code> pair without method-specific branches.</figcaption>
</figure>


## Layered Architecture & Module Layout

<figure markdown>
  ![Layered architecture of InterpSuite](../assets/fig-architecture.png)
  <figcaption>Six-layer package architecture and cross-cutting registries (modality, layer discovery, and model/data adapters).</figcaption>
</figure>

```
interpsuite/
  core/
    run.py              ExplanationRun — the experimental unit
    target.py           Target specifications
    output.py           RawOutput, CanonicalOutput
    projection.py       CanonicalProjector — raw → canonical
    generation.py       GenerationConfig
    monitor.py          ResourceMonitor
    modality.py         Task / modality registry
    methods/
      base.py           AttributionMethod, MethodRegistry
      gradient.py       Saliency, GradientXInput, IntegratedGradients
      relevance.py      LRPMethod, DLBacktraceMethod
      lrp_backends.py   LXT (transformers) / Zennit (CNN) backend selection
      perturbation.py   KernelSHAP
      generation.py     GenerationAttributor, AttentionAttribution, ValueZeroingAttribution
  evaluation/           Sanity, faithfulness, stability, evaluator
  storage/              ArtifactManager, RunManifest
  query/                InterpQuery, aggregators, reshape
  multi/                MultiMethodBundle, consensus, recommender
  calibration/          CalibrationRunner
  sweep/                ModelSweep, ModelSummary, advanced tools
  scaling/              scalers
  pruning_integration.py  ImportanceScorer, get_neuron_importance
  adapters/             ModelAdapter, DataAdapter
  mechanistic/          activation_patching, logit_lens
  sae/                  SAE, attach_sae, sae_quality
  scripts/              cli.py, the interpsuite command
  utils/                seeding, device, logging, canonical value views
```


## Design Patterns

### Registry Pattern

Methods register under canonical names via `MethodRegistry`, so the orchestration layer (`InterpQuery`, `CalibrationRunner`, `MethodRecommender`) can instantiate them by string:

```python
MethodRegistry.get_method("LRP", config={"return_layer_wise": True})
```

### Strategy Pattern

Every method implements the same `AttributionMethod.explain` interface, so they are interchangeable in `ExplanationRun`. LRP additionally selects between LXT and Zennit backends at run time based on the detected architecture.

### Lazy Imports

`LRPMethod` and `DLBacktraceMethod` are imported lazily from the top-level package. `dl-backtrace` is installed with InterpSuite but runs only on an NVIDIA GPU machine with the CUDA toolkit; `interpsuite.dlbacktrace_status()` says whether it can run, and `DLBacktraceMethod` raises an `ImportError` with the reason when it cannot.

### Capability Flags

Methods declare capabilities (`requires_target_spec`, `requires_gradients`) rather than being string-matched. `ExplanationRun` uses these flags to decide whether to validate the target spec and whether to prepare gradients, which keeps the design extensible to new methods.


## Composition

Everything downstream of a run composes on the shared output contract:

```mermaid
flowchart LR
  Run["ExplanationRun"] --> Raw["RawOutput"]
  Run --> Canon["CanonicalOutput"]
  Raw --> Layer["Layer-wise<br/>analysis"]
  Raw --> Importance["ImportanceScorer /<br/>CalibrationRunner"]
  Canon --> Eval["Evaluation<br/>suite"]
  Raw --> Bundle["MultiMethod<br/>Bundle"]
  Canon --> Bundle
  Bundle --> Consensus["consensus()"]
  Importance --> Sweep["ModelSweep"]
  Run --> Storage["ArtifactManager<br/>+ RunManifest"]
```

No downstream component needs method-specific glue: they all consume `RawOutput` and `CanonicalOutput`.


## Next Steps

- [Basic Concepts](../getting-started/basic-concepts.md): the run contract from a user's view
- [API Reference](../api-reference/overview.md): the full public API
