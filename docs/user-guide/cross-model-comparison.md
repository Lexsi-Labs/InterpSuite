# Cross-Model Comparison

`ModelSweep` runs one attribution method across several models on the same samples and reduces each model to a `ModelSummary`: per-layer and per-kind importance, a depth profile, and a fixed-length **fingerprint**.

---

## The Fingerprint

The fingerprint is a layer-kind × depth-bucket grid (MLP / Attention / Normalization / … × early / mid / late), L1-normalized. Because its length depends only on the number of layer kinds and depth buckets, not on model depth, models with very different depths produce same-shaped vectors that compare directly by cosine similarity.

For example, BERT (12 layers), LLaMA (32 layers), and VGG (13 conv blocks) all produce vectors of the same shape.

```mermaid
flowchart LR
 BERT[BERT - 12 layers] --> FP1[Fingerprint - kinds x buckets]
 LLaMA[LLaMA - 32 layers] --> FP2[Fingerprint - kinds x buckets]
 VGG[VGG - 13 blocks] --> FP3[Fingerprint - kinds x buckets]
 FP1 --> Cosine[Cosine similarity]
 FP2 --> Cosine
 FP3 --> Cosine
```

---

## Running a Sweep

```python
from interpsuite import ModelSweep, compare_summaries, LogitTarget

sweep = ModelSweep(
    models={"bert": bert_model, "llama": llama_model},
    method_name="LRP",
    target_spec=LogitTarget(class_idx=0),
    task_type="text-classification",
    n_samples=30,
)

summaries  = sweep.run(sample_batches)
comparison = compare_summaries(summaries, metric="cosine")   # pairwise DataFrame
```

`sweep.run` materializes the sample batches once so every model sees identical inputs. For models with different tokenizers, pass a `sample_prep` callable to re-tokenize per model.

---

## ModelSummary

Each model reduces to a `ModelSummary` containing:

- `per_layer_importance`: `{layer_name: float}`
- `fingerprint`: the fixed-length L1-normalized vector
- `fingerprint_labels`: human-readable label per fingerprint cell
- `layer_type_map`, `sparsity_per_layer`, and a depth profile

```python
summary = summaries["bert"]
print(summary.fingerprint.shape)        # same for every model
print(summary.cosine_similarity(summaries["llama"]))
```

---

## Comparison Helpers

```python
from interpsuite import compare_summaries, summaries_to_dataframe, fingerprint_matrix

# Pairwise similarity matrix (cosine / l1 / l2)
comparison = compare_summaries(summaries, metric="cosine")

# Long-format DataFrame: one row per (model, layer)
df = summaries_to_dataframe(summaries)

# Stack all fingerprints into [n_models x n_fingerprint_dims] for clustering / PCA
fp = fingerprint_matrix(summaries)
```

---

## Advanced Sweep Tools

The `interpsuite.sweep.advanced` module (exported at top level) adds:

- `per_head_bundle`: per-head attention analysis across a sweep
- `src_tgt_from_sequential`, `src_tgt_dataframe`: source-to-target matrices from sequential runs
- `class_conditioned_summaries`, `class_fingerprint_matrix`: class-conditioned fingerprints

---

## Next Steps

- [Multi-Method Comparison](multi-method-comparison.md): the `CalibrationRunner` primitive behind the sweep
