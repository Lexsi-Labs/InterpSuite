# Artifact Storage

Every run can be saved with the full record needed to reproduce or audit it later, and reloaded without recomputation, including selective on-demand loading of individual layers.

---

## Saving a Run

```python
from interpsuite import ArtifactManager, SaveOptions, RunManifest

manager = ArtifactManager("./interpsuite_artifacts")

manifest = RunManifest(
    run_id="bert-sst2-lrp-001",
    task_type="text-classification",
    model_name="textattack/bert-base-uncased-SST-2",
    seed=42,
    method_config={"method": "LRP", "return_layer_wise": True},
    target_spec={"type": "LogitTarget", "class_idx": 1},
)

# Writes raw_output.pt + canonical_output.pt + manifest.json
updated_manifest = manager.save_run(
    manifest,
    results["raw"],
    results["canonical"],
    results["resource_usage"],
    save_options=SaveOptions(chunk_layer_wise=True),
)
```

`save_run` returns an updated manifest (the original is never mutated) with artifacts recorded, the input hash auto-computed, and the storage footprint measured.

---

## The RunManifest

`RunManifest` records everything needed to reproduce or audit a run:

- Run ID, model name, seed, task type
- Method config and target spec
- Library versions (`torch`, `transformers`, `lxt`, `dl_backtrace`), auto-populated on construction
- Resource usage (wall time, CPU RAM, GPU VRAM, storage footprint)
- An auto-computed input hash recorded by `ExplanationRun` in `raw.metadata["input_hash"]` from `input_ids` / `pixel_values` (left empty if absent unless set by the caller)

Library versions and the input hash are filled in automatically. You do not need to set them.

---

## Chunked Layer-wise Storage

For long-sequence or many-layer runs, the full `layer_wise_neuron_relevance` dict can be hundreds of MB. `SaveOptions(chunk_layer_wise=True)` saves each layer tensor as a separate `.pt` file under `layers/`, keeping `raw_output.pt` small:

```
bert-sst2-lrp-001/
  raw_output.pt          # small — layer dict stripped out
  canonical_output.pt
  manifest.json
  layers/
    index.json           # layer names, shapes, dtypes
    bert_encoder_layer_0_attention_self_query.pt
    ...
```

The `layers/index.json` records the original names, shapes, and dtypes so the dict can be reconstructed without loading every tensor.

---

## Loading

```python
raw        = manager.load_output("bert-sst2-lrp-001", "raw")
canonical  = manager.load_output("bert-sst2-lrp-001", "canonical")
manifest   = manager.load_manifest("bert-sst2-lrp-001")
```

### On-demand layer loading

Inspect available layers without loading any tensors, then load only what you need:

```python
index      = manager.layer_wise_index("bert-sst2-lrp-001")          # shapes without loading
layer_data = manager.load_layer_wise_chunked("bert-sst2-lrp-001")   # {layer: Tensor} — all

# Or load specific layers only
some = manager.load_layer_wise_chunked(
    "bert-sst2-lrp-001",
    layer_names=["bert.encoder.layer.0.attention.self.query"],
)
```

---

## Resumable Dataset Loops

`run_exists` lets you skip already-computed runs, so a long dataset sweep can resume where it stopped:

```python
for sample_id, sample_inputs in dataset:
    if manager.run_exists(sample_id):
        continue
    result = run.execute()
    manager.save_run(manifest, result["raw"], result["canonical"],
                     result["resource_usage"])
```

---

## SaveOptions

| Option | Default | Effect |
|---|---|---|
| `chunk_layer_wise` | `False` | Store each layer tensor as a separate `.pt` file under `layers/` |
| `attribution_only` | `False` | Also save a lightweight `attribution.pt` for downstream use |
| `save_graph_relevance` | `False` | For DLBacktrace runs, save `graph_relevance.pt` (the full relevance trace) |

---

## Next Steps

- [Neuron Importance Scoring](neuron-importance.md): combine with chunked storage for dataset-scale runs
- [Evaluation](evaluation.md): store metrics in the manifest
