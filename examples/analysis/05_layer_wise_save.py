#!/usr/bin/env python3
"""
InterpSuite Example: Layer-wise relevance, filtered save, and chunked storage.

Demonstrates:
- LRP with return_layer_wise=True: per-layer relevance (model path names)
- layer_wise_layers: save only requested layers
- ArtifactManager: save_run, load_output(raw), load_manifest
- SaveOptions(chunk_layer_wise=True): save each layer as its own .pt file
  so raw_output.pt stays small for large models / long sequences
- load_layer_wise_chunked(): load individual layers on demand
- layer_wise_index(): inspect available layers without loading tensors
"""
import sys
import os
import tempfile


import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite import (
    ExplanationRun,
    LogitTarget,
    LRPMethod,
    ArtifactManager,
    SaveOptions,
    RunManifest,
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("InterpSuite – Layer-wise relevance and filtered save")
    print("=" * 60)

    model_name = "textattack/bert-base-uncased-SST-2"
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    model.to(device)

    inputs = tokenizer(
        "This movie is great.",
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=32,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        pred_class = model(**inputs).logits.argmax(dim=-1).item()

    # ------------------------------------------------------------------ full layer-wise run
    print("\n--- LRP with return_layer_wise=True (all layers) ---")
    method = LRPMethod(config={"return_layer_wise": True})
    run = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=LogitTarget(class_idx=pred_class),
        method=method,
        task_type="text-classification",
        seed=42,
    )
    result = run.execute()
    raw = result["raw"]
    layers = raw.list_layers()
    print(f"  Layer names (first 3): {layers[:3]}")
    print(f"  Total layers: {len(layers)}")
    if layers:
        r0 = raw.get_layer_relevance(layers[0])
        print(f"  Shape of first layer relevance: {r0.shape}")

    # ------------------------------------------------------------------ filtered run (2 layers)
    print("\n--- Filtered layer-wise (layer_wise_layers, first 2) ---")
    method_filtered = LRPMethod(
        config={
            "return_layer_wise": True,
            "layer_wise_layers": layers[:2] if len(layers) >= 2 else layers,
        }
    )
    run_f = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=LogitTarget(class_idx=pred_class),
        method=method_filtered,
        task_type="text-classification",
        seed=42,
    )
    result_f = run_f.execute()
    raw_f = result_f["raw"]
    layers_f = raw_f.list_layers()
    print(f"  Filtered layer names: {layers_f}")

    # Save and load — standard save
    print("\n--- Standard save and load (raw_output.pt contains all layer data) ---")
    with tempfile.TemporaryDirectory() as tmp:
        storage = ArtifactManager(tmp)
        manifest = RunManifest(
            run_id="layerwise_example",
            task_type="text-classification",
            model_name=model_name,
            method_config={"return_layer_wise": True, "layer_wise_layers": layers_f},
        )
        storage.save_run(
            manifest,
            raw_f,
            result_f["canonical"],
            resource_usage=result_f.get("resource_usage"),
        )
        loaded = storage.load_output("layerwise_example", output_type="raw")
        loaded_layers = loaded.list_layers()
        print(f"  Loaded layers: {loaded_layers}")
        assert loaded_layers == layers_f, "Round-trip layer names must match"
        print("  Round-trip verified")

    # ------------------------------------------------------------------ chunked save + load
    # Files are saved to a real path so you can inspect them in Colab's file browser:
    #   /content/interpsuite_artifacts/layerwise_chunked/
    #     raw_output.pt, canonical_output.pt, manifest.json
    #     layers/index.json, layers/bert_embeddings_LayerNorm.pt, ...
    ARTIFACTS_DIR = os.path.join(os.getcwd(), "interpsuite_artifacts")
    print(f"\n--- Chunked save (SaveOptions(chunk_layer_wise=True)) ---")
    print(f"  Saving to: {os.path.abspath(ARTIFACTS_DIR)}")
    storage_chunked = ArtifactManager(ARTIFACTS_DIR)

    manifest_chunked = RunManifest(
        run_id="layerwise_chunked",
        task_type="text-classification",
        model_name=model_name,
        method_config={"return_layer_wise": True},
    )
    # raw has layer_wise_neuron_relevance for all layers — this is what gets chunked
    storage_chunked.save_run(
        manifest_chunked,
        raw,
        result["canonical"],
        resource_usage=result.get("resource_usage"),
        save_options=SaveOptions(chunk_layer_wise=True),
    )

    # Inspect the index without loading any tensors
    idx = storage_chunked.layer_wise_index("layerwise_chunked")
    print(f"  Layers in index: {len(idx)}")
    first_layer_name = list(idx.keys())[0]
    print(f"  First layer: {first_layer_name}")
    print(f"  Shape: {idx[first_layer_name]['shape']}")
    print(f"  Dtype: {idx[first_layer_name]['dtype']}")

    # Load only the first two layers on demand — no need to load everything
    first_two = list(idx.keys())[:2]
    partial = storage_chunked.load_layer_wise_chunked("layerwise_chunked", layer_names=first_two)
    assert len(partial) == len(first_two)
    for name, tensor in partial.items():
        assert isinstance(tensor, torch.Tensor)
        print(f"  Loaded '{name}': shape={tuple(tensor.shape)}")

    # raw_output.pt is small — layer_wise_neuron_relevance was stripped from it
    raw_loaded = storage_chunked.load_output("layerwise_chunked", output_type="raw")
    assert raw_loaded.metadata.get("layer_wise_chunked") is True, \
        "metadata must record that chunked storage was used"
    assert "layer_wise_neuron_relevance" not in raw_loaded.metadata, \
        "layer_wise_neuron_relevance must be absent from raw_output.pt when chunked"
    print(f"  raw_output.pt metadata['layer_wise_chunked']: "
          f"{raw_loaded.metadata.get('layer_wise_chunked')}")
    print(f"  'layer_wise_neuron_relevance' in raw_output.pt: "
          f"{'layer_wise_neuron_relevance' in raw_loaded.metadata}")
    print("  Chunked storage verified")

    print("\nDone.")
    print("Use SaveOptions(chunk_layer_wise=True) for large models or long sequences.")
    print("Use layer_wise_index() to inspect, load_layer_wise_chunked() to load selectively.")


if __name__ == "__main__":
    main()
