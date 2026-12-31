#!/usr/bin/env python3
"""
InterpSuite Example: Scaling attribution and round-trip storage.

Demonstrates:
  1. Run IntegratedGradients on multiple sentences (with layer-wise tracking)
  2. Apply different scaling functions (minmax, absolute, percentile)
  3. Save and load using ArtifactManager
  4. Verify round-trip integrity

Run:
    python examples/scale/17_scaling_and_storage.py
"""
import tempfile

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite import (
    ExplanationRun, LogitTarget, IntegratedGradients,
    ArtifactManager, SaveOptions, RunManifest,
    scale, DataAdapter,
)


def main():
    print("=" * 72)
    print("InterpSuite – Scaling and round-trip storage")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"(device: {device})\n")

    # Load model and tokenizer
    model_name = "textattack/bert-base-uncased-SST-2"
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Three test sentences
    texts = [
        "This movie is fantastic and I loved it!",
        "Absolutely terrible, a complete waste of time.",
        "The acting was okay but the plot was interesting.",
    ]

    print(f"Running Saliency on {len(texts)} sentences...")
    print()

    # ================================================================
    # Run IntegratedGradients on each sentence (supports layer_wise)
    # ================================================================
    results = []
    for i, text in enumerate(texts, 1):
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            pred_class = model(**inputs).logits.argmax(dim=-1).item()

        run = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=LogitTarget(class_idx=pred_class),
            method=IntegratedGradients(config={"n_steps": 20, "return_layer_wise": True}),
            task_type="text-classification",
            seed=42,
        )
        result = run.execute()
        results.append({
            "text": text,
            "pred_class": pred_class,
            "run": result,
        })
        print(f"  [{i}] {text[:50]}... → class {pred_class}")

    print()

    # ================================================================
    # Apply scaling functions
    # ================================================================
    print("=" * 72)
    print("Applying scaling functions...")
    print("=" * 72)

    scalers = ["minmax", "absolute", "percentile"]
    scaled_results = {}

    for result_idx, result_dict in enumerate(results):
        raw_output = result_dict["run"]["raw"]
        neuron_scores = raw_output.get_neuron_scores()

        scaled_results[result_idx] = {"original": neuron_scores}

        for scaler_name in scalers:
            try:
                scaled = scale(neuron_scores, fn=scaler_name, mode="per_layer")
                scaled_results[result_idx][scaler_name] = scaled
                print(f"  Result {result_idx}: {scaler_name}")
            except Exception as e:
                print(f"  Result {result_idx}: {scaler_name} — {e}")

    print()

    # ================================================================
    # Storage round-trip: save and load
    # ================================================================
    print("=" * 72)
    print("Round-trip storage (ArtifactManager): save → load → verify")
    print("=" * 72)

    with tempfile.TemporaryDirectory() as tmp_dir:
        storage = ArtifactManager(tmp_dir)

        # Save all results
        saved_ids = []
        for result_idx, result_dict in enumerate(results):
            run_id = f"scaling_example_{result_idx}"
            manifest = RunManifest(
                run_id=run_id,
                task_type="text-classification",
                model_name=model_name,
                method_config={"return_layer_wise": True},
                metrics={},
            )
            save_opts = SaveOptions(attribution_only=True, save_graph_relevance=False)
            storage.save_run(
                manifest,
                result_dict["run"]["raw"],
                result_dict["run"]["canonical"],
                resource_usage=result_dict["run"].get("resource_usage"),
                save_options=save_opts,
            )
            saved_ids.append(run_id)
            print(f"  Saved {run_id}")

        print()

        # Load back and verify
        print("=" * 72)
        print("Loading and verifying...")
        print("=" * 72)

        for run_id in saved_ids:
            loaded_manifest = storage.load_manifest(run_id)
            loaded_canonical = storage.load_output(run_id, output_type="canonical")
            loaded_att = storage.load_attribution(run_id)

            print(f"\n{run_id}:")
            print(f"  Manifest keys: {list(loaded_manifest.__dict__.keys())}")
            print(f"  Canonical shape: {loaded_canonical.values.shape}")
            print(f"  Attribution keys: {list(loaded_att.keys())}")

    print()
    print("=" * 72)
    print("Done. Use scale() and ArtifactManager for reproducible workflows.")
    print("=" * 72)


if __name__ == "__main__":
    main()
