#!/usr/bin/env python3
"""
InterpSuite Example: Dataset-wide calibration with CalibrationRunner.

Demonstrates:
  1. Aggregate attribution across a dataset (not just one input)
  2. Use CalibrationRunner with different reduce modes (mean, sum)
  3. Extract per-layer and per-neuron importance rankings
  4. Visualize importance distributions

Run:
    python examples/pruning/16_calibration_dataset_sweep.py
"""
import json

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite import LogitTarget, CalibrationRunner, DataAdapter


def main():
    print("=" * 72)
    print("InterpSuite – Calibration across dataset (LRP, reduce modes)")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"(device: {device})\n")

    # Load model and tokenizer
    model_name = "textattack/bert-base-uncased-SST-2"
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Test dataset (20 diverse sentiments)
    texts = [
        "This movie was fantastic and I loved every minute!",
        "Absolutely terrible, a complete waste of time.",
        "The acting was mediocre but the plot was interesting.",
        "Not bad, though I expected more from this film.",
        "One of the best movies I have seen in years!",
        "Boring, slow, and utterly forgettable.",
        "Great cinematography but weak dialogue.",
        "I laughed, I cried, I was thoroughly entertained.",
        "Disappointing on all fronts.",
        "A masterpiece of storytelling and performance.",
        "Okay movie, nothing special.",
        "Incredibly moving and thought-provoking.",
        "A disaster from start to finish.",
        "Worth watching for the talented cast.",
        "The worst film I have ever sat through.",
        "A charming and delightful experience.",
        "Predictable and uninspired.",
        "Exceeded my expectations by far.",
        "Unwatchable garbage.",
        "A timeless classic that holds up beautifully.",
    ]

    print(f"Dataset: {len(texts)} diverse sentiment examples")
    print()

    # Prepare batch iterator
    batches = DataAdapter.batch_prepare(
        texts, tokenizer, batch_size=4, max_length=128, device=device
    )

    # ================================================================
    # Run CalibrationRunner with reduce="mean"
    # ================================================================
    print("=" * 72)
    print("CalibrationRunner: reduce='mean' (average importance across dataset)")
    print("=" * 72)

    runner = CalibrationRunner(
        method_name="LRP",
        target_spec=LogitTarget(class_idx=1),  # positive class
        task_type="text-classification",
        reduce="mean",
    )

    result_mean = runner.run(model, batches, max_batches=20)
    print(f"  Processed {result_mean.n_samples_seen} samples")
    print(f"  Method: {result_mean.method_name}")
    print(f"  Layers: {len(result_mean.neuron_importance)}")
    print()

    # ================================================================
    # Extract top layers by importance
    # ================================================================
    print("=" * 72)
    print("Top-10 layers by mean neuron importance")
    print("=" * 72)

    layer_importance = {}
    for layer_name, neuron_scores in result_mean.neuron_importance.items():
        layer_importance[layer_name] = neuron_scores.abs().mean().item()

    sorted_layers = sorted(layer_importance.items(), key=lambda x: x[1], reverse=True)
    for i, (layer, importance) in enumerate(sorted_layers[:10], 1):
        print(f"  {i:2d}. {layer:<50s} {importance:.6f}")

    print()

    # ================================================================
    # Per-layer statistics
    # ================================================================
    print("=" * 72)
    print("Per-layer statistics (from result.per_layer_stats)")
    print("=" * 72)

    for i, (layer_name, stats) in enumerate(list(result_mean.per_layer_stats.items())[:5]):
        print(f"\n{layer_name}:")
        for stat_name, stat_value in stats.items():
            if isinstance(stat_value, float):
                print(f"  {stat_name:15s}: {stat_value:.6f}")
            else:
                print(f"  {stat_name:15s}: {stat_value}")

    print(f"\n(Showing stats for first 5 of {len(result_mean.per_layer_stats)} layers)")
    print()

    # ================================================================
    # Repeat with reduce="sum" for comparison
    # ================================================================
    print("=" * 72)
    print("CalibrationRunner: reduce='sum' (accumulated importance)")
    print("=" * 72)

    # Re-prepare batches (iterator is consumed)
    batches_sum = DataAdapter.batch_prepare(
        texts, tokenizer, batch_size=4, max_length=128, device=device
    )

    runner_sum = CalibrationRunner(
        method_name="LRP",
        target_spec=LogitTarget(class_idx=1),
        task_type="text-classification",
        reduce="sum",
    )

    result_sum = runner_sum.run(model, batches_sum, max_batches=20)
    print(f"  Processed {result_sum.n_samples_seen} samples")
    print()

    # ================================================================
    # Comparison: mean vs. sum
    # ================================================================
    print("=" * 72)
    print("Comparison: mean vs. sum (top-5 layers)")
    print("=" * 72)

    layer_importance_sum = {}
    for layer_name, neuron_scores in result_sum.neuron_importance.items():
        layer_importance_sum[layer_name] = neuron_scores.abs().mean().item()

    sorted_sum = sorted(layer_importance_sum.items(), key=lambda x: x[1], reverse=True)

    print(f"{'Layer':<50s} {'Mean':<15s} {'Sum':<15s}")
    print("-" * 80)
    for (layer_mean, val_mean), (layer_sum, val_sum) in zip(sorted_layers[:5], sorted_sum[:5]):
        print(f"{layer_mean:<50s} {val_mean:<15.6f} {val_sum:<15.6f}")

    print()
    print("=" * 72)
    print("Done. Use CalibrationRunner to aggregate attribution across datasets.")
    print("=" * 72)


if __name__ == "__main__":
    main()
