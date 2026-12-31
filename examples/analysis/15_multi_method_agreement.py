#!/usr/bin/env python3
"""
InterpSuite Example: Multi-method agreement analysis.

Demonstrates:
  1. Run multiple attribution methods on the same input
  2. Build a MultiMethodBundle for cross-method alignment
  3. Compute agreement metrics (Spearman, Jaccard)
  4. Identify disagreement zones (controversial layers)

Run:
    python examples/analysis/15_multi_method_agreement.py
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite import (
    ExplanationRun, LogitTarget, Saliency, IntegratedGradients, LRPMethod,
    GradientXInput, MultiMethodBundle,
)


def main():
    print("=" * 72)
    print("InterpSuite – Multi-method agreement (Saliency, IG, LRP, Gradient×Input)")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"(device: {device})\n")

    # Load model and tokenizer
    model_name = "textattack/bert-base-uncased-SST-2"
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Test sentence
    text = "This movie is absolutely fantastic and I loved every minute of it!"
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Get prediction
    with torch.no_grad():
        pred_class = model(**inputs).logits.argmax(dim=-1).item()

    print(f"Text: {text!r}")
    print(f"Predicted class: {pred_class} (positive)\n")

    # ================================================================
    # Run 4 methods with return_layer_wise=True
    # ================================================================
    print("=" * 72)
    print("Running 4 attribution methods (with layer-wise tracking)...")
    print("=" * 72)

    # Note: Saliency and GradientXInput don't support layer_wise_neuron_relevance
    # Use only methods that emit per-neuron scores: IntegratedGradients, LRP
    methods = {
        "IntegratedGradients": IntegratedGradients(config={"n_steps": 20, "return_layer_wise": True}),
        "LRP": LRPMethod(config={"return_layer_wise": True}),
    }

    raw_outputs = []
    method_names = []

    for method_name, method in methods.items():
        run = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=LogitTarget(class_idx=pred_class),
            method=method,
            task_type="text-classification",
            seed=42,
        )
        result = run.execute()
        raw_outputs.append(result["raw"])
        method_names.append(method_name)
        print(f"  {method_name}")

    print()

    # ================================================================
    # Build MultiMethodBundle
    # ================================================================
    print("=" * 72)
    print("Building MultiMethodBundle...")
    print("=" * 72)

    neuron_scores_per_method = [raw.get_neuron_scores() for raw in raw_outputs]
    layer_type_map = raw_outputs[0].metadata.get("layer_type_map", {})

    bundle = MultiMethodBundle(
        raw_outputs=raw_outputs,
        neuron_scores_per_method=neuron_scores_per_method,
        method_names=method_names,
        layer_type_map=layer_type_map,
    )

    print(f"Bundle constructed:")
    print(f"  Methods: {bundle.method_names}")
    print(f"  Common layers: {len(bundle.common_layers())}")
    print()

    # ================================================================
    # Agreement metrics
    # ================================================================
    print("=" * 72)
    print("Method-pair agreement (Spearman rank correlation per layer)")
    print("=" * 72)

    agreement_df = bundle.agreement(metric="spearman", per="layer")
    print(agreement_df.to_string())
    print()

    # ================================================================
    # Disagreement zones
    # ================================================================
    print("=" * 72)
    print("Disagreement zones (mean correlation < 0.5)")
    print("=" * 72)

    disagreement_layers = bundle.disagreement_zones(threshold=0.5, metric="spearman")
    if disagreement_layers:
        print(f"Layers with low cross-method agreement:")
        for layer in disagreement_layers:
            print(f"  {layer}")
    else:
        print("No disagreement zones found (all methods highly correlated).")

    print()

    # ================================================================
    # Summary: per-layer DataFrame
    # ================================================================
    print("=" * 72)
    print("Per-layer importance (aggregated across methods)")
    print("=" * 72)

    layer_df = bundle.to_dataframe(layer_only=True)
    print(layer_df.head(20).to_string())
    print(f"\n(Showing first 20 of {len(layer_df)} rows)")

    print("\n" + "=" * 72)
    print("Done. Use agreement() and disagreement_zones() to identify consensus/conflict.")
    print("=" * 72)


if __name__ == "__main__":
    main()
