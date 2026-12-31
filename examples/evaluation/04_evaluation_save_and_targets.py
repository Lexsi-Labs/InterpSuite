#!/usr/bin/env python3
"""
InterpSuite Example: Evaluation metrics, save options, and target spec resolution.

Demonstrates:
- resolve_target_spec: logit_predicted, logit_diff_true_vs_foil from config strings
- run_evaluation: sanity (numeric_validity, sensitivity) and faithfulness (deletion_curve)
- ArtifactManager: save_run with SaveOptions(attribution_only=True), load_manifest, load_attribution
"""
import tempfile

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite import (
    ExplanationRun,
    Saliency,
    ArtifactManager,
    SaveOptions,
    RunManifest,
    run_evaluation,
    resolve_target_spec,
    LogitTarget,
)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("InterpSuite – Evaluation, save options, target spec")
    print("=" * 60)

    model_name = "textattack/bert-base-uncased-SST-2"
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    model.to(device)

    sentence = "This movie is great."
    inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        pred_class = model(**inputs).logits.argmax(dim=-1).item()

    # 1) Target spec resolution (from config strings)
    print("\n--- Target spec resolution ---")
    t1 = resolve_target_spec("logit_predicted", "text-classification", pred_class=pred_class)
    print(f"  logit_predicted -> {type(t1).__name__}(class_idx={t1.class_idx})")
    t2 = resolve_target_spec(
        "logit_diff_true_vs_foil", "text-classification", pred_class=pred_class
    )
    print(f"  logit_diff_true_vs_foil -> {type(t2).__name__} (binary foil)")

    # 2) Run explanation
    print("\n--- Saliency run ---")
    target_spec = LogitTarget(class_idx=pred_class)
    run = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target_spec,
        method=Saliency(config={}),
        task_type="text-classification",
        seed=42,
    )
    result = run.execute()
    print(f"  Canonical shape: {result['canonical'].values.shape}")
    print(f"  Resource: {result.get('resource_usage', {})}")

    # 3) Run evaluation (sanity + faithfulness)
    print("\n--- Evaluation metrics ---")
    evaluation_config = {
        "sanity_checks": {
            "numeric_validity": True,
            "sensitivity": True,
            "deletion_curve": True,
            "insertion_curve": False,
            "randomization": False,
        },
        "faithfulness": {"deletion_steps": 5, "insertion_steps": 5},
    }
    metrics = run_evaluation(
        result, model, inputs, "text-classification", evaluation_config, tokenizer=tokenizer
    )
    result["metrics"] = metrics
    if metrics.get("sanity", {}).get("numeric_validity"):
        nv = metrics["sanity"]["numeric_validity"]
        print(f"  numeric_validity: all_valid={nv.get('all_valid')}, has_nan={nv.get('has_nan')}")
    if metrics.get("faithfulness", {}).get("deletion_curve"):
        dc = metrics["faithfulness"]["deletion_curve"]
        print(f"  deletion_curve: auc={dc.get('auc', 0):.4f}")

    # 4) Save with attribution_only and load back
    print("\n--- Save options (attribution_only) ---")
    with tempfile.TemporaryDirectory() as tmp:
        storage = ArtifactManager(tmp)
        manifest = RunManifest(
            run_id="example-eval-save",
            task_type="text-classification",
            model_name=model_name,
            method_config={},
            metrics=result.get("metrics", {}),
        )
        save_opts = SaveOptions(attribution_only=True, save_graph_relevance=False)
        storage.save_run(
            manifest,
            result["raw"],
            result["canonical"],
            resource_usage=result.get("resource_usage"),
            save_options=save_opts,
        )
        loaded_manifest = storage.load_manifest("example-eval-save")
        assert "sanity" in loaded_manifest.metrics
        # faithfulness is optional (may not complete in time)
        has_faithfulness = "faithfulness" in loaded_manifest.metrics
        att = storage.load_attribution("example-eval-save")
        print(f"  Saved run_id={loaded_manifest.run_id}, metrics keys={list(loaded_manifest.metrics.keys())}")
        print(f"  load_attribution: keys={list(att.keys())}")

    print("\nDone. Use CLI with evaluation in config for same metrics in manifest.")

if __name__ == "__main__":
    main()
