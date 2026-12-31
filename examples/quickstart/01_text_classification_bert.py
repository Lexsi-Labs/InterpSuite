#!/usr/bin/env python3
"""
InterpSuite Example: Text classification (BERT) – token-level relevance.

Explains which input tokens contributed most to the predicted class (e.g. sentiment).
Inspired by LRP-eXplains-Transformers: token heatmaps, single backward pass.
"""
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite import (
    LogitTarget,
    Saliency,
    LRPMethod,
    ExplanationRun,
    DataAdapter,
)

def get_bert_model_and_tokenizer(model_name="textattack/bert-base-uncased-SST-2", device="cpu"):
    """Load BERT for sequence classification (SST-2 sentiment)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    model.to(device)
    return model, tokenizer

def run_explanation(model, inputs, method_name="Saliency", device="cpu"):
    """Run one explanation method and return raw + canonical."""
    if method_name == "Saliency":
        method = Saliency(config={})
    else:
        method = LRPMethod(config={})
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs)
    pred_class = logits.logits.argmax(dim=-1).item()
    target = LogitTarget(class_idx=pred_class)
    run = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target,
        method=method,
        task_type="text-classification",
        seed=42,
    )
    result = run.execute()
    return result, pred_class

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("InterpSuite – Text classification (BERT) – token relevance")
    print("=" * 60)

    model_name = "textattack/bert-base-uncased-SST-2"
    print(f"\nLoading {model_name}...")
    model, tokenizer = get_bert_model_and_tokenizer(model_name, device)

    sentence = "I absolutely love this movie and recommend it to everyone."
    print(f"\nInput: \"{sentence}\"")
    inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True, max_length=128)

    # Prediction
    with torch.no_grad():
        logits = model(**{k: v.to(device) for k, v in inputs.items()})
    pred = logits.logits.argmax(dim=-1).item()
    prob = torch.softmax(logits.logits, dim=-1)[0, pred].item()
    label = "positive" if pred == 1 else "negative"
    print(f"Prediction: {label} (class {pred}), confidence: {prob:.4f}")

    # Explain with Saliency (no LXT required)
    print("\n--- Saliency (token-level relevance) ---")
    result, _ = run_explanation(model, inputs, "Saliency", device)
    canonical = result["canonical"]
    rel = canonical.values.detach().cpu().numpy()
    tokens = DataAdapter.get_tokens(inputs["input_ids"], tokenizer)
    # Normalize for display (like LXT heatmap idea)
    rel_abs = abs(rel)
    if rel_abs.max() > 0:
        rel_norm = rel_abs / rel_abs.max()
    else:
        rel_norm = rel_abs
    print("Token relevance (normalized 0–1):")
    for t, r in zip(tokens, rel_norm):
        bar = "█" * int(round(r * 10)) + "░" * (10 - int(round(r * 10)))
        print(f"  {t!r:20} {r:.3f} {bar}")

    # Optional: LRP if lxt installed
    try:
        print("\n--- LRP (token-level relevance) ---")
        result_lrp, _ = run_explanation(model, inputs, "LRP", device)
        can_lrp = result_lrp["canonical"]
        rel_lrp = can_lrp.values.detach().cpu().numpy()
        if rel_lrp.max() > 0 or rel_lrp.min() < 0:
            rng = max(abs(rel_lrp.max()), abs(rel_lrp.min()))
            rel_lrp_n = rel_lrp / rng if rng > 0 else rel_lrp
        else:
            rel_lrp_n = rel_lrp
        print("Token relevance (LRP, normalized):")
        for t, r in zip(tokens, rel_lrp_n):
            bar = "█" * int(round((r + 1) / 2 * 10)) + "░" * (10 - int(round((r + 1) / 2 * 10)))
            print(f"  {t!r:20} {r:.3f} {bar}")
    except Exception as e:
        print(f"  (LRP skipped: {e}. Install lxt for LRP.)")

    print("\nDone. Use these relevance scores for heatmaps (e.g. like LXT pdf_heatmap).")

if __name__ == "__main__":
    main()
