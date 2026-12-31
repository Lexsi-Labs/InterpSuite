#!/usr/bin/env python3
"""
InterpSuite Example: Text generation (GPT-2) – prompt token relevance.

Explains which prompt tokens contributed most to the next-token prediction (max logit).
Inspired by LRP-eXplains-Transformers (LLaMA/GPT-2): token heatmaps for generation.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from interpsuite import Saliency, ExplanationRun, DataAdapter
from interpsuite.core.target import MaxLogitTarget

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("InterpSuite – Text generation (GPT-2) – prompt token relevance")
    print("=" * 60)

    model_name = "gpt2"
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    model.to(device)

    prompt = "The capital of France is"
    print(f"\nPrompt: \"{prompt}\"")
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model(**inputs)
    next_logits = out.logits[0, -1, :]
    next_id = next_logits.argmax().item()
    next_token = tokenizer.decode([next_id])
    print(f"Next token (argmax): {next_token!r} (id={next_id})")

    print("\n--- Saliency (relevance for max logit at last position) ---")
    target = MaxLogitTarget()
    method = Saliency(config={})
    run = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target,
        method=method,
        task_type="generation",
        seed=42,
    )
    result = run.execute()
    canonical = result["canonical"]
    rel = canonical.values.detach().cpu().numpy()
    tokens = DataAdapter.get_tokens(inputs["input_ids"], tokenizer)
    rel_abs = abs(rel)
    rel_norm = rel_abs / rel_abs.max() if rel_abs.max() > 0 else rel_abs
    print("Prompt token relevance (normalized):")
    for t, r in zip(tokens, rel_norm):
        bar = "█" * int(round(r * 10)) + "░" * (10 - int(round(r * 10)))
        print(f"  {t!r:20} {r:.3f} {bar}")

    try:
        from interpsuite.core.methods.relevance import LRPMethod
        print("\n--- LRP (generation, max logit target) ---")
        method_lrp = LRPMethod(config={})
        run_lrp = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=target,
            method=method_lrp,
            task_type="generation",
            seed=42,
        )
        result_lrp = run_lrp.execute()
        can_lrp = result_lrp["canonical"]
        rel_lrp = can_lrp.values.detach().cpu().numpy()
        rng = max(abs(rel_lrp.max()), abs(rel_lrp.min()), 1e-8)
        rel_lrp_n = rel_lrp / rng
        print("Prompt token relevance (LRP):")
        for t, r in zip(tokens, rel_lrp_n):
            bar = "█" * int(round((r + 1) / 2 * 10)) + "░" * (10 - int(round((r + 1) / 2 * 10)))
            print(f"  {t!r:20} {r:.3f} {bar}")
    except Exception as e:
        print(f"  (LRP skipped: {e})")

    print("\nDone. Use these scores for heatmaps (e.g. like LXT LLaMA/GPT-2 examples).")

if __name__ == "__main__":
    main()
