#!/usr/bin/env python3
"""
InterpSuite Example: GPT-2 generation with the full query layer.

Companion to quickstart/03_generation_gpt2.py — same GPT-2 model, but demonstrates
sequential (multi-token) generation attribution + the src_tgt helpers +
per-head attention analysis on causal LMs.

Shows:
  1. Sequential generation attribution → [src_len, tgt_len] matrix
     (Inseq-style) showing which prompt tokens influenced each generated token.
  2. Token-labeled DataFrame with decoded generated tokens as columns.
  3. Per-head attention importance via per_head_bundle on attention projections.
  4. Cross-step comparison: which prompt tokens stay important across steps?

Run:
    python examples/analysis/11_generation_query_showcase.py
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from interpsuite import (
    InterpQuery,
    ExplanationRun,
    MultiMethodBundle,
    per_head_bundle,
    src_tgt_from_sequential,
    src_tgt_dataframe,
    LogitTarget,
    DataAdapter,
)
from interpsuite.core.target import MaxLogitTarget
from interpsuite.core.methods.gradient import IntegratedGradients
from interpsuite.core.generation import GenerationConfig


def load_gpt2(device: str):
    name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name)
    model.eval().to(device)
    return model, tokenizer, name


def tokenize(tokenizer, text: str, device: str):
    enc = tokenizer(text, return_tensors="pt", padding=False, truncation=True, max_length=32)
    return {k: v.to(device) for k, v in enc.items()}


# -----------------------------------------------------------------------------
# 1. Sequential multi-token attribution -> [src_len, tgt_len] matrix
# -----------------------------------------------------------------------------

def demo_sequential_matrix(model, tokenizer, device: str):
    print("=" * 72)
    print("1. Sequential generation attribution → [src_len, tgt_len] matrix")
    print("=" * 72)

    prompt = "The capital of France is"
    inputs = tokenize(tokenizer, prompt, device)
    src_tokens = DataAdapter.get_tokens(inputs["input_ids"], tokenizer)
    n_new = 4
    print(f"\n  Prompt: {prompt!r}")
    print(f"  Source tokens: {src_tokens}")
    print(f"  Generating {n_new} new tokens with IntegratedGradients attribution...")

    gen_config = GenerationConfig(max_new_tokens=n_new)
    method = IntegratedGradients(config={"n_steps": 20})
    run = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=MaxLogitTarget(),
        method=method,
        task_type="generation",
        tokenizer=tokenizer,
        generation_config=gen_config,
        seed=42,
    )
    result = run.execute()
    raw = result["raw"]

    # Extract [src_len, tgt_len] matrix using the new helper
    matrix = src_tgt_from_sequential(raw)
    print(f"\n  Attribution matrix shape: {tuple(matrix.shape)}  "
          f"(= src_len × n_generated)")

    # Generated tokens (from step_metadata)
    step_meta = raw.metadata.get("step_metadata", [])
    gen_tokens = [s.get("token_text", f"gen_{i}") for i, s in enumerate(step_meta)]
    print(f"  Generated: {' '.join(repr(t) for t in gen_tokens)}")

    # Use src_tgt_dataframe for labeled output
    df = src_tgt_dataframe(raw, src_tokens=src_tokens)
    print(f"\n  Attribution matrix (rows = prompt tokens, cols = generated tokens):")
    print(df.round(3).to_string())

    # Per-prompt-token: summed contribution across all generated tokens
    per_src_total = matrix.abs().sum(dim=1)
    print(f"\n  Total influence per prompt token (summed across {n_new} gen steps):")
    for tok, score in zip(src_tokens, per_src_total.tolist()):
        norm = score / per_src_total.max().item() if per_src_total.max() > 0 else 0
        bar = "█" * int(round(norm * 10)) + "░" * (10 - int(round(norm * 10)))
        print(f"      {tok!r:14s} {score:8.3f} {bar}")

    return raw


# -----------------------------------------------------------------------------
# 2. Per-head attention importance at a single generation step
# -----------------------------------------------------------------------------

def demo_per_head_importance(model, tokenizer, device: str):
    print()
    print("=" * 72)
    print("2. Per-head attention importance (single-step attribution)")
    print("=" * 72)

    prompt = "The quick brown fox jumps over"
    inputs = tokenize(tokenizer, prompt, device)
    print(f"\n  Prompt: {prompt!r}")

    # Single-step: explain next-token prediction, capture FULL tensors so we
    # can split them per-head.
    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["ig"])
         .target(MaxLogitTarget())
         .task("generation", tokenizer=tokenizer)
         .layers(pattern=r"transformer\.h\.\d+\.attn\.c_attn$|transformer\.h\.\d+\.attn\.c_proj$")
         .shape("full", signed=True))
    bundle = q.run(seed=42)
    print(f"\n  Captured attention projections (kept full tensors): "
          f"{len(bundle.neuron_scores_per_method[0])} layers")

    # GPT-2 has 12 heads per layer.
    # Note: c_attn stacks Q, K, V in one 3*hidden tensor; its width (768*3=2304)
    # is divisible by 12, but the per-head interpretation mixes Q/K/V.
    # c_proj (output projection) has clean hidden=768 = 12 * 64 structure.
    # We filter to c_proj for cleaner per-head analysis.
    c_proj_scores = {
        n: t for n, t in bundle.neuron_scores_per_method[0].items()
        if "c_proj" in n
    }
    if not c_proj_scores:
        print("  (No c_proj layers captured — pattern may need updating.)")
        return

    cproj_bundle = MultiMethodBundle(
        raw_outputs=bundle.raw_outputs,
        neuron_scores_per_method=[c_proj_scores],
        method_names=bundle.method_names,
    )
    head_df = per_head_bundle(cproj_bundle, n_heads=12, signed=True)
    print(f"\n  Per-head importance matrix shape: {head_df.shape}  "
          f"(attention layers × 12 heads)")
    print("\n  First 3 layers, all 12 heads:")
    print(head_df.head(3).round(3).to_string())

    # Rank heads globally
    print("\n  Top-5 (layer, head) pairs by absolute importance:")
    abs_scores = head_df.abs().stack().sort_values(ascending=False)
    for (layer, head), val in list(abs_scores.items())[:5]:
        layer_short = layer.split("transformer.h.")[-1]
        print(f"      {layer_short:22s} {head:8s}  {val:.3f}")


# -----------------------------------------------------------------------------
# 3. Which prompt tokens dominate across generation steps?
# -----------------------------------------------------------------------------

def demo_cross_step_consistency(raw):
    print()
    print("=" * 72)
    print("3. Cross-step consistency of prompt-token attribution")
    print("=" * 72)

    matrix = src_tgt_from_sequential(raw)
    src_len, tgt_len = matrix.shape
    print(f"\n  Matrix shape: [{src_len} src tokens × {tgt_len} gen steps]")

    # For each prompt token, look at how its attribution changes across steps
    step_attrs = matrix.abs()  # [src, tgt]
    max_per_src = step_attrs.max(dim=1).values
    step_meta = raw.metadata.get("step_metadata", [])
    gen_tokens = [s.get("token_text", f"gen_{i}") for i, s in enumerate(step_meta)]

    # Which prompt tokens are most consistently important?
    row_means = step_attrs.mean(dim=1)
    row_stds = step_attrs.std(dim=1, unbiased=False)
    # CV (lower = more consistent) but only among tokens with non-trivial mean
    cv = (row_stds / row_means.clamp_min(1e-9))

    print(f"\n  Per-prompt-token consistency (mean / std / CV across {tgt_len} gen steps):")
    print(f"  {'token':14s}  {'mean':>8s} {'std':>8s} {'CV':>8s}")
    for i in range(src_len):
        # Token id at position i
        token_id = raw.values["input_ids"][0, i].item() if isinstance(raw.values, dict) else None
        token_text = f"tok_{i}"
        print(f"    {token_text:12s}  "
              f"{row_means[i].item():8.3f} {row_stds[i].item():8.3f} {cv[i].item():8.3f}")

    print(f"\n  Low-CV tokens are consistently-influential across generation.")
    print(f"  High-CV tokens matter at specific steps only.")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("InterpSuite GPT-2 Generation Query-Layer Showcase")
    print(f"(device: {device})\n")

    model, tokenizer, name = load_gpt2(device)
    print(f"Model: {name}\n")

    raw = demo_sequential_matrix(model, tokenizer, device)
    demo_per_head_importance(model, tokenizer, device)
    demo_cross_step_consistency(raw)

    print()
    print("=" * 72)
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
