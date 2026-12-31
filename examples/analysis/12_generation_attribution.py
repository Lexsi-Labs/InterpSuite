#!/usr/bin/env python3
"""
InterpSuite Example: native sequence-generation attribution.

Implements what Inseq provided — [src_len, tgt_len] src→tgt attribution matrix
for generation — using only torch + InterpSuite primitives.  No external
interpretability libraries.

Demonstrates:
  1. GenerationAttributor with Integrated Gradients → per-step prompt attribution
  2. GenerationAttributor with Saliency            → quick approximation
  3. GenerationAttributor with "attention"         → attention-weights attribution
  4. GenerationAttributor with "value_zeroing"     → perturbation-based attribution
  5. Cross-method comparison on the same prompt

Run:
    python examples/analysis/12_generation_attribution.py
"""
import os
import sys
if os.path.isdir('/usr/local/cuda'):
    os.environ.setdefault('CUDA_HOME', '/usr/local/cuda')

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from interpsuite import (
    GenerationAttributor,
    get_attribution_matrix,
    src_tgt_dataframe,
    GENERATION_METHODS,
)


MODEL_NAME = "distilgpt2"
PROMPT = "The capital of France is"
MAX_NEW = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HF_TOKEN = None  # Replace with your token: HF_TOKEN = 'hf_...'
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME,token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # eager attention: method="attention" needs the model to return its attention weights
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, token=HF_TOKEN,
                                                 attn_implementation="eager").eval().to(DEVICE)
    return model, tokenizer


def _bar(src_tokens, scores, title):
    print(f"\n  {title}")
    mx = scores.abs().max().item() or 1.0
    for tok, s in zip(src_tokens, scores.tolist()):
        norm = abs(s) / mx
        bar = "█" * int(round(norm * 10)) + "░" * (10 - int(round(norm * 10)))
        sign = "+" if s >= 0 else "-"
        print(f"    {tok!r:14s} {sign}{abs(s):.3f} {bar}")


# --------------------------------------------------------------------------- 1

def demo_ig(model, tokenizer):
    print("=" * 72)
    print("1. Integrated Gradients → [src_len, tgt_len] matrix")
    print("=" * 72)

    attr = GenerationAttributor(
        model, tokenizer,
        method="integrated_gradients",
        max_new_tokens=MAX_NEW,
        method_config={"n_steps": 20},
    )
    raw = attr.explain(PROMPT)

    mat = get_attribution_matrix(raw)
    src = raw.metadata["src_tokens"]
    tgt = raw.metadata["tgt_tokens"]

    print(f"\n  Prompt: {PROMPT!r}")
    print(f"  Source tokens:    {src}")
    print(f"  Generated tokens: {tgt}")
    print(f"  Matrix shape:     {tuple(mat.shape)}  (src × tgt)")

    df = src_tgt_dataframe(raw, src_tokens=src, tgt_tokens=tgt)
    print(f"\n  IG attribution matrix (rows=src, cols=tgt):")
    print(df.round(3).to_string())

    _bar(src, mat.abs().sum(dim=1), "Total source influence (summed over tgt):")

    probs = [m["probability"] for m in raw.metadata["step_metadata"]]
    print(f"\n  Per-step generation probabilities: {[round(p, 3) for p in probs]}")
    return raw, src, tgt


# --------------------------------------------------------------------------- 2

def demo_saliency(model, tokenizer):
    print()
    print("=" * 72)
    print("2. Saliency (fast, ~10× faster than IG)")
    print("=" * 72)

    attr = GenerationAttributor(
        model, tokenizer, method="saliency", max_new_tokens=MAX_NEW,
    )
    raw = attr.explain(PROMPT)

    mat = get_attribution_matrix(raw)
    src = raw.metadata["src_tokens"]
    tgt = raw.metadata["tgt_tokens"]
    print(f"\n  Saliency matrix shape: {tuple(mat.shape)}")
    df = src_tgt_dataframe(raw, src_tokens=src, tgt_tokens=tgt)
    print(df.round(3).to_string())
    return raw


# --------------------------------------------------------------------------- 3

def demo_attention(model, tokenizer):
    print()
    print("=" * 72)
    print("3. Attention weights (single forward pass, no gradients)")
    print("=" * 72)

    attr = GenerationAttributor(
        model, tokenizer, method="attention", max_new_tokens=MAX_NEW,
    )
    raw = attr.explain(PROMPT)

    mat = get_attribution_matrix(raw)
    src = raw.metadata["src_tokens"]
    tgt = raw.metadata["tgt_tokens"]
    print(f"\n  Attention matrix shape: {tuple(mat.shape)}")
    df = src_tgt_dataframe(raw, src_tokens=src, tgt_tokens=tgt)
    print(f"\n  Mean attention from prediction position to source tokens:")
    print(df.round(3).to_string())


# --------------------------------------------------------------------------- 4

def demo_value_zeroing(model, tokenizer):
    print()
    print("=" * 72)
    print("4. Value zeroing (perturbation-based, Ferrando 2022)")
    print("=" * 72)

    attr = GenerationAttributor(
        model, tokenizer, method="value_zeroing", max_new_tokens=MAX_NEW,
    )
    raw = attr.explain(PROMPT)

    mat = get_attribution_matrix(raw)
    src = raw.metadata["src_tokens"]
    tgt = raw.metadata["tgt_tokens"]
    print(f"\n  Value-zeroing matrix shape: {tuple(mat.shape)}")
    print(f"  Scores = (base_logit - ablated_logit); higher = more important:")
    df = src_tgt_dataframe(raw, src_tokens=src, tgt_tokens=tgt)
    print(df.round(3).to_string())


# --------------------------------------------------------------------------- 5

def demo_cross_method(ig_raw, sal_raw, model, tokenizer):
    print()
    print("=" * 72)
    print("5. Cross-method comparison on the same prompt")
    print("=" * 72)

    def _norm_per_source(raw):
        return raw.values["attribution_matrix"].abs().sum(dim=1) / (
            raw.values["attribution_matrix"].abs().sum().item() or 1.0
        )

    ig_n  = _norm_per_source(ig_raw)
    sal_n = _norm_per_source(sal_raw)

    src = ig_raw.metadata["src_tokens"]
    print(f"\n  {'token':14s} {'saliency':>10s} {'ig':>10s} {'|diff|':>8s}")
    for tok, s, g in zip(src, sal_n.tolist(), ig_n.tolist()):
        print(f"  {tok!r:14s} {s:10.3f} {g:10.3f} {abs(s-g):8.3f}")


def demo_available_methods():
    print()
    print("=" * 72)
    print("Available generation-attribution methods")
    print("=" * 72)
    print(f"\n  {len(GENERATION_METHODS)} methods (all pure torch, no external deps):")
    for m in sorted(GENERATION_METHODS):
        print(f"    • {m}")


# --------------------------------------------------------------------------- main

def main():
    print("InterpSuite Native Generation-Attribution Showcase")
    print(f"(device: {DEVICE}, model: {MODEL_NAME})\n")

    print(f"Loading {MODEL_NAME}...")
    model, tokenizer = load_model()
    print()

    ig_raw, src, tgt = demo_ig(model, tokenizer)
    sal_raw = demo_saliency(model, tokenizer)
    demo_attention(model, tokenizer)
    demo_value_zeroing(model, tokenizer)
    demo_cross_method(ig_raw, sal_raw, model, tokenizer)
    demo_available_methods()

    print()
    print("=" * 72)
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
