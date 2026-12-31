#!/usr/bin/env python3
"""
InterpSuite — Llama-3.1-8B factual recall localisation.

Research question
-----------------
Where does Llama-3.1-8B store factual knowledge, and which attention heads
carry the factual signal?

Hypothesis
----------
Following Meng et al. 2022 ("Locating and Editing Factual Associations in
GPT", ROME) and Geva et al. 2023 ("Dissecting Recall of Factual Associations
in Auto-Regressive LMs"), factual subject-predicate recall should:

  (a) concentrate attribution on the subject-token position in the prompt
      (e.g. "France", "1984", "Einstein", "Jupiter", "gold"),
  (b) be carried by a small set of MIDDLE-LAYER attention heads
      (roughly layers ~10-20 out of 32 for an 8B-scale Llama),
  (c) be clearly distinguishable from random/nonsense prompts, which should
      show diffuse attribution across positions and a more uniform
      per-head importance profile.

Method
------
1. Ten next-token prediction prompts: 5 factual subject-predicate prompts
   and 5 non-factual control prompts.
2. For each prompt, run GenerationAttributor with Integrated Gradients
   (max_new_tokens=1) to obtain a 1-column src->tgt matrix (i.e. a vector
   of per-source-token attributions for the single predicted token).
3. For each factual prompt, tag the subject token manually and compute
   subject vs non-subject attribution mass.
4. For each prompt, run InterpQuery.shape("full") over attention
   projection layers (self_attn.q/k/v/o_proj) and reduce with
   per_head_bundle(n_heads=32) to get a [n_attn_layers, 32] matrix of
   per-head importance. Average across prompt class (factual / control)
   and compute the DIFFERENCE = factual - control to find heads that
   fire more strongly for factual recall.
5. Rank the top-10 (layer, head) pairs by this gap.

What to look for in the output
------------------------------
- Subject vs non-subject attribution fractions: factual prompts should
  give a higher fraction of total attribution mass to the subject token
  than control prompts.
- Top-10 (layer, head) gap list: these pairs should cluster in the
  middle third of the model (layers ~10-20 out of 32).
- A brief interpretive summary at the end.

No emojis. Pure torch + InterpSuite (no captum, no inseq).
"""
from __future__ import annotations

import os
import sys
import time


import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from interpsuite import (
    GenerationAttributor,
    get_attribution_matrix,
    InterpQuery,
    per_head_bundle,
    MaxLogitTarget,
)


# ----------------------------------------------------------------------------- config

MODEL_NAME = "meta-llama/Llama-3.1-8B"
N_HEADS = 32                       # Llama-3.1-8B: 32 attention heads per layer
IG_STEPS = 8                       # Keep low for 8B model speed
# Factual prompts + the token SUBSTRING we treat as the subject
FACTUAL_PROMPTS = [
    ("The capital of France is",                    "France"),
    ("The author of 1984 is",                       "1984"),
    ("The largest planet in our solar system is",   "planet"),
    ("The chemical symbol for gold is",             "gold"),
    ("Albert Einstein was born in",                 "Einstein"),
]
CONTROL_PROMPTS = [
    "The quick brown fox",
    "Yesterday I went to the",
    "Looking out the window I saw",
    "Once upon a time there was",
    "In the beginning of the",
]


# ----------------------------------------------------------------------------- helpers

def _norm(token: str) -> str:
    # Strip Llama-style leading space markers, lowercase for matching
    return token.replace("Ġ", " ").strip().lower()


def find_subject_indices(src_tokens, subject: str):
    """Return list of token indices whose decoded text matches the subject."""
    subj = subject.strip().lower()
    hits = []
    for i, tok in enumerate(src_tokens):
        t = _norm(tok)
        if t == subj or (subj in t and len(t) <= len(subj) + 2):
            hits.append(i)
    return hits


def build_inputs(tokenizer, prompt, device):
    enc = tokenizer(prompt, return_tensors="pt", padding=False, truncation=True)
    return {k: v.to(device) for k, v in enc.items()}


# ----------------------------------------------------------------------------- main

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("=" * 78)
    print("InterpSuite — Llama-3.1-8B factual recall localisation")
    print("=" * 78)
    print("Hypothesis: factual subject-predicate recall concentrates attribution")
    print("on the subject-token position, and is carried by a small set of")
    print("middle-layer attention heads. Random/non-factual control prompts")
    print("should show diffuse attribution and a more uniform head profile.")
    print(f"Device: {device}, dtype: {dtype}")
    print()

    t0 = time.time()
    print(f"Loading {MODEL_NAME} ...")
    HF_TOKEN = None  # Replace with your token: HF_TOKEN = 'hf_...'
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME,token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype,token=HF_TOKEN)
    model.eval().to(device)
    print(f"  loaded in {time.time() - t0:.1f}s")
    # Llama-3.1-8B: 32 decoder layers, 32 heads per layer, hidden=4096
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    print(f"  model: {n_layers} layers, {cfg.num_attention_heads} heads, hidden={cfg.hidden_size}")
    print()

    # ------------------------------------------------------------------ part A: IG src->tgt (1 token)
    print("-" * 78)
    print("PART A — per-prompt Integrated-Gradients attribution (max_new_tokens=1)")
    print("-" * 78)

    ig_attr = GenerationAttributor(
        model, tokenizer,
        method="integrated_gradients",
        max_new_tokens=1,
        method_config={"n_steps": IG_STEPS},
        device=device,
    )

    factual_subject_frac = []
    factual_nonsubject_frac = []
    control_max_frac = []

    print()
    for prompt, subject in FACTUAL_PROMPTS:
        t1 = time.time()
        raw = ig_attr.explain(prompt)
        mat = get_attribution_matrix(raw)                           # [src_len, 1]
        scores = mat[:, 0].abs().float()
        total = float(scores.sum().item()) or 1.0
        src_tokens = raw.metadata["src_tokens"]
        next_tok = raw.metadata["tgt_tokens"][0]

        subj_idx = find_subject_indices(src_tokens, subject)
        subj_mass = float(scores[subj_idx].sum().item()) if subj_idx else 0.0
        subj_frac = subj_mass / total
        # non-subject = every other token except BOS (index 0)
        others = [i for i in range(len(src_tokens)) if i not in subj_idx and i != 0]
        non_mass = float(scores[others].sum().item()) if others else 0.0
        non_frac = non_mass / total

        factual_subject_frac.append(subj_frac)
        factual_nonsubject_frac.append(non_frac)

        print(f"FACTUAL: {prompt!r}")
        print(f"  next-token prediction: {next_tok!r}")
        print(f"  subject='{subject}' -> token indices {subj_idx} "
              f"(tokens: {[src_tokens[i] for i in subj_idx]})")
        print(f"  subject attribution mass fraction:     {subj_frac:.3f}")
        print(f"  non-subject (excl. BOS) mass fraction: {non_frac:.3f}")
        print(f"  IG runtime: {time.time() - t1:.1f}s")
        print()

    for prompt in CONTROL_PROMPTS:
        t1 = time.time()
        raw = ig_attr.explain(prompt)
        mat = get_attribution_matrix(raw)
        scores = mat[:, 0].abs().float()
        total = float(scores.sum().item()) or 1.0
        src_tokens = raw.metadata["src_tokens"]
        next_tok = raw.metadata["tgt_tokens"][0]
        # For controls, record the single-most-attributed token's mass fraction
        # (excluding BOS at idx 0) — proxy for how "peaked" the attribution is.
        body_scores = scores.clone()
        if body_scores.numel() > 1:
            body_scores[0] = 0.0
        peak_frac = float(body_scores.max().item()) / total
        control_max_frac.append(peak_frac)

        print(f"CONTROL: {prompt!r}")
        print(f"  next-token prediction: {next_tok!r}")
        print(f"  peak non-BOS token fraction:           {peak_frac:.3f}")
        print(f"  IG runtime: {time.time() - t1:.1f}s")
        print()

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    print("Summary (attribution mass fractions):")
    print(f"  factual  subject-token frac  mean = {_mean(factual_subject_frac):.3f}")
    print(f"  factual  non-subj-body frac  mean = {_mean(factual_nonsubject_frac):.3f}")
    print(f"  control  peak-body frac      mean = {_mean(control_max_frac):.3f}")
    print()

    # ------------------------------------------------------------------ part B: per-head
    print("-" * 78)
    print("PART B — per-head attention importance (IG, full-shape + per_head_bundle)")
    print("-" * 78)
    print()

    # Use o_proj (output projection) for per-head analysis — clean hidden=4096 that
    # splits neatly into 32 heads of d_head=128 (the post-attention mixed features).
    # Llama layer names: model.layers.{i}.self_attn.{q|k|v|o}_proj
    attn_pattern = r"model\.layers\.\d+\.self_attn\.o_proj$"

    def per_head_for_prompt(prompt: str):
        inputs = build_inputs(tokenizer, prompt, device)
        q = (InterpQuery(model=model, inputs=inputs)
             .methods(["ig"], configs={"ig": {"n_steps": IG_STEPS}})
             .target(MaxLogitTarget())
             .task("generation", tokenizer=tokenizer)
             .layers(pattern=attn_pattern)
             .shape("full", signed=True))
        bundle = q.run(seed=42)
        # per_head_bundle sums over batch*seq*d_head into a signed scalar per head.
        head_df = per_head_bundle(bundle, n_heads=N_HEADS, signed=True, aggregate="sum")
        return head_df

    # Collect head importance matrices per prompt
    print("Running per-head IG over 32 o_proj layers for each prompt ...")
    fact_mats = []
    for prompt, _ in FACTUAL_PROMPTS:
        t1 = time.time()
        df = per_head_for_prompt(prompt)
        fact_mats.append(df)
        print(f"  factual  {prompt!r:50s}  layers={df.shape[0]}  "
              f"({time.time() - t1:.1f}s)")
    ctrl_mats = []
    for prompt in CONTROL_PROMPTS:
        t1 = time.time()
        df = per_head_for_prompt(prompt)
        ctrl_mats.append(df)
        print(f"  control  {prompt!r:50s}  layers={df.shape[0]}  "
              f"({time.time() - t1:.1f}s)")
    print()

    # All matrices have identical row/col ordering; average in-place.
    ref = fact_mats[0]
    layer_names = list(ref.index)
    col_names = list(ref.columns)

    import numpy as np

    stack_fact = np.stack([m.abs().to_numpy() for m in fact_mats], axis=0)  # [5, L, H]
    stack_ctrl = np.stack([m.abs().to_numpy() for m in ctrl_mats], axis=0)  # [5, L, H]
    mean_fact = stack_fact.mean(axis=0)
    mean_ctrl = stack_ctrl.mean(axis=0)
    # Normalise each prompt's map to unit sum before averaging? Use simple diff on
    # per-prompt-normalised versions to reduce scale differences.
    norm_fact = stack_fact / (stack_fact.reshape(stack_fact.shape[0], -1).sum(axis=1)[:, None, None] + 1e-12)
    norm_ctrl = stack_ctrl / (stack_ctrl.reshape(stack_ctrl.shape[0], -1).sum(axis=1)[:, None, None] + 1e-12)
    diff = norm_fact.mean(axis=0) - norm_ctrl.mean(axis=0)  # [L, H]

    # Rank top-10 heads by gap
    flat = diff.reshape(-1)
    top_idx = np.argsort(-flat)[:10]
    print("Top-10 (layer, head) pairs by factual-vs-control attribution gap:")
    print(f"  {'rank':>4s}  {'layer':>28s}  {'head':>6s}  {'fact-ctrl':>10s}  "
          f"{'fact':>8s}  {'ctrl':>8s}")
    top_layer_indices = []
    for rank, idx in enumerate(top_idx, start=1):
        l, h = divmod(int(idx), diff.shape[1])
        lname = layer_names[l]
        hname = col_names[h]
        gap = diff[l, h]
        f = norm_fact.mean(axis=0)[l, h]
        c = norm_ctrl.mean(axis=0)[l, h]
        # extract numeric layer index from "model.layers.{i}.self_attn.o_proj"
        try:
            layer_num = int(lname.split("model.layers.")[1].split(".")[0])
        except Exception:
            layer_num = -1
        top_layer_indices.append(layer_num)
        print(f"  {rank:>4d}  L{layer_num:02d} ({lname.split('model.layers.')[-1][:20]:>18s})"
              f"  {hname:>6s}  {gap:+10.5f}  {f:8.5f}  {c:8.5f}")
    print()

    # ------------------------------------------------------------------ summary
    print("-" * 78)
    print("FINDINGS / INTERPRETATION")
    print("-" * 78)
    subj_mean = _mean(factual_subject_frac)
    nonsubj_mean = _mean(factual_nonsubject_frac)
    ctrl_peak_mean = _mean(control_max_frac)
    top_layers_arr = np.array([l for l in top_layer_indices if l >= 0])
    mid_lo, mid_hi = int(n_layers / 3), int(2 * n_layers / 3)
    frac_mid = float(((top_layers_arr >= mid_lo) & (top_layers_arr < mid_hi)).mean()) \
        if top_layers_arr.size else 0.0
    print(f"(a) Subject-token attribution fraction (IG, factual prompts): "
          f"{subj_mean:.3f}")
    print(f"    Non-subject body fraction (factual): {nonsubj_mean:.3f}")
    print(f"    Control peak non-BOS body fraction:  {ctrl_peak_mean:.3f}")
    print(f"    -> Subject tokens carry {subj_mean:.1%} of factual-prompt attribution mass.")
    print()
    print(f"(b) Top-10 head layer indices: {sorted(top_layers_arr.tolist())}")
    print(f"    Middle third = layers [{mid_lo}, {mid_hi}) out of {n_layers}.")
    print(f"    Fraction of top-10 heads in middle third: {frac_mid:.2f}")
    print()
    supported = (
        subj_mean > nonsubj_mean / max(1, (len(FACTUAL_PROMPTS[0][0].split()) - 1))  # weak sanity
        and frac_mid >= 0.4
    )
    verdict = "SUPPORTED" if supported else "PARTIAL / NOT CLEARLY SUPPORTED"
    print(f"Hypothesis verdict: {verdict}")
    print("  (a) Subject-token concentration: look for subject frac >> per-token baseline")
    print("      (a uniform baseline would give ~1/(src_len-1) per body token).")
    print("  (b) Middle-layer clustering: >=40% of top-10 heads in the middle third")
    print("      of the decoder is taken as consistent with Meng/Geva's localisation.")
    print()
    print("=" * 78)
    print(f"Done in {time.time() - t0:.1f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()