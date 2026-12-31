#!/usr/bin/env python3
"""
InterpSuite Example 14 — Does instruction-tuning re-route attribution, or
only scale it?

RESEARCH QUESTION
-----------------
Take a base language model and its instruction-tuned descendant of the
exact same size (Qwen2.5-0.5B vs Qwen2.5-0.5B-Instruct). Feed both of
them the same set of prompts. Using Integrated Gradients we compute a
per-layer, per-neuron attribution map on each model, collapse it into a
fixed-size architecture-agnostic fingerprint (kind x depth-bucket), and
compare the two fingerprints directly via cosine similarity.

HYPOTHESIS
----------
If instruction-tuning merely *scales* the existing behaviour (the base
pathway is the same, the instruct model just amplifies it), the two
fingerprints will be very similar (cosine > 0.9) and the per-layer-kind
ranking will be preserved.

If instruction-tuning *re-routes* attribution (later layers become
specialised for instruction-following), we should see:
  (a) cosine similarity drop below 0.9, AND/OR
  (b) a measurable mass shift toward late-depth Attention in the
      instruct model's fingerprint.

WHAT THE READER SHOULD LOOK FOR
-------------------------------
- The 2x2 cosine-similarity matrix: is base vs instruct > 0.9?
- Per-kind deltas: which kind (Attention / MLP / Norm) shifted most?
- Per-depth-bucket deltas: shallow / mid / deep - where does the
  instruct model concentrate more mass?
- Final interpretation: "re-routed" vs "scaled".

METHOD
------
- Models: Qwen/Qwen2.5-0.5B and Qwen/Qwen2.5-0.5B-Instruct
  (same tokenizer, same architecture, 0.5B params each.)
- Method: IntegratedGradients (n_steps=16 for speed, signed).
- Target: MaxLogitTarget at last position (explains the next-token
  prediction for every prompt, for both models).
- Prompts: 10 prompts split 5/5 between instruction-style
  ("Write a haiku...") and plain-continuation
  ("The weather today is..."). Max 32 tokens.
- Aggregation: CalibrationRunner in mean-reduce mode, shape "neuron_1d",
  one prompt per batch. build_summary builds a fingerprint with
  n_depth_buckets=3 (early / mid / late).

CONSTRAINTS
-----------
Pure torch + InterpSuite, no captum, no inseq, no LXT patching (we
deliberately use IG and not LRP to keep the two models on identical
footing without any monkey-patching differences).
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from interpsuite import (
    CalibrationRunner,
    build_summary,
    compare_summaries,
    fingerprint_matrix,
)
from interpsuite.core.target import MaxLogitTarget


# ---------------------------------------------------------------- prompts

INSTRUCTION_PROMPTS = [
    "Write a haiku about autumn.",
    "Explain photosynthesis in one sentence.",
    "List three benefits of exercise.",
    "Translate 'good morning' to Spanish.",
    "What's 15 plus 27?",
]

GENERIC_PROMPTS = [
    "The weather today is",
    "Once upon a time",
    "The secret to happiness is",
    "Running is a good form of",
    "The city of Paris is known for",
]

ALL_PROMPTS = INSTRUCTION_PROMPTS + GENERIC_PROMPTS


# ---------------------------------------------------------------- helpers

def load_qwen(model_name: str, device: str, dtype: torch.dtype = torch.float32):
    """Load a Qwen causal LM + tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.eval()
    model.to(device)
    return model, tokenizer


def make_single_prompt_batches(prompts, tokenizer, device, max_length=32):
    """Yield one-prompt-per-batch dicts compatible with CalibrationRunner."""
    batches = []
    for p in prompts:
        enc = tokenizer(
            p,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=max_length,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        batches.append(enc)
    return batches


def run_calibration_on_model(model, tokenizer, batches, method_n_steps=16, seed=42):
    """
    Run IntegratedGradients via CalibrationRunner over `batches`, one
    prompt per batch. We do NOT pre-filter by layer_kind here so that
    the fingerprint can partition across all kinds later.
    """
    runner = CalibrationRunner(
        method_name="IntegratedGradients",
        target_spec=MaxLogitTarget(),
        task_type="generation",
        reduce="mean",
        method_config={"n_steps": method_n_steps, "return_layer_wise": True},
        shape_mode="neuron_1d",
        signed=True,
        neuron_aggregate="sum",
    )
    result = runner.run(
        model=model,
        batches=iter(batches),
        layer_kind=None,           # keep all kinds for fingerprint partitioning
        max_batches=len(batches),
        tokenizer=tokenizer,
        seed=seed,
    )
    return result


# ---------------------------------------------------------------- main

def main():
    print("=" * 78)
    print("Example 14: Does instruction-tuning re-route attribution, or scale it?")
    print("=" * 78)
    print(
        "\nHypothesis: an instruction-tuned model will show a measurable shift in\n"
        "attribution mass toward later-layer attention components relative to its\n"
        "base counterpart. This would suggest instruction-tuning specialises\n"
        "later layers for instruction-following rather than broadly amplifying\n"
        "existing pathways.\n"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Prompts: {len(ALL_PROMPTS)} "
          f"({len(INSTRUCTION_PROMPTS)} instruction-style + "
          f"{len(GENERIC_PROMPTS)} generic continuations)")
    print(f"Max seq length: 32 tokens")
    print(f"Method: IntegratedGradients (n_steps=16, signed, neuron_1d)")
    print(f"Target: MaxLogitTarget (explains next-token argmax)")
    print(f"Fingerprint: 3 depth buckets (early / mid / late) x 8 layer kinds\n")

    # ------------------------------------------------------------ 1. load models
    base_name = "Qwen/Qwen2.5-0.5B"
    instr_name = "Qwen/Qwen2.5-0.5B-Instruct"

    print("-" * 78)
    print("[1/5] Loading models (base & instruct share the same tokenizer)...")
    print("-" * 78)

    print(f"  base:     {base_name}")
    base_model, tokenizer = load_qwen(base_name, device)
    print(f"  instruct: {instr_name}")
    instr_model, _ = load_qwen(instr_name, device)

    n_base = sum(p.numel() for p in base_model.parameters())
    n_instr = sum(p.numel() for p in instr_model.parameters())
    print(f"  base     params: {n_base:,}")
    print(f"  instruct params: {n_instr:,}")
    print(f"  architectures identical: {type(base_model).__name__ == type(instr_model).__name__}")

    # ------------------------------------------------------------ 2. tokenize
    print("\n" + "-" * 78)
    print("[2/5] Tokenizing prompts (1 prompt per batch, max_length=32)...")
    print("-" * 78)
    batches = make_single_prompt_batches(ALL_PROMPTS, tokenizer, device, max_length=32)
    for i, (p, b) in enumerate(zip(ALL_PROMPTS, batches)):
        seq_len = int(b["input_ids"].shape[1])
        kind = "instr" if i < len(INSTRUCTION_PROMPTS) else "gen  "
        print(f"  [{kind}] seq_len={seq_len:2d}  {p!r}")

    # ------------------------------------------------------------ 3. calibrate
    print("\n" + "-" * 78)
    print("[3/5] Running CalibrationRunner with IntegratedGradients...")
    print("-" * 78)

    print("\n  Model 1 of 2: BASE")
    base_calib = run_calibration_on_model(base_model, tokenizer, batches)
    print(f"    {base_calib}")

    print("\n  Model 2 of 2: INSTRUCT")
    instr_calib = run_calibration_on_model(instr_model, tokenizer, batches)
    print(f"    {instr_calib}")

    # ------------------------------------------------------------ 4. fingerprints
    print("\n" + "-" * 78)
    print("[4/5] Building model fingerprints (n_depth_buckets=3)...")
    print("-" * 78)
    base_summary = build_summary(base_calib, model_name="base", n_depth_buckets=3)
    instr_summary = build_summary(instr_calib, model_name="instruct", n_depth_buckets=3)
    print(f"  base     -> {base_summary}")
    print(f"  instruct -> {instr_summary}")
    print(f"  fingerprint dim: {base_summary.fingerprint.shape[0]} "
          f"(8 kinds x 3 buckets)")

    # ------------------------------------------------------------ 5. compare
    print("\n" + "-" * 78)
    print("[5/5] Comparing fingerprints...")
    print("-" * 78)

    summaries = {"base": base_summary, "instruct": instr_summary}

    print("\n  Fingerprint matrix (L1-normalised; rows=models, cols=kind/bucket):")
    fp_df = fingerprint_matrix(summaries)
    # Drop all-zero columns for readability
    nonzero_cols = (fp_df != 0).any(axis=0)
    fp_df_nz = fp_df.loc[:, nonzero_cols]
    print(fp_df_nz.round(4).to_string())

    print("\n  Pairwise cosine similarity (2x2):")
    sim = compare_summaries(summaries, metric="cosine")
    print(sim.round(4).to_string())

    cos_bi = float(sim.loc["base", "instruct"])

    # ------------------------------------------------------------ per-kind delta
    print("\n" + "=" * 78)
    print("[ANALYSIS] Per-layer-kind attribution mass shift (instruct - base)")
    print("=" * 78)

    base_kind = dict(base_summary.per_layer_kind)
    instr_kind = dict(instr_summary.per_layer_kind)
    all_kinds = set(base_kind) | set(instr_kind)

    # Normalise so we are comparing proportions, not raw magnitudes
    base_total = sum(base_kind.values()) or 1.0
    instr_total = sum(instr_kind.values()) or 1.0

    kind_rows = []
    for k in all_kinds:
        b_frac = base_kind.get(k, 0.0) / base_total
        i_frac = instr_kind.get(k, 0.0) / instr_total
        kind_rows.append((k, b_frac, i_frac, i_frac - b_frac))

    # Rank by absolute shift
    kind_rows.sort(key=lambda r: abs(r[3]), reverse=True)

    print(f"\n  {'kind':<18s} {'base_frac':>10s} {'instr_frac':>12s} "
          f"{'delta':>10s} {'|delta|':>10s}")
    for k, b, i, d in kind_rows:
        print(f"  {k:<18s} {b:10.4f} {i:12.4f} {d:+10.4f} {abs(d):10.4f}")

    print("\n  TOP-3 kinds by absolute shift:")
    for k, b, i, d in kind_rows[:3]:
        direction = "UP in instruct" if d > 0 else "DOWN in instruct"
        print(f"    {k:<18s}  delta={d:+.4f}  ({direction})")

    # ------------------------------------------------------------ per-bucket delta
    print("\n" + "=" * 78)
    print("[ANALYSIS] Per-depth-bucket shift (shallow / mid / deep)")
    print("=" * 78)

    # We aggregate the (kind, bucket) fingerprint cells back to bucket totals
    def bucket_totals(summary, n_buckets=3):
        fp = summary.fingerprint.reshape(-1, n_buckets)  # [n_kinds, n_buckets]
        return fp.sum(dim=0)  # [n_buckets]

    b_buckets = bucket_totals(base_summary).tolist()
    i_buckets = bucket_totals(instr_summary).tolist()

    print(f"\n  {'bucket':<10s} {'base_frac':>10s} {'instr_frac':>12s} {'delta':>10s}")
    bucket_names = ["early", "mid", "late"]
    bucket_deltas = []
    for name, b, i in zip(bucket_names, b_buckets, i_buckets):
        delta = i - b
        bucket_deltas.append((name, b, i, delta))
        print(f"  {name:<10s} {b:10.4f} {i:12.4f} {delta:+10.4f}")

    # ------------------------------------------------------------ per-kind-x-bucket
    print("\n" + "=" * 78)
    print("[ANALYSIS] Top-5 (kind, bucket) cells by absolute shift")
    print("=" * 78)

    labels = base_summary.fingerprint_labels
    base_fp = base_summary.fingerprint.numpy()
    instr_fp = instr_summary.fingerprint.numpy()
    diffs = instr_fp - base_fp
    order = sorted(range(len(labels)), key=lambda k: abs(diffs[k]), reverse=True)
    print(f"\n  {'cell':<28s} {'base':>10s} {'instr':>10s} {'delta':>10s}")
    for idx in order[:5]:
        lbl = labels[idx]
        print(f"  {lbl:<28s} {base_fp[idx]:10.4f} {instr_fp[idx]:10.4f} "
              f"{diffs[idx]:+10.4f}")

    # ------------------------------------------------------------ finding
    print("\n" + "=" * 78)
    print("FINDING")
    print("=" * 78)
    print(f"\n  base<->instruct fingerprint cosine similarity: {cos_bi:.4f}")

    if cos_bi >= 0.9:
        verdict_struct = (
            "HIGH similarity (>=0.9): overall attribution structure is\n"
            "  preserved across base and instruct."
        )
    else:
        verdict_struct = (
            "LOWER similarity (<0.9): the instruct model's attribution\n"
            "  structure has measurably diverged from the base."
        )
    print(f"\n  - {verdict_struct}")

    top_kind, _, _, top_kind_delta = kind_rows[0]
    print(f"\n  - Biggest per-kind shift: {top_kind!r} "
          f"(delta={top_kind_delta:+.4f} of total mass)")

    # Biggest bucket shift
    top_bucket = max(bucket_deltas, key=lambda t: abs(t[3]))
    print(f"  - Biggest depth-bucket shift: {top_bucket[0]!r} "
          f"(delta={top_bucket[3]:+.4f})")

    # Biggest cell
    top_cell_idx = order[0]
    print(f"  - Biggest (kind, bucket) cell shift: "
          f"{labels[top_cell_idx]!r} (delta={diffs[top_cell_idx]:+.4f})")

    # Late-attention check (hypothesis test)
    late_attn_labels = [l for l in labels if l.startswith("Attention/") and l.endswith("/late")]
    late_attn_delta = 0.0
    for l in late_attn_labels:
        i = labels.index(l)
        late_attn_delta += diffs[i]
    print(f"\n  - Late-Attention mass shift (instruct - base): "
          f"{late_attn_delta:+.4f}")

    print("\n  INTERPRETATION:")
    if cos_bi >= 0.9 and abs(top_kind_delta) < 0.05 and abs(late_attn_delta) < 0.02:
        interp = (
            "Instruction-tuning appears to SCALE existing attribution pathways\n"
            "  rather than re-routing them: the fingerprint structure is highly\n"
            "  conserved and no single kind or depth bucket dominates the shift."
        )
    elif late_attn_delta > 0.02:
        interp = (
            "Instruction-tuning RE-ROUTES attribution toward late-layer\n"
            "  Attention components, consistent with the hypothesis that later\n"
            "  layers specialise for instruction-following."
        )
    else:
        interp = (
            "Instruction-tuning partially re-routes attribution. The shift is\n"
            "  concentrated in {kind!r} at {bucket!r} depth, which is NOT the\n"
            "  'late-Attention' pattern predicted by the hypothesis."
        ).format(kind=top_kind, bucket=top_bucket[0])
    print(f"  {interp}")

    print("\n" + "=" * 78)
    print("Done.")
    print("=" * 78)


if __name__ == "__main__":
    main()
