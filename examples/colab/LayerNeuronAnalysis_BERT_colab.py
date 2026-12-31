# -*- coding: utf-8 -*-
"""InterpSuite — InterpQuery: Targeted Multi-Method Attribution (BERT / SST-2)

InterpQuery is a fluent builder that lets you select exactly which layers,
neurons, and output shapes you want from multiple attribution methods at once.

Instead of running ExplanationRun separately for each method and manually
aligning results, InterpQuery handles everything in one chain and returns a
unified MultiMethodBundle:

    bundle = (
        InterpQuery(model, inputs)
        .methods(["lrp", "ig"])
        .target(LogitTarget(pred_class))
        .task("text-classification")
        .layers(kind="mlp")
        .shape("neuron_1d")
        .scale("minmax")
        .run()
    )

    bundle.agreement(metric="spearman")  # cross-method layer agreement
    consensus(bundle, strategy="borda")  # rank-based neuron consensus
"""

"""## 1. Installation"""

USERNAME = "Lexsi-Labs"
REPO = "interpsuite"
BRANCH = "main"

REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}

"""## 2. Imports"""

import os
import torch
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import spearmanr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from interpsuite import (
    LogitTarget,
    InterpQuery,
    consensus,
    CalibrationRunner,
    build_summary,
    DataAdapter,
)

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

plt.rcParams.update({"figure.dpi": 120, "font.size": 10})

"""## 3. Load Model & Data"""

MODEL_NAME = "textattack/bert-base-uncased-SST-2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = ["Negative", "Positive"]

print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(DEVICE).eval()
print(f"{MODEL_NAME}")
print(f"  Device: {DEVICE}  |  Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ── Helpers ───────────────────────────────────────────────────────────────────

def tokenize(text: str, max_len: int = 128, pad: bool = False) -> dict:
    return {k: v.to(DEVICE) for k, v in tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_len,
        padding="max_length" if pad else False,
    ).items()}

def predict(inputs: dict) -> tuple:
    with torch.no_grad():
        logits = model(**inputs).logits
    pred = logits.argmax(-1).item()
    prob = torch.softmax(logits, -1)[0, pred].item()
    return pred, prob

# ── Sample inputs ─────────────────────────────────────────────────────────────

SENTENCE_POS = "I absolutely loved this film — deeply moving and beautifully made."
SENTENCE_NEG = "This film was surprisingly dull and completely predictable."

inputs_pos = tokenize(SENTENCE_POS)
inputs_neg = tokenize(SENTENCE_NEG)
pred_pos, prob_pos = predict(inputs_pos)
pred_neg, prob_neg = predict(inputs_neg)
tokens_pos = DataAdapter.get_tokens(inputs_pos["input_ids"], tokenizer)
tokens_neg = DataAdapter.get_tokens(inputs_neg["input_ids"], tokenizer)

print(f"\nInput A: \"{SENTENCE_POS}\"")
print(f"         → {CLASS_NAMES[pred_pos]} ({prob_pos:.3f})")
print(f"\nInput B: \"{SENTENCE_NEG}\"")
print(f"         → {CLASS_NAMES[pred_neg]} ({prob_neg:.3f})")

"""## 4. Quick Start — Your First InterpQuery"""

# The simplest usage: one method, one layer kind, default shape.
# InterpQuery runs ExplanationRun internally and wraps the result
# in a MultiMethodBundle — ready for agreement analysis or consensus.

print("\n" + "="*70)
print("QUICK START")
print("="*70)

bundle_quick = (
    InterpQuery(model=model, inputs=inputs_pos)
    .methods(["ig"])
    .target(LogitTarget(class_idx=pred_pos))
    .task("text-classification", tokenizer=tokenizer)
    .layers(kind="mlp")
    .shape("neuron_1d", signed=False)
    .run(seed=42)
)

print(f"\nBundle: {bundle_quick}")
print(f"  Methods: {bundle_quick.method_names}")
print(f"  Layers:  {len(bundle_quick.common_layer_names)}  (MLP layers tracked by IG)")
print(f"\nTop 5 MLP layers by aggregated neuron importance (IG):")
scores = bundle_quick.neuron_scores_per_method[0]
layer_totals = {n: t.sum().item() for n, t in scores.items()}
for name, total in sorted(layer_totals.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"  {total:8.4f}  {name}")

"""## 5. Output Shape Modes"""

# InterpQuery supports four output shapes. You opt in explicitly —
# the default ('full') returns the raw unreduced tensor.
#
#  neuron_1d           Tensor[neurons]            → pruning, layer ranking
#  position_1d         Tensor[seq_len]             → token heatmaps
#  position_neuron_2d  Tensor[seq_len, hidden]     → probing, per-token analysis
#  scalar              Tensor[1]                   → one score per layer

print("\n" + "="*70)
print("OUTPUT SHAPE MODES")
print("="*70)

# ── 5a. neuron_1d — per-neuron importance, top-k filtering ────────────────────

bundle_n1d = (
    InterpQuery(model=model, inputs=inputs_pos)
    .methods(["ig"])
    .target(LogitTarget(class_idx=pred_pos))
    .task("text-classification", tokenizer=tokenizer)
    .layers(kind="linear")
    .shape("neuron_1d", signed=False)
    .neurons(topk=8, by="absolute")
    .run(seed=42)
)

scores_n1d = bundle_n1d.neuron_scores_per_method[0]
print(f"\n5a. neuron_1d  +  .neurons(topk=8)")
print(f"    Layers: {len(scores_n1d)}  (all Linear in BERT)")
for name, tensor in list(scores_n1d.items())[:3]:
    active = tensor.nonzero().flatten().tolist()
    print(f"    {name}")
    print(f"      neurons kept={active}  shape={tuple(tensor.shape)}")

# ── 5b. position_1d — token-level relevance ───────────────────────────────────

bundle_p1d = (
    InterpQuery(model=model, inputs=inputs_pos)
    .methods(["ig"])
    .target(LogitTarget(class_idx=pred_pos))
    .task("text-classification", tokenizer=tokenizer)
    .layers(pattern=r".*\.attention\.output\.dense$")
    .shape("position_1d", signed=True)
    .run(seed=42)
)

scores_p1d = bundle_p1d.neuron_scores_per_method[0]
print(f"\n5b. position_1d  (attention output layers)")
if scores_p1d:
    # Average position_1d scores across matched layers
    all_seq = torch.stack(list(scores_p1d.values())).mean(dim=0)
    all_seq_norm = all_seq / (all_seq.abs().max().clamp_min(1e-12))

    fig, ax = plt.subplots(figsize=(12, 3))
    colors = ["#2196F3" if v >= 0 else "#F44336" for v in all_seq_norm.tolist()]
    ax.bar(range(len(tokens_pos)), all_seq_norm.tolist(), color=colors, alpha=0.85)
    ax.set_xticks(range(len(tokens_pos)))
    ax.set_xticklabels(tokens_pos, rotation=30, ha="right", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel("Normalised attribution")
    ax.set_title(f"position_1d: Token Attributions (IG, attention output layers)\n"
                 f"\"{SENTENCE_POS}\"")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()
    print(f"    Token heatmap shown")

# ── 5c. scalar — one number per layer ────────────────────────────────────────

bundle_scalar = (
    InterpQuery(model=model, inputs=inputs_pos)
    .methods(["ig"])
    .target(LogitTarget(class_idx=pred_pos))
    .task("text-classification", tokenizer=tokenizer)
    .layers(kind="mlp")
    .shape("scalar", signed=False)
    .run(seed=42)
)

scalars = {n: t.item() for n, t in bundle_scalar.neuron_scores_per_method[0].items()}
top_scalars = sorted(scalars.items(), key=lambda x: x[1], reverse=True)

print(f"\n5c. scalar  (MLP layers, sorted by importance)")
print(f"    {'Importance':>10}  Layer")
for name, val in top_scalars[:8]:
    bar = "█" * int(round(val / max(scalars.values(), default=1) * 15))
    print(f"    {val:10.4f}  {name.split('.')[-3]}.{name.split('.')[-1]}  {bar}")

# Scalar bar chart
fig, ax = plt.subplots(figsize=(12, 3))
layer_labels = [".".join(n.split(".")[-3:-1]) for n in scalars]
vals = [v for _, v in sorted(scalars.items())]
ax.bar(range(len(vals)), sorted(vals, reverse=True), color="#607D8B", alpha=0.85)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(
    [".".join(n.split(".")[-3:-1]) for n, _ in sorted(scalars.items(), key=lambda x: x[1], reverse=True)],
    rotation=45, ha="right", fontsize=8,
)
ax.set_ylabel("Scalar importance")
ax.set_title("scalar: Per-Layer Importance (IG, MLP layers)")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
print("    Layer importance chart shown")

# ── 5d. position_neuron_2d — per-token × per-neuron ───────────────────────────

bundle_2d = (
    InterpQuery(model=model, inputs=inputs_pos)
    .methods(["ig"])
    .target(LogitTarget(class_idx=pred_pos))
    .task("text-classification", tokenizer=tokenizer)
    .layers(explicit=["bert.encoder.layer.6.attention.output.dense"])
    .shape("position_neuron_2d", signed=True)
    .run(seed=42)
)

scores_2d = bundle_2d.neuron_scores_per_method[0]
print(f"\n5d. position_neuron_2d  (layer 6 attention output)")
for name, tensor in scores_2d.items():
    print(f"    {name}")
    print(f"      shape={tuple(tensor.shape)}  ({tensor.shape[0]} tokens × {tensor.shape[1]} neurons)")
    print(f"      → Use for probing: which neurons activate per token")

"""## 6. Multi-Method Attribution (LRP + IG)"""

# Running two methods in one query is as simple as passing a list.
# InterpQuery handles both ExplanationRuns and aligns their layer outputs
# into a unified MultiMethodBundle with a shared layer grid.

print("\n" + "="*70)
print("MULTI-METHOD ATTRIBUTION  (LRP + IG)")
print("="*70)

bundle_multi = (
    InterpQuery(model=model, inputs=inputs_neg)
    .methods(["lrp", "ig"])
    .target(LogitTarget(class_idx=pred_neg))
    .task("text-classification", tokenizer=tokenizer)
    .layers(kind="mlp")
    .shape("neuron_1d", signed=False)
    .scale("minmax", mode="per_layer")
    .run(seed=42)
)

lrp_scores = bundle_multi.neuron_scores_per_method[0]
ig_scores  = bundle_multi.neuron_scores_per_method[1]

print(f"\nBundle: {bundle_multi}")
print(f"  Methods:       {bundle_multi.method_names}")
print(f"  Common layers: {len(bundle_multi.common_layer_names)}")

# Side-by-side per-layer totals
print(f"\n  {'Layer':<55} {'LRP':>8}  {'IG':>8}")
print("  " + "-" * 74)
for name in bundle_multi.common_layer_names[:8]:
    lrp_tot = lrp_scores.get(name, torch.zeros(1)).sum().item()
    ig_tot  = ig_scores.get(name,  torch.zeros(1)).sum().item()
    short   = ".".join(name.split(".")[-4:])
    print(f"  {short:<55} {lrp_tot:8.4f}  {ig_tot:8.4f}")

"""## 7. Agreement & Disagreement Analysis"""

# agreement() returns a pairwise method × method matrix (aggregate summary).
# For per-layer breakdown, compute Spearman directly from the neuron score tensors.
# disagreement_zones() flags layers where methods diverge below a threshold.

print("\n" + "="*70)
print("AGREEMENT & DISAGREEMENT ANALYSIS")
print("="*70)

# Overall aggregate agreement (pairwise method × method)
agreement_summary = bundle_multi.agreement(metric="spearman", per="layer")
print(f"\nOverall agreement (LRP vs IG, aggregated across MLP layers):")
print(agreement_summary.round(3).to_string())

# Per-layer Spearman — computed manually from raw neuron scores
per_layer_rho = {}
for name in bundle_multi.common_layer_names:
    lrp_v = lrp_scores.get(name, torch.zeros(1)).cpu().float().numpy()
    ig_v  = ig_scores.get(name,  torch.zeros(1)).cpu().float().numpy()
    if len(lrp_v) > 1:
        rho, _ = spearmanr(lrp_v, ig_v)
        per_layer_rho[name] = float(rho)

mean_agree = float(np.mean(list(per_layer_rho.values()))) if per_layer_rho else 0.0
print(f"\nPer-layer Spearman ρ (LRP vs IG, {len(per_layer_rho)} MLP layers):")
print(f"  {'Layer':<55}  ρ")
print(f"  " + "-" * 60)
for name, rho in sorted(per_layer_rho.items(), key=lambda x: x[1], reverse=True):
    flag = "+" if rho >= 0.7 else "~" if rho >= 0.4 else "-"
    print(f"  {flag}  {name:<53}  {rho:+.3f}")
print(f"\nMean ρ: {mean_agree:.3f}  ", end="")
if mean_agree > 0.7:
    print("→ High — LRP and IG rank MLP neurons similarly")
elif mean_agree > 0.4:
    print("→ Moderate — some layer-level differences")
else:
    print("→ Low — methods diverge on which neurons matter")

# Disagreement zones
dz = bundle_multi.disagreement_zones(threshold=0.4)
print(f"\nDisagreement zones (ρ < 0.4): {len(dz)} layers")
for name in dz[:5]:
    print(f"  {name}")

# Visualise per-layer ρ with actual layer names
sorted_pairs = sorted(per_layer_rho.items(), key=lambda x: x[1], reverse=True)
sorted_names = [".".join(n.split(".")[-3:]) for n, _ in sorted_pairs]
sorted_vals  = [v for _, v in sorted_pairs]

fig, ax = plt.subplots(figsize=(13, 4))
colors = ["#4CAF50" if v >= 0.7 else "#FFC107" if v >= 0.4 else "#F44336" for v in sorted_vals]
ax.bar(range(len(sorted_vals)), sorted_vals, color=colors, alpha=0.85, edgecolor="white")
ax.axhline(0.7, color="green",  linestyle="--", linewidth=1.2, alpha=0.8, label="0.7 — high")
ax.axhline(0.4, color="orange", linestyle="--", linewidth=1.2, alpha=0.8, label="0.4 — moderate")
ax.axhline(mean_agree, color="#B71C1C", linestyle="-", linewidth=1.8,
           label=f"Mean ρ = {mean_agree:.2f}")
ax.set_xticks(range(len(sorted_names)))
ax.set_xticklabels(sorted_names, rotation=40, ha="right", fontsize=8)
ax.set_ylabel("Spearman ρ  (LRP vs IG neuron rankings)")
ax.set_ylim(-0.1, 1.15)
ax.set_title(f"Per-Layer Agreement: LRP vs IG (MLP neurons)\n\"{SENTENCE_NEG}\"")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
print("Per-layer agreement chart shown")

"""## 8. Consensus Aggregation"""

# When two methods disagree on which neurons matter, averaging scores is noisy.
# Borda count converts each method's ranking to points, then sums — it's robust
# to scale differences and outliers.
#
# Strategies:
#   "borda"      — rank-based points (most robust, recommended)
#   "rank_mean"  — average of normalised ranks
#   "score_mean" — direct average of attribution scores

print("\n" + "="*70)
print("CONSENSUS AGGREGATION")
print("="*70)

cons_borda     = consensus(bundle_multi, strategy="borda")
cons_rank_mean = consensus(bundle_multi, strategy="rank_mean")
cons_score_avg = consensus(bundle_multi, strategy="score_mean")

print(f"\nBorda consensus:     {len(cons_borda)} layers")
print(f"  rank_mean consensus: {len(cons_rank_mean)} layers")
print(f"  score_mean consensus: {len(cons_score_avg)} layers")

# Show top neurons per strategy for the first layer
first_layer = next(iter(cons_borda))
short_name  = ".".join(first_layer.split(".")[-4:])

print(f"\n>>> Layer: {short_name}")
print(f"    {'Strategy':<16}  Top-5 neurons")
print(f"    " + "-" * 50)
for label, cons_dict in [("borda", cons_borda), ("rank_mean", cons_rank_mean), ("score_mean", cons_score_avg)]:
    vec  = cons_dict[first_layer]
    top5 = torch.topk(vec, min(5, len(vec))).indices.tolist()
    print(f"    {label:<16}  {top5}")

# Visualise consensus vs individual methods for one layer
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
layer_data = {
    "LRP":        lrp_scores.get(first_layer, torch.zeros(10)),
    "IG":         ig_scores.get(first_layer,  torch.zeros(10)),
    "Consensus\n(Borda)": cons_borda[first_layer],
}
for ax, (title, vec) in zip(axes, layer_data.items()):
    v = vec.float().cpu().numpy()
    v_norm = v / (np.abs(v).max() + 1e-8)
    ax.bar(range(len(v_norm)), v_norm, color="#455A64", alpha=0.8, width=1.0)
    ax.set_title(f"{title}\n{short_name}", fontsize=9)
    ax.set_xlabel("Neuron index")
    ax.set_ylabel("Normalised score")
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("LRP  vs  IG  vs  Borda Consensus — Neuron Scores", fontsize=11, y=1.02)
plt.tight_layout()
plt.show()
print("Consensus comparison shown")

"""## 9. Dataset-Level Calibration + ModelSummary"""

# CalibrationRunner runs attribution over many samples and aggregates
# per-neuron scores into a stable dataset-level estimate.
#
# build_summary() converts the result into a ModelSummary with:
#   - per_layer_importance   — scalar per layer
#   - per_layer_kind         — importance broken down by MLP / Attention / etc.
#   - depth_profile          — importance by layer depth bucket
#   - fingerprint            — 24-D L1-normalised architecture-agnostic vector
#
# The fingerprint has the same shape for BERT, Llama, and VGG —
# enabling direct cross-architecture comparison.

print("\n" + "="*70)
print("DATASET-LEVEL CALIBRATION + MODELSUMMARY + FINGERPRINT")
print("="*70)

CALIBRATION_SENTENCES = [
    "I absolutely loved this movie.",
    "This film was boring and slow.",
    "A truly masterful piece of cinema.",
    "Completely forgettable and dull.",
    "One of the best films of the year.",
    "Terrible plot, weak acting, avoid.",
    "An emotional and powerful experience.",
    "I wasted two hours of my life.",
    "Surprisingly engaging from start to finish.",
    "A complete disaster of a film.",
]

print(f"Calibration set: {len(CALIBRATION_SENTENCES)} sentences  (positive-class attribution)")
batches = [tokenize(s, max_len=32, pad=True) for s in CALIBRATION_SENTENCES]

runner = CalibrationRunner(
    method_name="IntegratedGradients",
    target_spec=LogitTarget(class_idx=1),
    task_type="text-classification",
    reduce="mean",
    shape_mode="neuron_1d",
    signed=True,
)
cal_result = runner.run(
    model=model,
    batches=iter(batches),
    max_batches=len(batches),
    tokenizer=tokenizer,
)
print(f"\n{cal_result}")

summary = build_summary(cal_result, model_name="BERT-SST2", n_depth_buckets=3)
print(f"{summary}")

print(f"\nTop 5 most important layers (→ positive sentiment):")
for name, score in summary.top_k_layers(k=5):
    bar = "█" * int(abs(score) / max(abs(v) for _, v in summary.top_k_layers(k=100)) * 20 + 1)
    print(f"  {score:+9.3f}  {name}  {bar}")

fp_series = summary.fingerprint_series()
print(f"\nFingerprint: {len(fp_series)}-D vector (non-zero components):")
for label, val in fp_series[fp_series.abs() > 1e-4].items():
    print(f"  {label:<38}  {val:+.3f}")

# ── Fingerprint visualisation ─────────────────────────────────────────────────
fp_vals   = fp_series.values
fp_labels = fp_series.index.tolist()

# Keep only non-zero fingerprint components for readability
nonzero_mask  = np.abs(fp_vals) > 1e-4
nz_labels = [fp_labels[i] for i in range(len(fp_labels)) if nonzero_mask[i]]
nz_vals   = [fp_vals[i]   for i in range(len(fp_vals))   if nonzero_mask[i]]

# Top-K layers from calibration for the right panel
top_layers = summary.top_k_layers(k=15)
top_names  = [".".join(n.split(".")[-4:]) for n, _ in top_layers]
top_scores = [v for _, v in top_layers]

fig, axes = plt.subplots(1, 2, figsize=(16, max(4, len(nz_labels) * 0.35 + 1)))

# Left: horizontal bar chart of non-zero fingerprint components
colors_fp = ["#1565C0" if v >= 0 else "#B71C1C" for v in nz_vals]
axes[0].barh(range(len(nz_vals)), nz_vals, color=colors_fp, alpha=0.85)
axes[0].set_yticks(range(len(nz_labels)))
axes[0].set_yticklabels(nz_labels, fontsize=9)
axes[0].axvline(0, color="black", linewidth=0.6)
axes[0].set_xlabel("Value (L1-normalised)")
axes[0].set_title(f"BERT-SST2 Fingerprint\n"
                  f"{len(fp_vals)}-D vector · {len(nz_vals)} non-zero components shown\n"
                  "Same shape for any architecture (Llama, VGG, etc.)")
axes[0].grid(axis="x", alpha=0.3)

# Right: top-15 layers by aggregated importance
colors_top = ["#1565C0" if v >= 0 else "#B71C1C" for v in top_scores]
axes[1].barh(range(len(top_scores)), top_scores, color=colors_top, alpha=0.85)
axes[1].set_yticks(range(len(top_names)))
axes[1].set_yticklabels(top_names, fontsize=9)
axes[1].axvline(0, color="black", linewidth=0.6)
axes[1].set_xlabel("Aggregated importance (→ positive sentiment)")
axes[1].set_title("Top 15 Layers by Importance\n"
                  f"IG · {len(CALIBRATION_SENTENCES)} calibration samples")
axes[1].invert_yaxis()
axes[1].grid(axis="x", alpha=0.3)

plt.suptitle("BERT-SST2 ModelSummary", fontsize=12, y=1.02)
plt.tight_layout()
plt.show()
print("Summary visualisation shown")

