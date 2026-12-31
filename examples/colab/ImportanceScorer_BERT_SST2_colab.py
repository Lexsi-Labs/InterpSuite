# -*- coding: utf-8 -*-
"""InterpSuite — ImportanceScorer: Dataset-Level Neuron Importance (BERT / SST-2)

A single ExplanationRun tells you which tokens matter for one input.
ImportanceScorer aggregates attributions over an entire dataset — telling you
which neurons and layers matter most across many samples.

This is the recommended entry point for neuron-level pruning workflows.
The output is a Dict[layer_name, Tensor[neurons]] that can be loaded directly
into any pruning or quantization pipeline.

    scorer = ImportanceScorer(
        model=model,
        method="LRP",                   # "LRP", "IntegratedGradients", "DLBacktrace"
        dataset="sst2",
        tokenizer=tokenizer,
        n_samples=128,
        task_type="text-classification",
        layer_filter="prunable",        # Linear, Conv2d, Embedding only
    )
    importance = scorer.run()           # Dict[layer_name → Tensor[neurons]]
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
import seaborn as sns
from scipy.stats import spearmanr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from interpsuite import ImportanceScorer

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

plt.rcParams.update({"figure.dpi": 120, "font.size": 10})

"""## 3. Model & Configuration"""

MODEL_NAME  = "textattack/bert-base-uncased-SST-2"
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
N_SAMPLES   = 50     # samples from SST-2 validation split
                     # increase to 200–872 for production-quality scores

print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(DEVICE).eval()
print(f"{MODEL_NAME}")
print(f"  Device:     {DEVICE}")
print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"  Dataset:    SST-2 validation  ({N_SAMPLES} samples)")

# Quick prediction check
sample_text = "This movie is absolutely wonderful!"
enc = tokenizer(sample_text, return_tensors="pt", truncation=True).to(DEVICE)
with torch.no_grad():
    pred = model(**enc).logits.argmax(-1).item()
print(f"\nQuick check: \"{sample_text}\"")
print(f"  → {'Positive' if pred == 1 else 'Negative'} ")

"""## 4. Run ImportanceScorer — LRP"""

# ImportanceScorer loops over SST-2, runs LRP on each sample,
# and aggregates per-neuron scores using mean reduction.
# Each sample uses its own predicted class as the attribution target,
# so the scores reflect what the model genuinely relies on.

print("\n" + "="*70)
print("IMPORTANCESCORER  —  LRP")
print("="*70)
print(f"\nRunning LRP over {N_SAMPLES} SST-2 samples...")
print("  layer_filter='prunable'  →  Linear, Conv2d, Embedding only")
print("  neuron_aggregate='mean'  →  [batch, seq, neurons] → [neurons] per layer")
print("  sample_reduce='mean'     →  aggregate across samples\n")

importance_lrp = ImportanceScorer(
    model=model,
    method="LRP",
    dataset="sst2",
    tokenizer=tokenizer,
    n_samples=N_SAMPLES,
    task_type="text-classification",
    layer_filter="prunable",
    neuron_aggregate="mean",
    sample_reduce="mean",
    save_path="lrp_importance.pt",
).run()

print(f"\nLRP complete — {len(importance_lrp)} prunable layers")
print(f"\nTop 5 layers:")
for name, scores in sorted(importance_lrp.items(),
                            key=lambda x: x[1].abs().sum().item(), reverse=True)[:5]:
    print(f"  {name}")
    print(f"    neurons={scores.numel():>5}  |  abs_sum={scores.abs().sum().item():.4f}"
          f"  |  max={scores.abs().max().item():.4f}")

"""## 5. Run ImportanceScorer — Integrated Gradients"""

print("\n" + "="*70)
print("IMPORTANCESCORER  —  INTEGRATED GRADIENTS")
print("="*70)
print(f"\nRunning IG over {N_SAMPLES} SST-2 samples  (n_steps=20)...\n")

importance_ig = ImportanceScorer(
    model=model,
    method="IntegratedGradients",
    dataset="sst2",
    tokenizer=tokenizer,
    n_samples=N_SAMPLES,
    task_type="text-classification",
    layer_filter="prunable",
    neuron_aggregate="mean",
    sample_reduce="mean",
    n_steps=20,
    save_path="ig_importance.pt",
).run()

print(f"\nIG complete — {len(importance_ig)} prunable layers")
print(f"\nTop 5 layers:")
for name, scores in sorted(importance_ig.items(),
                            key=lambda x: x[1].abs().sum().item(), reverse=True)[:5]:
    print(f"  {name}")
    print(f"    neurons={scores.numel():>5}  |  abs_sum={scores.abs().sum().item():.4f}"
          f"  |  max={scores.abs().max().item():.4f}")

"""## 6. Compare LRP vs IG Across Layers"""

# Both methods target the same predicted class on each sample,
# so differences in their rankings reveal method-specific sensitivities
# rather than label differences.

print("\n" + "="*70)
print("LAYER-LEVEL COMPARISON  —  LRP  vs  IG")
print("="*70)

common = sorted(set(importance_lrp) & set(importance_ig))
print(f"\nCommon prunable layers: {len(common)}")

rows = []
for name in common:
    lrp_s = importance_lrp[name].abs().sum().item()
    ig_s  = importance_ig[name].abs().sum().item()
    rows.append({"Layer": name, "LRP": lrp_s, "IG": ig_s,
                 "n_neurons": importance_lrp[name].numel()})

df = pd.DataFrame(rows).sort_values("LRP", ascending=False).reset_index(drop=True)
df["LRP_rank"] = df["LRP"].rank(ascending=False).astype(int)
df["IG_rank"]  = df["IG"].rank(ascending=False).astype(int)
df["rank_diff"] = (df["LRP_rank"] - df["IG_rank"]).abs()

print("\nTop 10 layers by LRP importance:")
print(df[["Layer", "LRP", "IG", "LRP_rank", "IG_rank", "rank_diff"]]
      .head(10).to_string(index=False))

corr, _ = spearmanr(df["LRP"], df["IG"])
print(f"\nSpearman rank correlation (LRP vs IG): {corr:.3f}")
if corr > 0.7:
    print("  High agreement — both methods rank layers similarly")
elif corr > 0.4:
    print("  ~ Moderate agreement — some differences in layer priorities")
else:
    print("  Low agreement — methods highlight different layers")

"""## 7. Visualisation"""

print("\n" + "="*70)
print("VISUALISATION")
print("="*70)

TOP_K = 15

# ── 1. Top-K layers: LRP vs IG side by side ───────────────────────────────────
top_df = df.head(TOP_K)
x, w = np.arange(TOP_K), 0.38

fig, ax = plt.subplots(figsize=(15, 5))
ax.bar(x - w/2, top_df["LRP"], w, label="LRP", color="#1565C0", alpha=0.85)
ax.bar(x + w/2, top_df["IG"],  w, label="IG",  color="#BF360C", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(
    [".".join(n.split(".")[-2:]) for n in top_df["Layer"]],
    rotation=45, ha="right", fontsize=8,
)
ax.set_ylabel("Aggregated importance (abs sum)")
ax.set_title(f"Top {TOP_K} Prunable Layers — LRP vs IG\n"
             f"BERT-base · SST-2 · {N_SAMPLES} samples")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# ── 2. Rank scatter ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sc = axes[0].scatter(df["LRP_rank"], df["IG_rank"], c=df["rank_diff"],
                     cmap="RdYlGn_r", s=50, alpha=0.75, edgecolors="none")
axes[0].plot([1, len(df)], [1, len(df)], "k--", lw=0.8, alpha=0.4, label="Perfect agreement")
plt.colorbar(sc, ax=axes[0], label="Rank difference")
axes[0].set_xlabel("LRP rank")
axes[0].set_ylabel("IG rank")
axes[0].set_title(f"Layer Ranking Agreement (ρ={corr:.3f})\nDiagonal = full agreement")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.2)

axes[1].hist(df["rank_diff"], bins=20, color="#546E7A", alpha=0.85, edgecolor="white")
axes[1].set_xlabel("Rank difference |LRP_rank − IG_rank|")
axes[1].set_ylabel("Number of layers")
axes[1].set_title("Rank Difference Distribution")
axes[1].grid(axis="y", alpha=0.3)

plt.suptitle("LRP vs IG — Layer Ranking Comparison", fontsize=12, y=1.02)
plt.tight_layout()
plt.show()

# ── 3. Per-neuron detail for the most important layer ─────────────────────────
top_layer = df.iloc[0]["Layer"]
lrp_n = importance_lrp[top_layer].cpu().float().numpy()
ig_n  = importance_ig[top_layer].cpu().float().numpy()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, (method, neurons, color) in zip(axes, [
    ("LRP", lrp_n, "#1565C0"),
    ("IG",  ig_n,  "#BF360C"),
]):
    ax.bar(range(len(neurons)), np.abs(neurons), color=color, alpha=0.75, width=1.0)
    top5 = np.argsort(np.abs(neurons))[-5:]
    for idx in top5:
        ax.bar(idx, np.abs(neurons[idx]), color="gold", alpha=1.0, width=1.0,
               label="top-5" if idx == top5[-1] else None)
    ax.set_xlabel("Neuron index")
    ax.set_ylabel("|Importance|")
    ax.set_title(f"{method}  —  {'.'.join(top_layer.split('.')[-2:])}")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle(f"Per-Neuron Importance: {top_layer}", fontsize=10, y=1.02)
plt.tight_layout()
plt.show()

print(f"\nTop 5 neurons (LRP)  |  {top_layer}")
for i, idx in enumerate(np.argsort(np.abs(lrp_n))[-5:][::-1], 1):
    print(f"  {i}. neuron[{idx:>4}]  {lrp_n[idx]:+.4f}")

"""## 8. Save, Load & Downstream Use"""

# Scores were auto-saved via save_path= above.
# Format: Dict[layer_name, Tensor[neurons]] — load directly into any pruning pipeline.

print("\n" + "="*70)
print("SAVE, LOAD & DOWNSTREAM USE")
print("="*70)

loaded = torch.load("lrp_importance.pt")
print(f"\nLoaded lrp_importance.pt  —  {len(loaded)} layers")
print(f"  Example: {next(iter(loaded.keys()))}  →  {tuple(next(iter(loaded.values())).shape)}")

# Pruning candidate analysis
PRUNE_THRESHOLD = 0.01
print(f"\nPruning candidates  (|importance| < {PRUNE_THRESHOLD}):")
print(f"  {'Layer':<58} {'Neurons':>7}  {'Prunable':>8}  {'%':>5}")
print(f"  " + "-" * 84)
for name, scores in sorted(
    importance_lrp.items(),
    key=lambda x: x[1].abs().sum().item(), reverse=True
)[:8]:
    n_all   = scores.numel()
    n_prune = (scores.abs() < PRUNE_THRESHOLD).sum().item()
    pct     = 100 * n_prune / n_all
    short   = ".".join(name.split(".")[-4:])
    print(f"  {short:<58} {n_all:>7}  {n_prune:>8}  {pct:>4.1f}%")

print(f"""
Usage in a pruning pipeline:

    importance = torch.load("lrp_importance.pt")
    # importance: Dict[layer_name → Tensor[neurons]]

    for name, module in model.named_modules():
        if name in importance:
            scores = importance[name]          # Tensor[out_neurons]
            mask   = scores.abs() > threshold  # keep high-importance neurons
            # apply mask to prune module weights
""")

