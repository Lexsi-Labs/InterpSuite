# -*- coding: utf-8 -*-
"""InterpSuite — GenerationAttributor: Source-to-Target Attribution (GPT-2)

GenerationAttributor builds a [src_len × tgt_len] attribution matrix that shows
how much each input (source) token influences each generated (target) token.
This is the InterpSuite equivalent of Inseq's src→tgt analysis — implemented
entirely in PyTorch with no external interpretability dependencies.

Five attribution methods are supported:

  Method                  Approach                    Speed
  ──────────────────────  ─────────────────────────── ──────
  integrated_gradients    Path-integral gradients      ●●●○○
  saliency                Gradient magnitude           ●●●●●
  input_x_gradient        Gradient × input             ●●●●●
  attention               Raw attention weights        ●●●●●  (no gradients)
  value_zeroing           Perturbation-based           ●●●○○  (Ferrando 2022)

    attr = GenerationAttributor(model, tokenizer, method="integrated_gradients",
                                max_new_tokens=5)
    raw  = attr.explain("The capital of France is")
    mat  = get_attribution_matrix(raw)   # Tensor[src_len, tgt_len]
"""

"""## 1. Installation"""

USERNAME = "Lexsi-Labs"
REPO = "interpsuite"
BRANCH = "main"

REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}

"""## 2. Imports"""

import torch
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from transformers import AutoTokenizer, AutoModelForCausalLM
from interpsuite import (
    GenerationAttributor,
    get_attribution_matrix,
    src_tgt_dataframe,
    GENERATION_METHODS,
)

warnings.filterwarnings("ignore")

plt.rcParams.update({"figure.dpi": 120, "font.size": 10})

print(f"Available methods ({len(GENERATION_METHODS)}):")
for m in sorted(GENERATION_METHODS):
    print(f"  • {m}")

"""## 3. Load Model & Preview Generation"""

# distilgpt2 requires no HF token and runs on a free Colab T4 GPU.
# Any AutoModelForCausalLM works — swap MODEL_NAME for Llama, Mistral, etc.

MODEL_NAME     = "distilgpt2"
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 5

print(f"\nLoading {MODEL_NAME}  (device: {DEVICE})...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
# eager attention: the "attention" method needs the model to return its attention weights
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, attn_implementation="eager").eval().to(DEVICE)
print(f"{MODEL_NAME}  —  {sum(p.numel() for p in model.parameters()):,} parameters")

PROMPT = "The capital of France is"
enc = tokenizer(PROMPT, return_tensors="pt").to(DEVICE)
with torch.no_grad():
    gen_ids = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
generated_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)

print(f"\nPrompt:    \"{PROMPT}\"")
print(f"Generated: \"{generated_text}\"")

"""## 4. Run All Methods"""

# Each method produces the same [src_len × tgt_len] attribution matrix.
# We run all five so they can be compared directly on the same prompt.

print("\n" + "="*70)
print("RUNNING ALL METHODS")
print("="*70)

METHODS = [
    ("integrated_gradients", {"n_steps": 20}),
    ("saliency",             {}),
    ("input_x_gradient",     {}),
    ("attention",            {}),
    ("value_zeroing",        {}),
]

results = {}
for method_name, cfg in METHODS:
    attr = GenerationAttributor(
        model, tokenizer,
        method=method_name,
        max_new_tokens=MAX_NEW_TOKENS,
        method_config=cfg,
    )
    print(f"\nRunning {method_name}...", end=" ", flush=True)
    raw = attr.explain(PROMPT)
    mat = get_attribution_matrix(raw)
    results[method_name] = {"raw": raw, "mat": mat}
    print(f" matrix {tuple(mat.shape)}")

# Extract token labels from the IG run (same for all methods)
src_toks = results["integrated_gradients"]["raw"].metadata["src_tokens"]
tgt_toks = results["integrated_gradients"]["raw"].metadata["tgt_tokens"]

print(f"\nSource tokens ({len(src_toks)}): {src_toks}")
print(f"Target tokens ({len(tgt_toks)}): {tgt_toks}")

# Show IG's attribution table + generation probabilities
df_ig = src_tgt_dataframe(
    results["integrated_gradients"]["raw"],
    src_tokens=src_toks, tgt_tokens=tgt_toks,
)
print(f"\nIG attribution matrix (rows=source, cols=generated):")
print(df_ig.round(3).to_string())

probs = [s["probability"] for s in results["integrated_gradients"]["raw"].metadata["step_metadata"]]
print(f"\nPer-step generation probabilities: {[round(p, 3) for p in probs]}")

"""## 5. Attribution Matrix Heatmaps"""

# Each heatmap shows [src_len × tgt_len].
# Columns are normalised independently so colour reflects relative influence
# within each target token — making sparse methods (attention, value_zeroing)
# visually comparable to dense gradient methods.

print("\n" + "="*70)
print("ATTRIBUTION MATRIX HEATMAPS")
print("="*70)

DISPLAY_METHODS = [
    ("Integrated Gradients", "integrated_gradients"),
    ("Saliency",             "saliency"),
    ("Attention",            "attention"),
    ("Value Zeroing",        "value_zeroing"),
]

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes = axes.flatten()

for ax, (label, key) in zip(axes, DISPLAY_METHODS):
    mat_np  = results[key]["mat"].float().cpu().numpy()
    col_max = np.abs(mat_np).max(axis=0, keepdims=True) + 1e-8
    mat_norm = mat_np / col_max   # per-column normalisation

    sns.heatmap(
        mat_norm,
        ax=ax,
        xticklabels=tgt_toks,
        yticklabels=src_toks,
        cmap="RdBu_r",
        center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "normalised attribution"},
    )
    ax.set_title(label, fontsize=12)
    ax.set_xlabel("Generated token")
    ax.set_ylabel("Source token")

plt.suptitle(f"Source → Target Attribution  |  \"{PROMPT}\"", fontsize=13, y=1.01)
plt.tight_layout()
plt.show()
print("Heatmaps shown")

"""## 6. Total Source-Token Influence"""

# Collapse each attribution matrix along the target axis to get a single
# importance score per source token — which words in the prompt drove generation?

print("\n" + "="*70)
print("TOTAL SOURCE-TOKEN INFLUENCE")
print("="*70)

def source_influence(mat: torch.Tensor) -> np.ndarray:
    m = mat.float().cpu().numpy()
    tot = np.abs(m).sum(axis=1)
    return tot / (tot.sum() + 1e-8)

fig, axes = plt.subplots(1, len(DISPLAY_METHODS), figsize=(16, 4))

for ax, (label, key) in zip(axes, DISPLAY_METHODS):
    inf = source_influence(results[key]["mat"])
    colors = plt.cm.Blues(inf / inf.max())
    bars = ax.barh(range(len(src_toks)), inf, color=colors, alpha=0.9)
    ax.set_yticks(range(len(src_toks)))
    ax.set_yticklabels(src_toks, fontsize=9)
    ax.set_xlabel("Relative influence")
    ax.set_title(label, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, inf):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}", va="center", fontsize=7)

plt.suptitle("Which source tokens drove generation? (normalised, summed over target)",
             fontsize=11, y=1.02)
plt.tight_layout()
plt.show()
print("Source influence chart shown")

"""## 7. Cross-Method Comparison"""

# Pairwise Spearman correlation on source-token rankings.
# High ρ means methods agree on which words mattered most.

print("\n" + "="*70)
print("CROSS-METHOD COMPARISON")
print("="*70)

method_keys  = [k for _, k in DISPLAY_METHODS]
method_labels = [l for l, _ in DISPLAY_METHODS]
inf_vecs = {k: source_influence(results[k]["mat"]) for k in method_keys}

# Comparison table
comp_df = pd.DataFrame(
    {label: np.round(inf_vecs[key], 3) for label, key in DISPLAY_METHODS},
    index=src_toks,
)
comp_df.index.name = "Source token"
print("\nNormalised source-token importance per method:")
print(comp_df.to_string())

# Pairwise Spearman matrix
n = len(method_keys)
corr_mat = np.eye(n)
for i in range(n):
    for j in range(n):
        if i != j:
            corr_mat[i, j], _ = spearmanr(inf_vecs[method_keys[i]],
                                           inf_vecs[method_keys[j]])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Correlation heatmap
sns.heatmap(
    corr_mat,
    ax=axes[0],
    annot=True, fmt=".2f",
    cmap="RdYlGn", vmin=-1, vmax=1, center=0,
    xticklabels=method_labels, yticklabels=method_labels,
    cbar_kws={"label": "Spearman ρ"},
    linewidths=0.5,
)
axes[0].set_title("Cross-Method Agreement\n(source-token rankings)")

# All methods on same bar chart for visual comparison
bar_width = 0.18
x = np.arange(len(src_toks))
colors_list = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A"]
for i, (label, key) in enumerate(DISPLAY_METHODS):
    axes[1].bar(x + i * bar_width, inf_vecs[key],
                bar_width, label=label, color=colors_list[i], alpha=0.85)
axes[1].set_xticks(x + bar_width * 1.5)
axes[1].set_xticklabels(src_toks, rotation=30, ha="right")
axes[1].set_ylabel("Relative influence")
axes[1].set_title("Source-Token Importance by Method")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.3)

plt.suptitle("Cross-Method Analysis", fontsize=12, y=1.02)
plt.tight_layout()
plt.show()

print(f"\nPairwise Spearman ρ:")
for i, a in enumerate(method_labels):
    for j, b in enumerate(method_labels):
        if i < j:
            print(f"  {a:<24}  vs  {b:<24}  ρ={corr_mat[i,j]:.3f}")

"""## 8. Input × Gradient"""

# input_x_gradient is the fastest gradient method (single backward pass,
# no integration steps). Shown separately to demonstrate it works identically
# to the other methods — same matrix, same API.

print("\n" + "="*70)
print("INPUT × GRADIENT  —  fastest gradient method")
print("="*70)

mat_gxi = results["input_x_gradient"]["mat"]
df_gxi  = src_tgt_dataframe(
    results["input_x_gradient"]["raw"],
    src_tokens=src_toks, tgt_tokens=tgt_toks,
)
print(f"\nMatrix shape: {tuple(mat_gxi.shape)}")
print(df_gxi.round(3).to_string())

fig, ax = plt.subplots(figsize=(7, 5))
mat_np  = mat_gxi.float().cpu().numpy()
mat_norm = mat_np / (np.abs(mat_np).max(axis=0, keepdims=True) + 1e-8)
sns.heatmap(mat_norm, ax=ax, xticklabels=tgt_toks, yticklabels=src_toks,
            cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", linewidths=0.5,
            cbar_kws={"label": "normalised attribution"})
ax.set_title("Input × Gradient")
ax.set_xlabel("Generated token")
ax.set_ylabel("Source token")
plt.tight_layout()
plt.show()
print("Input × Gradient heatmap shown")

"""## 9. Summary"""

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"""
Model:          {MODEL_NAME}
Prompt:         \"{PROMPT}\"
Generated:      {tgt_toks}
Matrix shape:   [{len(src_toks)} × {len(tgt_toks)}]  (src × tgt)

Methods demonstrated:
  integrated_gradients   path-integral gradients (n_steps=20)
  saliency               gradient magnitude
  input_x_gradient       gradient × embedding
  attention              raw attention weights (no gradients)
  value_zeroing          value-vector perturbation (Ferrando 2022)

Key API:
  attr = GenerationAttributor(model, tokenizer, method="...", max_new_tokens=N)
  raw  = attr.explain(prompt)
  mat  = get_attribution_matrix(raw)                               # Tensor[src, tgt]
  df   = src_tgt_dataframe(raw, src_tokens, tgt_tokens)   # readable DataFrame

Switch model:  Replace MODEL_NAME with any AutoModelForCausalLM checkpoint.
No HF token required for: distilgpt2, gpt2, gpt2-medium.
""")
