# -*- coding: utf-8 -*-
"""InterpSuite — LRP: Single-Token Attribution (GPT-2)

Layer-wise Relevance Propagation (LRP) explains model predictions by
decomposing the output logit into per-input-token relevance scores — with a
strict conservation property: the sum of token relevances equals the target logit.

This notebook explains why the model predicted a specific next token:
  Output: one signed relevance score per input token.
  Conservation: sum(relevances) ≈ target logit.

GPT-2 specifics:
  - No model wrapper needed: LXT backend handles logits unpacking,
    inputs_embeds routing, and use_cache=False automatically.
  - float32 by default: GPT-2 loads in float32, compatible with LXT FX tracing.
  - GPT-2 often produces negative target logits (low-confidence model):
      Negative logit → negative relevances are expected and correct —
      they reveal model uncertainty, not an error in LRP.
  - For sequential (multi-token) attribution, use the sequential colab.
"""

"""## 1. Installation"""

USERNAME = "Lexsi-Labs"
REPO     = "interpsuite"
BRANCH   = "main"

REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}

"""## 2. Imports & Configuration"""

import os
import torch
import numpy as np
import warnings
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import MaxLogitTarget
from interpsuite.core.methods.relevance import LRPMethod
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", message="already patched")
warnings.filterwarnings("ignore", message="Failed to patch")
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

plt.rcParams.update({"figure.dpi": 120, "font.size": 10})

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_NAME = "gpt2"
PROMPT     = "The capital of France is"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

"""## 3. Model"""

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id
print("Tokenizer loaded")

# No wrapper needed — LXT backend handles logits unpacking, inputs_embeds
# routing, and use_cache=False automatically for GPT-2.
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE).eval()
print(f"Model loaded")
print(f"  Dtype:  {next(model.parameters()).dtype}")
print(f"  Device: {next(model.parameters()).device}")

"""## 4. Input & Prediction"""

print(f"\nPrompt: \"{PROMPT}\"")

inputs = tokenizer(
    PROMPT, return_tensors="pt",
    padding=True, truncation=True, max_length=128,
)
inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
input_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

print(f"Tokens ({len(input_tokens)}): {input_tokens}")

with torch.no_grad():
    logits_last   = model(**inputs).logits[0, -1, :].float()
    pred_token_id = logits_last.argmax().item()
    pred_token    = tokenizer.decode([pred_token_id])
    pred_prob     = torch.softmax(logits_last, dim=-1)[pred_token_id].item()
    pred_logit    = logits_last[pred_token_id].item()

print(f"\nPredicted next token: '{pred_token}'")
print(f"  Probability: {pred_prob:.4f}  |  Logit: {pred_logit:.4f}")

top5_probs, top5_ids = torch.topk(torch.softmax(logits_last, dim=-1), 5)
print("\nTop 5 predictions:")
for i, (tid, prob) in enumerate(zip(top5_ids, top5_probs), 1):
    lv = logits_last[tid].item()
    print(f"  {i}. '{tokenizer.decode([tid.item()])}' → prob={prob.item():.4f}  logit={lv:.4f}")

target_spec = MaxLogitTarget()

"""## 5. LRP Attribution"""

print("\n" + "="*70)
print(f"SINGLE-TOKEN ATTRIBUTION  (predicting '{pred_token}')")
print("="*70)
print(f"  LRP decomposes the target logit into per-token relevance scores.\n")

# verbose=True shows LXT monkey-patching info on first run
method = LRPMethod(config={"verbose": True, "return_layer_wise": True})

run = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec,
    method=method, task_type="generation", seed=42,
)

print("Running LRP (LXT backend)...")
results = run.execute()

raw       = results["raw"]
canonical = results["canonical"]

print(f"\nLRP complete")
print(f"  Method:        {raw.method_name}")
print(f"  Backend:       {raw.metadata.get('backend', 'N/A')}")
print(f"  Architecture:  {raw.metadata.get('architecture', 'N/A')}")
print(f"  Target scalar: {raw.target_scalar_value:.4f}")
print(f"  Feature space: {canonical.feature_space}")
print(f"  Provenance:    {canonical.provenance}")
print(f"  Duration:      {results['resource_usage']['duration_sec']:.3f}s")
print(f"  Peak CPU RAM:  {results['resource_usage']['peak_cpu_ram_gb']:.2f} GB")
print(f"  Peak GPU VRAM: {results['resource_usage']['peak_gpu_vram_gb']:.2f} GB")

if raw.target_scalar_value < 0:
    print(f"\n  Note: target logit is NEGATIVE ({raw.target_scalar_value:.2f})")
    print(f"  → Model has LOW CONFIDENCE in its prediction")
    print(f"  → Negative relevances are expected and correct")
else:
    print(f"\n  Note: target logit is POSITIVE ({raw.target_scalar_value:.2f})")
    print(f"  → Model has HIGHER CONFIDENCE in its prediction")
    print(f"  → Expect more positive relevances supporting the prediction")

# Token-level relevances
attr = canonical.values.float().cpu().numpy()
if attr.ndim == 2:
    attr = attr[0]

"""## 6. Token Relevances & Visualization"""

print("\n" + "="*70)
print(f"TOKEN RELEVANCES  (explaining '{pred_token}')")
print("="*70)

abs_max = np.abs(attr).max() + 1e-8
for tok, score in zip(input_tokens, attr):
    bar_len = int(abs(score) / abs_max * 20)
    bar     = "█" * bar_len + "░" * (20 - bar_len)
    sign    = "+" if score >= 0 else ""
    print(f"  {tok:>20s}  {sign}{score:.4f}  {bar}")

print(f"\nTop 5 most relevant (supporting prediction):")
for idx in attr.argsort()[-5:][::-1]:
    print(f"  {input_tokens[idx]:>20} : {attr[idx]:+.4f}")

print(f"\nTop 5 least relevant (most suppressing):")
for idx in attr.argsort()[:5]:
    print(f"  {input_tokens[idx]:>20} : {attr[idx]:+.4f}")

print(f"\nAll tokens sorted by absolute relevance:")
print(f"  {'Rank':<5}  {'Token':<22}  {'Relevance':<14}  Direction")
print(f"  " + "-" * 58)
for i, (tok, score) in enumerate(
    sorted(zip(input_tokens, attr), key=lambda x: abs(x[1]), reverse=True), 1
):
    print(f"  {i:<5}  {tok:<22}  {score:+.4f}          {'supporting' if score > 0 else 'suppressing'}")

# ── Visualization ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 4))
colors = ["#1565C0" if s >= 0 else "#B71C1C" for s in attr]
ax.barh(range(len(input_tokens)), attr, color=colors, alpha=0.85)
ax.set_yticks(range(len(input_tokens)))
ax.set_yticklabels(input_tokens, fontsize=10)
ax.axvline(0, color="black", linewidth=0.6)
ax.set_xlabel("Relevance score")
ax.set_title(
    f"Single-Token Relevances: predicting '{pred_token}'\n"
    f"LRP · GPT-2 · LXT backend\n"
    "Blue = supporting prediction  |  Red = suppressing prediction"
)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()
print("Relevance bar chart shown")

"""## 7. Layer-Wise Analysis"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS")
print("="*70)

print(f"\nLayer-wise tracking:")
print(f"  Linear/Conv/Embedding: {raw.metadata.get('linear_layers', 'N/A')}")
print(f"  All layers:            {raw.metadata.get('all_layers', 'N/A')}")

print("\n>>> Compact view (all layers):")
raw.print_layer_wise_info_compact()

print("\n>>> Comprehensive summary:")
raw.print_layer_wise_summary()

print("\n>>> Programmatic access:")

neuron_scores = raw.get_neuron_scores(aggregate="mean")
print(f"\n  get_neuron_scores()          → {len(neuron_scores)} layers (all tracked)")
if neuron_scores:
    ex = next(iter(neuron_scores))
    print(f"  Example — {ex}: shape={tuple(neuron_scores[ex].shape)}")

prunable = raw.get_prunable_neuron_scores()
print(f"\n  get_prunable_neuron_scores() → {len(prunable)} layers (Linear, Conv2d, Embedding)")
if prunable:
    ex = next(iter(prunable))
    print(f"  Example — {ex}: shape={tuple(prunable[ex].shape)}")
    print(f"  → Use for neuron-level pruning")

layer_scores = raw.get_layer_scores()
top5_layers  = sorted(layer_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
print(f"\n  get_layer_scores() — top 5:")
for name, score in top5_layers:
    print(f"    {score:+.6f}  {name}")

neuron_data = raw.metadata.get("layer_wise_neuron_relevance", {})
print(f"\n  Full neuron-level tensors: {len(neuron_data)} layers")
if neuron_data:
    ex = next(iter(neuron_data))
    t  = neuron_data[ex]
    print(f"  Example — {ex}: shape={tuple(t.shape)}  [batch, seq, neurons]")
    print(f"  → Use for neuron pruning, quantization sensitivity")

"""## 8. Evaluation"""

print("\n" + "="*70)
print("EVALUATION")
print("="*70)

eval_config = {
    "sanity_checks": {"numeric_validity": True, "sensitivity": True, "randomization": False},
    "faithfulness":  {"deletion_curve": False, "insertion_curve": False,
                      "loo_correlation": True, "loo_batch_size": 8},
    "stability":     {"enabled": True, "num_seeds": 3, "base_seed": 42},
}

def method_fn(m, inp):
    return ExplanationRun(
        model=m, inputs=inp, target_spec=target_spec,
        method=LRPMethod(config={"verbose": False}),
        task_type="generation", seed=None,
    ).execute()["canonical"]

print("\nRunning evaluation (sanity · LOO · stability)...")
metrics = run_comprehensive_evaluation(
    result=results, model=model, inputs=inputs,
    task_type="generation", config=eval_config,
    tokenizer=tokenizer, method_fn=method_fn,
)
display_evaluation_results(metrics, "generation")

print("\n" + "="*70)
print("LRP TEXT GENERATION — GPT-2 COMPLETE")
print("="*70)
print(f"\nPrompt:    \"{PROMPT}\"")
print(f"Predicted: '{pred_token}'  (prob={pred_prob:.4f})")
print(f"\nSource tokens: {len(input_tokens)}")
print(f"Backend: LXT (GPT-2, no model wrapper required)")
