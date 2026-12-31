# -*- coding: utf-8 -*-
"""InterpSuite — Integrated Gradients: Single-Token & Sequential Attribution (Gemma 3 4B)

Integrated Gradients explains model predictions by integrating gradients along a
straight-line path from a zero baseline to the actual embedding input.

This notebook demonstrates two complementary use cases:

  PART A — Single-Token Attribution
    Explains why the model predicted a specific next token.
    Output: one attribution score per input token.

  PART B — Sequential Attribution
    Explains each generated token independently, producing a
    [src_len × tgt_len] attribution matrix — one column per generated token.
    Output: matrix showing how each input token influenced each output token.

Gemma 3 specifics (all handled automatically by InterpSuite):
  - Zero-vector baseline  (Gemma3TextScaledWordEmbedding rejects pad token 0)
  - inputs_embeds routing via _forward_with_embeds_support()
  - use_cache=False injected in the IG integration loop
  - bfloat16 is fine — IG uses standard PyTorch autograd, no FX tracing
  - No model wrapper needed — load directly with AutoModelForCausalLM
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
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM
from interpsuite.core.run import ExplanationRun
from interpsuite.core.generation import GenerationConfig
from interpsuite.core.target import MaxLogitTarget
from interpsuite.core.methods.gradient import IntegratedGradients
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results

warnings.filterwarnings("ignore")
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

plt.rcParams.update({"figure.dpi": 120, "font.size": 10})

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_NAME     = "google/gemma-3-4b-it"
PROMPT         = "The capital of France is"
N_STEPS        = 50    # IG integration steps per token  (20 = fast, 50 = standard)
N_GEN_TOKENS   = 3     # tokens to generate in sequential attribution
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

"""## 3. Hugging Face Token & Model"""

# Gemma 3 is a gated model — you must accept the licence before loading.
# Steps:
#   1. Go to https://huggingface.co/google/gemma-3-4b-it and click 'Agree and access'
#   2. Get a token from https://huggingface.co/settings/tokens
#   3. Paste it below

HF_TOKEN = None   # replace with: HF_TOKEN = "hf_..."

if HF_TOKEN is None:
    print(" HF_TOKEN is not set — fill it in above before continuing.")
else:
    print("HF_TOKEN is set")

print(f"\nLoading {MODEL_NAME}...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token     = tokenizer.eos_token
    tokenizer.pad_token_id  = tokenizer.eos_token_id
print("Tokenizer loaded")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="cuda",
    torch_dtype=torch.bfloat16,
    token=HF_TOKEN,
).eval()
print(f"Model loaded")
print(f"  Dtype:  {next(model.parameters()).dtype}")
print(f"  Device: {next(model.parameters()).device}")

"""## 4. Input & Prediction"""

print(f"\nPrompt: \"{PROMPT}\"")

inputs = tokenizer(
    PROMPT, return_tensors="pt",
    padding=False, truncation=True, max_length=128,
)
inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
input_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

print(f"Tokens ({len(input_tokens)}): {input_tokens}")

with torch.no_grad():
    logits_last = model(**inputs).logits[0, -1, :].float()
    pred_token_id = logits_last.argmax().item()
    pred_token    = tokenizer.decode([pred_token_id])
    pred_prob     = torch.softmax(logits_last, dim=-1)[pred_token_id].item()
    pred_logit    = logits_last[pred_token_id].item()

print(f"\nPredicted next token: '{pred_token}'")
print(f"  Probability: {pred_prob:.4f}  |  Logit: {pred_logit:.4f}")

top5_probs, top5_ids = torch.topk(torch.softmax(logits_last, dim=-1), 5)
print("\nTop 5 predictions:")
for i, (tid, prob) in enumerate(zip(top5_ids, top5_probs), 1):
    print(f"  {i}. '{tokenizer.decode([tid.item()])}' → {prob.item():.4f}")

target_spec = MaxLogitTarget()

# ══════════════════════════════════════════════════════════════════════════════
# PART A — SINGLE-TOKEN ATTRIBUTION
# Explains why the model predicted '{pred_token}' given the prompt.
# ══════════════════════════════════════════════════════════════════════════════

"""## 5. Part A - Single-Token Attribution"""

print("\n" + "="*70)
print(f"PART A — SINGLE-TOKEN ATTRIBUTION  (predicting '{pred_token}')")
print("="*70)
print(f"  IG integrates gradients over {N_STEPS} steps from a zero baseline.")
print(f"  Output: one attribution score per input token.\n")

method_single = IntegratedGradients(config={
    "n_steps": N_STEPS,
    "return_layer_wise": True,
})

run_single = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec,
    method=method_single, task_type="generation", seed=42,
)

print(f"Running IG ({N_STEPS} steps)...")
results_single = run_single.execute()

raw_single      = results_single["raw"]
canonical_single = results_single["canonical"]

print(f"\nIG complete")
print(f"  Method:          {raw_single.method_name}")
print(f"  Steps:           {raw_single.metadata.get('n_steps')}")
print(f"  Target scalar:   {raw_single.target_scalar_value:.4f}")
print(f"  Feature space:   {canonical_single.feature_space}")
print(f"  Provenance:      {canonical_single.provenance}")
print(f"  Duration:        {results_single['resource_usage']['duration_sec']:.3f}s")
print(f"  Peak CPU RAM:    {results_single['resource_usage']['peak_cpu_ram_gb']:.2f} GB")
print(f"  Peak GPU VRAM:   {results_single['resource_usage']['peak_gpu_vram_gb']:.2f} GB")

if raw_single.target_scalar_value < 0:
    print(f"\n  Note: negative target logit ({raw_single.target_scalar_value:.2f})")
    print(f"  → Model is uncertain; negative attributions are expected and correct.")

# Token-level attributions
attr_single = canonical_single.values.float().cpu().numpy()
if attr_single.ndim == 2:
    attr_single = attr_single[0]

"""## 6. Part A - Token Attributions & Visualization"""

print("\n" + "="*70)
print(f"TOKEN ATTRIBUTIONS  (explaining '{pred_token}')")
print("="*70)

abs_max = np.abs(attr_single).max() + 1e-8
for tok, score in zip(input_tokens, attr_single):
    bar_len = int(abs(score) / abs_max * 20)
    bar     = "█" * bar_len + "░" * (20 - bar_len)
    sign    = "+" if score >= 0 else ""
    print(f"  {tok:>20s}  {sign}{score:.4f}  {bar}")

# Sorted token table
print(f"\nSorted by absolute attribution:")
print(f"  {'Rank':<5}  {'Token':<22}  {'Attribution':<14}  Direction")
print(f"  " + "-" * 56)
for i, (tok, score) in enumerate(
    sorted(zip(input_tokens, attr_single), key=lambda x: abs(x[1]), reverse=True), 1
):
    direction = "supporting" if score > 0 else "suppressing"
    print(f"  {i:<5}  {tok:<22}  {score:+.4f}          {direction}")

# ── Visualization ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 4))
colors = ["#1565C0" if s >= 0 else "#B71C1C" for s in attr_single]
ax.barh(range(len(input_tokens)), attr_single, color=colors, alpha=0.85)
ax.set_yticks(range(len(input_tokens)))
ax.set_yticklabels(input_tokens, fontsize=10)
ax.axvline(0, color="black", linewidth=0.6)
ax.set_xlabel("Attribution score")
ax.set_title(
    f"Single-Token Attribution: predicting '{pred_token}'\n"
    f"Integrated Gradients · Gemma 3 4B · {N_STEPS} steps\n"
    "Blue = supporting prediction  |  Red = suppressing prediction"
)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()
print("Attribution bar chart shown")

"""## 7. Part A - Layer-Wise Analysis"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS  (single-token run)")
print("="*70)

print(f"\nLayer-wise tracking:")
print(f"  Linear/Conv/Embedding: {raw_single.metadata.get('linear_layers', 'N/A')}")
print(f"  All layers:            {raw_single.metadata.get('all_layers', 'N/A')}")

print("\n>>> Compact view (all layers):")
raw_single.print_layer_wise_info_compact()

print("\n>>> Comprehensive summary:")
raw_single.print_layer_wise_summary()

print("\n>>> Programmatic access:")

neuron_scores = raw_single.get_neuron_scores()
print(f"\n  get_neuron_scores()          → {len(neuron_scores)} layers (all tracked)")
if neuron_scores:
    ex = next(iter(neuron_scores))
    print(f"  Example — {ex}: shape={tuple(neuron_scores[ex].shape)}")

prunable = raw_single.get_prunable_neuron_scores()
print(f"\n  get_prunable_neuron_scores() → {len(prunable)} layers (Linear, Conv2d, Embedding)")
if prunable:
    ex = next(iter(prunable))
    print(f"  Example — {ex}: shape={tuple(prunable[ex].shape)}")
    print(f"  → Use for neuron-level pruning")

layer_scores = raw_single.get_layer_scores()
top5_layers  = sorted(layer_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
print(f"\n  get_layer_scores() — top 5:")
for name, score in top5_layers:
    print(f"    {score:+.6f}  {name}")

neuron_data = raw_single.metadata.get("layer_wise_neuron_relevance", {})
print(f"\n  Full neuron-level tensors: {len(neuron_data)} layers")
if neuron_data:
    ex = next(iter(neuron_data))
    t  = neuron_data[ex]
    print(f"  Example — {ex}: shape={tuple(t.shape)}  [batch, seq, neurons]")
    print(f"  → Use for neuron pruning, quantization sensitivity")

"""## 8. Part A - Evaluation"""

print("\n" + "="*70)
print("EVALUATION  (single-token)")
print("="*70)

eval_config_single = {
    "sanity_checks": {"numeric_validity": True, "sensitivity": True, "randomization": False},
    "faithfulness":  {"deletion_curve": False, "insertion_curve": False,
                      "loo_correlation": True, "loo_batch_size": 8},
    "stability":     {"enabled": True, "num_seeds": 3, "base_seed": 42},
}

def method_fn_single(m, inp):
    return ExplanationRun(
        model=m, inputs=inp, target_spec=target_spec,
        method=IntegratedGradients(config={"n_steps": N_STEPS}),
        task_type="generation", seed=None,
    ).execute()["canonical"]

print("\nRunning evaluation (sanity · LOO · stability)...")
metrics_single = run_comprehensive_evaluation(
    result=results_single, model=model, inputs=inputs,
    task_type="generation", config=eval_config_single,
    tokenizer=tokenizer, method_fn=method_fn_single,
)
display_evaluation_results(metrics_single, "generation")

# ══════════════════════════════════════════════════════════════════════════════
# PART B — SEQUENTIAL ATTRIBUTION
# Generates N tokens and explains each one — building an [src × tgt] matrix.
# ══════════════════════════════════════════════════════════════════════════════

"""## 9. Part B - Sequential Attribution"""

print("\n" + "="*70)
print(f"PART B — SEQUENTIAL ATTRIBUTION  ({N_GEN_TOKENS} generated tokens)")
print("="*70)
print(f"  Prompt: \"{PROMPT}\"")
print(f"  Generating {N_GEN_TOKENS} tokens with IG ({N_STEPS} steps) at each step.")
print(f"  Total passes: {N_GEN_TOKENS} × {N_STEPS} = {N_GEN_TOKENS * N_STEPS}\n")

gen_config = GenerationConfig(max_new_tokens=N_GEN_TOKENS)

method_seq = IntegratedGradients(config={
    "n_steps": N_STEPS,
    "return_layer_wise": False,
})

run_seq = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec,
    method=method_seq, task_type="generation",
    tokenizer=tokenizer, generation_config=gen_config, seed=42,
)

print("Running sequential IG...")
results_seq = run_seq.execute()

raw_seq       = results_seq["raw"]
canonical_seq = results_seq["canonical"]

attr_matrix   = canonical_seq.values.float().cpu().numpy()   # [n_input, n_generated]
n_input, n_generated = attr_matrix.shape

step_metadata    = raw_seq.metadata["step_metadata"]
output_tokens    = [s["token_text"] for s in step_metadata]

print(f"\nSequential IG complete")
print(f"  Generated text:      '{raw_seq.metadata['generated_text']}'")
print(f"  Attribution matrix:  {attr_matrix.shape}  [src={n_input} × tgt={n_generated}]")
print(f"  Duration:            {results_seq['resource_usage']['duration_sec']:.2f}s")

print(f"\nGenerated tokens:")
for i, step_info in enumerate(step_metadata):
    print(f"  Step {i}: '{step_info['token_text']}'  "
          f"(target scalar: {step_info.get('target_scalar_value', 0):.4f})")

"""## 10. Part B - Attribution Matrix Heatmap"""

print("\n" + "="*70)
print("ATTRIBUTION MATRIX HEATMAP")
print("="*70)

fig, ax = plt.subplots(figsize=(max(8, n_generated * 2 + 4), max(5, n_input * 0.7 + 2)))
sns.heatmap(
    attr_matrix,
    xticklabels=output_tokens,
    yticklabels=input_tokens,
    cmap="RdBu_r", center=0,
    annot=True, fmt=".3f",
    linewidths=0.5,
    ax=ax,
    cbar_kws={"label": "Attribution score"},
)
ax.set_xlabel("Generated token")
ax.set_ylabel("Source token")
ax.set_title(
    f"Sequential Attribution Matrix — IG · Gemma 3 4B\n"
    f"\"{PROMPT}\"\n"
    "Rows = source · Columns = generated · Red = positive · Blue = negative"
)
plt.tight_layout()
plt.show()
print("Attribution matrix heatmap shown")

"""## 11. Part B - Per-Step Analysis"""

print("\n" + "="*70)
print("PER-STEP ANALYSIS")
print("="*70)

step_consistency = []
for step in range(n_generated):
    col       = attr_matrix[:, step]
    step_info = step_metadata[step]
    top3_idx  = np.argsort(np.abs(col))[-3:][::-1]

    print(f"\nStep {step} → '{step_info['token_text']}'")
    print(f"  Target scalar: {step_info.get('target_scalar_value', 0):.4f}")
    print(f"  Attribution sum={col.sum():.4f}  mean={col.mean():.4f}  "
          f"range=[{col.min():.4f}, {col.max():.4f}]")
    print(f"  Top attributions:")
    for idx in top3_idx:
        print(f"    '{input_tokens[idx]}': {col[idx]:+.4f}")

    if step > 0:
        corr = np.corrcoef(attr_matrix[:, step - 1], col)[0, 1]
        step_consistency.append(corr)

if step_consistency:
    mean_corr = np.mean(step_consistency)
    print(f"\nStep-to-step consistency (Pearson r):")
    print(f"  Per-step: {[f'{c:.3f}' for c in step_consistency]}")
    print(f"  Mean:     {mean_corr:.3f}  ", end="")
    if mean_corr > 0.7:
        print("→ High — attribution patterns are stable across steps")
    elif mean_corr > 0.4:
        print("→ Moderate — some attribution drift between steps")
    else:
        print("→ Low — attributions change significantly step-to-step")

"""## 12. Part B - Attribution Evolution"""

print("\n" + "="*70)
print("ATTRIBUTION EVOLUTION")
print("="*70)
print("How each source-token's importance changes across generation steps.")

fig, ax = plt.subplots(figsize=(max(10, n_generated * 3), 5))
for i, tok in enumerate(input_tokens):
    ax.plot(range(n_generated), attr_matrix[i, :], marker="o", label=f"'{tok}'")

ax.set_xticks(range(n_generated))
ax.set_xticklabels([f"Step {i}\n'{t}'" for i, t in enumerate(output_tokens)])
ax.set_xlabel("Generation step")
ax.set_ylabel("Attribution score")
ax.set_title("Attribution Evolution Across Generation Steps\nIG · Gemma 3 4B")
ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
print("Attribution evolution chart shown")

"""## 13. Part B - Single vs Sequential Comparison"""

# Both explain the first generated token from the same prompt.
# High correlation confirms the two modes are internally consistent.

print("\n" + "="*70)
print("SINGLE-TOKEN  vs  SEQUENTIAL STEP 0  —  Consistency Check")
print("="*70)

seq_step0 = attr_matrix[:, 0]
corr      = np.corrcoef(attr_single, seq_step0)[0, 1]
print(f"\nCorrelation: {corr:.4f}  ", end="")
if corr > 0.95:
    print("→ High — implementations are consistent ")
elif corr > 0.8:
    print("→ Good — minor differences expected")
else:
    print("→ Low — potential implementation mismatch ")

print(f"\n  {'Token':<22}  {'Single':>10}  {'Sequential':>12}  {'|Diff|':>10}")
print(f"  " + "-" * 58)
for tok, sv, qv in zip(input_tokens, attr_single, seq_step0):
    print(f"  {str(tok):<22}  {sv:>+10.4f}  {qv:>+12.4f}  {abs(sv - qv):>10.4f}")

"""## 14. Part B - Sequential Layer-Wise Analysis"""

print("\n" + "="*70)
print("SEQUENTIAL LAYER-WISE ANALYSIS")
print("="*70)
print(f"Re-running with return_layer_wise=True (max_new_tokens=2 for speed).\n")

method_lw  = IntegratedGradients(config={"n_steps": N_STEPS, "return_layer_wise": True})
run_lw     = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec,
    method=method_lw, task_type="generation",
    tokenizer=tokenizer, generation_config=GenerationConfig(max_new_tokens=2), seed=42,
)
raw_lw = run_lw.execute()["raw"]

print(f"Sequential layer-wise IG complete")
print(f"  Generated text:          '{raw_lw.metadata['generated_text']}'")
print(f"  Attribution matrix:      {raw_lw.values['attribution_matrix'].shape}")
print(f"  Linear/Conv/Embedding:   {raw_lw.metadata.get('linear_layers', 'N/A')}")
print(f"  All layers tracked:      {raw_lw.metadata.get('all_layers', 'N/A')}")

if raw_lw.metadata.get("sequential_layer_wise"):
    seq_lw = raw_lw.metadata["sequential_layer_wise"]
    print(f"  Steps with layer data:   {len(seq_lw)}")

    print("\n>>> Compact view (aggregated across all steps):")
    raw_lw.print_layer_wise_info_compact()

    print("\n>>> Comprehensive summary:")
    raw_lw.print_layer_wise_summary()

    # Per-step programmatic access
    step0 = seq_lw[0]
    if step0.get("layer_wise_neuron_relevance"):
        ex_layer = next(iter(step0["layer_wise_neuron_relevance"]))
        ex_tensor = step0["layer_wise_neuron_relevance"][ex_layer]
        print(f"\n>>> Per-step access — step 0 example:")
        print(f"  Layer:  {ex_layer}")
        print(f"  Shape:  {tuple(ex_tensor.shape)}  [batch, seq_len, neurons]")

    # Aggregate neuron importance across all steps
    layer_importance = {}
    for step_data in seq_lw:
        for name, tensor in (step_data.get("layer_wise_neuron_relevance") or {}).items():
            if name not in layer_importance:
                layer_importance[name] = torch.zeros(
                    tensor.shape[-1], device=tensor.device, dtype=tensor.dtype
                )
            layer_importance[name] += tensor.abs().sum(dim=tuple(range(tensor.dim() - 1)))

    if layer_importance:
        top5 = sorted(
            {n: s.sum().item() for n, s in layer_importance.items()}.items(),
            key=lambda x: x[1], reverse=True,
        )[:5]
        print(f"\n>>> Top 5 layers (aggregated across steps):")
        for name, total in top5:
            print(f"  {total:.6f}  {name}")
else:
    print("No layer-wise data available.")

"""## 15. Part B - Evaluation"""

print("\n" + "="*70)
print("EVALUATION  (sequential)")
print("="*70)

eval_config_seq = {
    "sanity_checks": {"numeric_validity": True, "sensitivity": True},
    "faithfulness":  {"loo_correlation": False, "deletion_curve": False,
                      "insertion_curve": False},
    "dynamics":      {"attribution_dynamics": True},
    "stability":     {"enabled": True, "num_seeds": 3, "base_seed": 42},
}

print("Running evaluation (sanity · dynamics · stability)...")
metrics_seq = run_comprehensive_evaluation(
    result=results_seq, model=model, inputs=inputs,
    task_type="generation", config=eval_config_seq,
    tokenizer=tokenizer,
    method_fn=lambda: IntegratedGradients(config={"n_steps": N_STEPS, "return_layer_wise": False}),
)
display_evaluation_results(metrics_seq, "generation")

print("\n" + "="*70)
print("IG TEXT GENERATION — GEMMA 3 4B COMPLETE")
print("="*70)
print(f"\nPrompt:    \"{PROMPT}\"")
print(f"Predicted: '{pred_token}'  (prob={pred_prob:.4f})")
print(f"Generated: '{raw_seq.metadata['generated_text']}'")
print(f"\nPart A — Single-token: attribution over {len(input_tokens)} source tokens")
print(f"Part B — Sequential:   [{n_input} × {n_generated}] attribution matrix")
print(f"IG steps per token: {N_STEPS}")
