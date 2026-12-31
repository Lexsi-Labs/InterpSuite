# -*- coding: utf-8 -*-
"""InterpSuite Layer-wise Relevance Propagation — Text Generation with Llama3.2-1B

LRP (Layer-wise Relevance Propagation) explains model predictions by decomposing
the output into per-input-token relevance scores. This notebook demonstrates:
- Single-token and multi-token sequential attribution
- Layer-wise analysis and neuron importance
- Attribution evolution during generation
- Comparison between single-token and sequential approaches
- Comprehensive evaluation of explanation quality
"""

"""## 1. Installation"""

USERNAME = "Lexsi-Labs"
REPO = "interpsuite"
BRANCH = "main"

REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}

"""## 2. Imports & Setup"""

import os
import torch
import torch.nn as nn
import numpy as np
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForCausalLM
from interpsuite.core.run import ExplanationRun, GenerationConfig
from interpsuite.core.target import MaxLogitTarget
from interpsuite.core.methods.relevance import LRPMethod
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

"""## 3. Load Model & Data"""

HF_TOKEN = None
MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"

print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map='cuda',
    torch_dtype=torch.bfloat16,
    token=HF_TOKEN
).eval()

prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=128)
inputs = {k: v.to("cuda") for k, v in inputs.items()}

with torch.no_grad():
    outputs = model(**inputs)
    last_token_logits = outputs.logits[0, -1, :]
    pred_token_id = last_token_logits.argmax(dim=-1).item()
    pred_token = tokenizer.decode([pred_token_id])
    pred_prob = torch.softmax(last_token_logits.float(), dim=-1)[pred_token_id].item()
    pred_logit = last_token_logits[pred_token_id].item()

print(f"Input: '{prompt}'")
print(f"Predicted: '{pred_token}' (confidence: {pred_prob:.4f}, logit: {pred_logit:.4f})\n")

top5_probs, top5_ids = torch.topk(torch.softmax(last_token_logits.float(), dim=-1), 5)
print("Top 5 predictions:")
for i, (token_id, prob) in enumerate(zip(top5_ids, top5_probs)):
    token = tokenizer.decode([token_id.item()])
    logit_val = last_token_logits[token_id].item()
    print(f"  {i+1}. '{token}' -> prob: {prob.item():.4f}, logit: {logit_val:.4f}")

"""## 4. Run Attribution"""

target_spec = MaxLogitTarget()

# ============================================================================
# 4.1 SINGLE-TOKEN ATTRIBUTION
# ============================================================================
print("\n" + "="*70)
print("4.1 SINGLE-TOKEN ATTRIBUTION")
print("="*70)

method_single = LRPMethod(config={'verbose': False, 'return_layer_wise': True})
run_single = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec, method=method_single,
    task_type="generation", seed=42
)
results_single = run_single.execute()
raw_single = results_single["raw"]
canonical_single = results_single["canonical"]

print(f"\nMethod: {raw_single.method_name}")
print(f"Backend: {raw_single.metadata.get('backend', 'N/A')}")
print(f"Target scalar value: {raw_single.target_scalar_value:.4f}")
print(f"Attribution shape: {canonical_single.values.shape}")
print(f"Conservation error: {raw_single.metadata.get('conservation_error', 'N/A'):.6f}")

if raw_single.target_scalar_value < 0:
    print("\nINTERPRETATION:")
    print(f"   Target logit is NEGATIVE ({raw_single.target_scalar_value:.2f})")
    print("   → Model has LOW CONFIDENCE in its prediction")
    print("   → Negative relevances are expected and correct")

# ============================================================================
# 4.2 MULTI-TOKEN SEQUENTIAL ATTRIBUTION
# ============================================================================
print("\n" + "="*70)
print("4.2 MULTI-TOKEN SEQUENTIAL ATTRIBUTION")
print("="*70)

gen_config = GenerationConfig(max_new_tokens=3)
method_sequential = LRPMethod(config={'verbose': False, 'return_layer_wise': False})
run_sequential = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec, method=method_sequential,
    task_type="generation", tokenizer=tokenizer, generation_config=gen_config, seed=42
)
results_sequential = run_sequential.execute()
raw_sequential = results_sequential["raw"]
canonical_sequential = results_sequential["canonical"]

print(f"\nGenerated text: '{raw_sequential.metadata['generated_text']}'")
print(f"Attribution matrix shape: {canonical_sequential.values.shape}")

attribution_matrix = canonical_sequential.values.float().cpu().numpy()
generated_tokens = raw_sequential.values["generated_tokens"]
step_metadata = raw_sequential.metadata["step_metadata"]

print(f"\nGenerated tokens:")
for i, (token_id, step_info) in enumerate(zip(generated_tokens, step_metadata)):
    token_text = step_info["token_text"]
    conservation = step_info.get("conservation_error", 0)
    print(f"  Step {i}: '{token_text}' (conservation: {conservation:.6f})")

"""## 5. Token-Level Attributions"""

print("\n" + "="*70)
print("TOKEN-LEVEL ATTRIBUTIONS")
print("="*70)

relevance = raw_single.values[0]
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

print(f"\nSingle-token relevances for predicting '{pred_token}':")
for tok, r in zip(tokens, relevance):
    print(f"{tok:>20} : {float(r):+.4f}")

print("\nTop 5 most relevant:")
relevance_np = relevance.detach().float().cpu().numpy() if hasattr(relevance, 'detach') else np.asarray(relevance)
top_indices = relevance_np.argsort()[-5:][::-1]
for idx in top_indices:
    print(f"{tokens[idx]:>20} : {relevance_np[idx]:+.4f}")

print("\nTop 5 least relevant (most negative):")
bottom_indices = relevance_np.argsort()[:5]
for idx in bottom_indices:
    print(f"{tokens[idx]:>20} : {relevance_np[idx]:+.4f}")

"""## 6. LRP Visualization & Analysis"""

print("\n" + "="*70)
print("VISUALIZATION & ANALYSIS")
print("="*70)

output_tokens = [step_info["token_text"] for step_info in step_metadata]
input_tokens = tokens

# Bar chart with color coding
print("\n>>> Token Relevances Bar Chart")
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

colors = ['green' if r > 0 else 'red' for r in relevance_np]
axes[0].barh(range(len(tokens)), relevance_np, color=colors, alpha=0.7)
axes[0].set_yticks(range(len(tokens)))
axes[0].set_yticklabels(tokens)
axes[0].set_xlabel('Relevance Score')
axes[0].set_title(f'Token Relevances for Predicting "{pred_token}" (LRP)')
axes[0].axvline(x=0, color='black', linestyle='--', linewidth=0.5)
axes[0].grid(axis='x', alpha=0.3)

# Attribution Matrix Heatmap
print(">>> Attribution Matrix Heatmap")
sns.heatmap(
    attribution_matrix,
    xticklabels=output_tokens,
    yticklabels=input_tokens,
    cmap="RdBu_r",
    center=0,
    annot=True,
    fmt='.3f',
    ax=axes[1],
    cbar_kws={'label': 'Relevance Score'}
)
axes[1].set_xlabel("Generated Tokens")
axes[1].set_ylabel("Input Tokens")
axes[1].set_title("Sequential Attribution Matrix (LRP)\nHow input tokens influence each generated token")

plt.tight_layout()
plt.show()

# Attribution Evolution
print("\n>>> Attribution Evolution")
fig, ax = plt.subplots(figsize=(12, 6))
for i, token in enumerate(input_tokens):
    token_evolution = attribution_matrix[i, :]
    ax.plot(range(len(output_tokens)), token_evolution, marker='o', label=f"'{token}'")

ax.set_xlabel("Generation Step")
ax.set_ylabel("Relevance Score")
ax.set_title("Attribution Evolution Across Generation Steps (LRP)")
ax.set_xticks(range(len(output_tokens)))
ax.set_xticklabels([f"Step {i}\n'{token}'" for i, token in enumerate(output_tokens)])
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Per-Step Analysis
print("\n" + "="*70)
print("PER-STEP ANALYSIS")
print("="*70)

def analyze_sequential_attribution(attribution_matrix, step_metadata, input_tokens):
    """Analyze sequential attribution patterns."""
    n_input, n_output = attribution_matrix.shape

    analysis = {
        "per_step_conservation": [],
        "step_consistency": [],
        "top_tokens_per_step": [],
    }

    for step in range(n_output):
        step_attr = attribution_matrix[:, step]
        step_meta = step_metadata[step]

        target_scalar = step_meta.get("target_scalar_value", 0)
        conservation_error = abs(step_attr.sum() - target_scalar)
        analysis["per_step_conservation"].append(conservation_error)

        top_k = min(3, n_input)
        top_indices = np.argsort(np.abs(step_attr))[-top_k:][::-1]
        top_tokens = [(input_tokens[i], step_attr[i]) for i in top_indices]
        analysis["top_tokens_per_step"].append(top_tokens)

        if step > 0:
            prev_attr = attribution_matrix[:, step-1]
            correlation = np.corrcoef(prev_attr, step_attr)[0, 1]
            analysis["step_consistency"].append(correlation)

    return analysis

analysis = analyze_sequential_attribution(attribution_matrix, step_metadata, input_tokens)

print("\nPer-step statistics:")
for step, step_info in enumerate(step_metadata):
    token_text = step_info["token_text"]
    conservation = analysis["per_step_conservation"][step]
    top_tokens = analysis["top_tokens_per_step"][step]

    print(f"\nStep {step}: Generated '{token_text}'")
    print(f"  Conservation error: {conservation:.6f}")
    print(f"  Top attributions:")
    for token, attr in top_tokens:
        print(f"    '{token}': {attr:.4f}")

if len(analysis["step_consistency"]) > 0:
    mean_consistency = np.mean(analysis["step_consistency"])
    print(f"\nStep-to-step consistency: {mean_consistency:.3f}")

# Comparison: Sequential vs Single-Token
print("\n" + "="*70)
print("COMPARISON: SEQUENTIAL VS SINGLE-TOKEN")
print("="*70)

sequential_first_step = attribution_matrix[:, 0]
single_rel = relevance_np

correlation = np.corrcoef(single_rel, sequential_first_step)[0, 1]

print(f"\nCorrelation (step 0): {correlation:.4f}")

if correlation > 0.95:
    print("High correlation - consistent implementations")
elif correlation > 0.8:
    print("~ Good correlation - minor differences expected")
else:
    print("Low correlation - potential implementation issue")

print(f"\nSide-by-side comparison:")
print(f"{'Token':<15} {'Single':<12} {'Sequential':<12} {'Diff':<10}")
print("-" * 52)
for i, token in enumerate(input_tokens):
    single_val = float(single_rel[i])
    sequential_val = float(sequential_first_step[i])
    diff = abs(single_val - sequential_val)
    print(f"{str(token):<15} {single_val:<12.4f} {sequential_val:<12.4f} {diff:<10.4f}")

"""## 7. Layer-Wise Analysis & Neuron Importance"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS & NEURON IMPORTANCE")
print("="*70)

# Single-token layer-wise
print("\n>>> Single-token layer-wise:")
print("-" * 70)

print(f"\nLayer-wise tracking enabled:")
print(f"  Linear/Conv/Embedding: {raw_single.metadata.get('linear_layers', 'N/A')}")
print(f"  All layers: {raw_single.metadata.get('all_layers', 'N/A')}")

print("\n1. COMPACT VIEW (All Layers):")
raw_single.print_layer_wise_info_compact()

print("\n2. COMPREHENSIVE SUMMARY:")
raw_single.print_layer_wise_summary()

print("\n3. PROGRAMMATIC ACCESS:")

neuron_scores = raw_single.get_neuron_scores()
print(f"\nget_neuron_scores(): {len(neuron_scores)} layers (all tracked)")
if len(neuron_scores) > 0:
    example_layer = list(neuron_scores.keys())[0]
    print(f"  Example - {example_layer}: {neuron_scores[example_layer].shape}")

prunable_scores = raw_single.get_prunable_neuron_scores()
print(f"\nget_prunable_neuron_scores(): {len(prunable_scores)} layers (Linear, Conv2d, Embedding only)")
if len(prunable_scores) > 0:
    example_layer = list(prunable_scores.keys())[0]
    print(f"  Example - {example_layer}: {prunable_scores[example_layer].shape}")
    print(f"  → Use for neuron-level pruning")

layer_scores = raw_single.get_layer_scores()
top_5 = sorted(layer_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
print(f"\nTop 5 most important layers:")
for name, score in top_5:
    print(f"  {name}: {score:.6f}")

print("\n4. FULL NEURON-LEVEL TENSORS:")
neuron_data = raw_single.metadata.get('layer_wise_neuron_relevance', {})
print(f"\nFull neuron-level data available for {len(neuron_data)} layers")
if len(neuron_data) > 0:
    example_layer = list(neuron_data.keys())[0]
    tensor = neuron_data[example_layer]
    print(f"Example - {example_layer}:")
    print(f"  Shape: {tensor.shape} = [batch, sequence, neurons]")
    print(f"  Use for: Neuron pruning, quantization sensitivity analysis")

# Sequential with layer-wise
print("\n>>> Sequential attribution with layer-wise analysis:")
print("-" * 70)

method_sequential_lw = LRPMethod(config={'verbose': False, 'return_layer_wise': True})
gen_config_lw = GenerationConfig(max_new_tokens=2)

run_layerwise = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method_sequential_lw,
    task_type="generation",
    tokenizer=tokenizer,
    generation_config=gen_config_lw,
    seed=42
)

print("Executing sequential LRP with layer-wise analysis...")
results_layerwise = run_layerwise.execute()
raw_layerwise = results_layerwise["raw"]

print(f"\nGenerated text: '{raw_layerwise.metadata['generated_text']}'")
print(f"Attribution matrix shape: {raw_layerwise.values['attribution_matrix'].shape}")

if raw_layerwise.metadata.get('sequential_layer_wise'):
    sequential_data = raw_layerwise.metadata['sequential_layer_wise']
    print(f"Layer-wise data collected for {len(sequential_data)} steps")

    print(f"\nLayer-wise tracking enabled:")
    print(f"  Linear/Conv/Embedding: {raw_layerwise.metadata.get('linear_layers', 'N/A')}")
    print(f"  All layers: {raw_layerwise.metadata.get('all_layers', 'N/A')}")

    print("\n1. COMPACT VIEW (Aggregated):")
    raw_layerwise.print_layer_wise_info_compact()

    print("\n2. COMPREHENSIVE SUMMARY:")
    raw_layerwise.print_layer_wise_summary()

    print("\n3. PER-STEP LAYER-WISE ACCESS:")

    if len(sequential_data) > 0 and 'layer_wise_neuron_relevance' in sequential_data[0] and sequential_data[0]['layer_wise_neuron_relevance']:
        example_layer = list(sequential_data[0]['layer_wise_neuron_relevance'].keys())[0]
        neuron_data = sequential_data[0]['layer_wise_neuron_relevance'][example_layer]
        print(f"\nExample - {example_layer} at step 0:")
        print(f"  Shape: {neuron_data.shape}")

    layer_importance = {}
    for step_data in sequential_data:
        if 'layer_wise_neuron_relevance' not in step_data or not step_data['layer_wise_neuron_relevance']:
            continue
        for layer_name, neuron_tensor in step_data['layer_wise_neuron_relevance'].items():
            if layer_name not in layer_importance:
                layer_importance[layer_name] = torch.zeros(
                    neuron_tensor.shape[-1],
                    device=neuron_tensor.device,
                    dtype=neuron_tensor.dtype
                )
            layer_importance[layer_name] += neuron_tensor.abs().sum(dim=tuple(range(neuron_tensor.dim() - 1)))

    if layer_importance:
        layer_totals = {name: scores.sum().item() for name, scores in layer_importance.items()}
        top_5_seq = sorted(layer_totals.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"\nTop 5 most important layers (aggregated):")
        for name, total in top_5_seq:
            print(f"  {name}: {total:.6f}")
else:
    print("No layer-wise data available")

"""## 8. Evaluation"""

print("\n" + "="*70)
print("EXPLANATION QUALITY EVALUATION")
print("="*70)

eval_config = {
    "sanity_checks": {
        "numeric_validity": True,
        "sensitivity": True,
        "randomization": False,
    },
    "faithfulness": {
        "deletion_curve": False,
        "insertion_curve": False,
        "loo_correlation": True,
        "loo_batch_size": 8,
    },
    "stability": {
        "enabled": True,
        "num_seeds": 3,
        "base_seed": 42,
    }
}

def method_fn(m, inp):
    temp_run = ExplanationRun(
        model=m,
        inputs=inp,
        target_spec=target_spec,
        method=LRPMethod(config={'verbose': False}),
        task_type="generation",
        seed=None,
    )
    return temp_run.execute()["canonical"]

print("\nRunning comprehensive evaluation...")
print("Metrics: Sanity checks, LOO correlation, Stability\n")

metrics = run_comprehensive_evaluation(
    result=results_single,
    model=model,
    inputs=inputs,
    task_type="generation",
    config=eval_config,
    tokenizer=tokenizer,
    method_fn=method_fn
)

display_evaluation_results(metrics, "generation")

# Sequential evaluation
print("\n" + "="*70)
print("SEQUENTIAL EVALUATION")
print("="*70)

sequential_eval_config = {
    "sanity_checks": {
        "numeric_validity": True,
        "sensitivity": True,
        "conservation": True,
    },
    "faithfulness": {
        "loo_correlation": False,
        "deletion_curve": False,
        "insertion_curve": False,
        "loo_batch_size": 16
    },
    "dynamics": {
        "attribution_dynamics": True
    },
    "stability": {
        "enabled": True,
        "num_seeds": 2,
        "base_seed": 42,
    }
}

def method_fn_sequential():
    return LRPMethod(config={'verbose': False})

print("\nRunning sequential evaluation...")
print("Metrics: Sanity checks, Conservation, Attribution dynamics, Stability\n")

metrics_sequential = run_comprehensive_evaluation(
    result=results_sequential,
    model=model,
    inputs=inputs,
    task_type="generation",
    config=sequential_eval_config,
    tokenizer=tokenizer,
    method_fn=method_fn_sequential
)

display_evaluation_results(metrics_sequential, "generation")

print("\nLRP Summary:")
print(f"  - Method: {raw_single.method_name}")
print(f"  - Backend: {raw_single.metadata.get('backend', 'N/A')}")
print(f"  - Generated (sequential): '{raw_sequential.metadata['generated_text']}'")
print(f"  - Layer-wise analysis: Single-token & Sequential")
print(f"  - Evaluation: Complete")
