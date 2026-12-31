# -*- coding: utf-8 -*-
"""InterpSuite Method Comparison: LRP vs IG vs DLB — Text Classification

This comprehensive notebook demonstrates all three InterpSuite methods on the same
text classification task, enabling direct comparison of:
- Explanation quality and interpretation
- Token-level attribution patterns
- Layer-wise analysis capabilities
- Computational performance and resource usage
- Evaluation metrics and consistency
- Conservation/faithfulness properties

Perfect for: Understanding method differences, choosing which method to use,
validating explanation quality across approaches.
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
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import LogitTarget
from interpsuite.core.methods.relevance import LRPMethod, DLBacktraceMethod
from interpsuite.core.methods.gradient import IntegratedGradients
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results
from interpsuite import (
    ArtifactManager, RunManifest, SaveOptions,
    MultiMethodBundle, compare_canonical_attributions,
)

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

"""## 3. Load Model & Data"""

MODEL_NAME = "textattack/bert-base-uncased-SST-2"
print(f"Loading {MODEL_NAME}...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class BERTForDLBacktrace(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.bert = AutoModelForSequenceClassification.from_pretrained(model_name)

    def get_input_embeddings(self):
        return self.bert.get_input_embeddings()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None):
        return self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        ).logits

model = BERTForDLBacktrace(MODEL_NAME).to("cuda").eval()

sentence = "I absolutely love this movie! It was fantastic and moving."
print(f"\nInput sentence: '{sentence}'")

inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True)
inputs = {k: v.to("cuda") for k, v in inputs.items()}

with torch.no_grad():
    logits = model(**inputs)
    pred_class = logits.argmax(dim=1).item()
    pred_prob = torch.softmax(logits, dim=-1)[0, pred_class].item()
    pred_logit = logits[0, pred_class].item()

class_names = ["Negative", "Positive"]
print(f"Predicted class: {class_names[pred_class]} (confidence: {pred_prob:.4f}, logit: {pred_logit:.4f})")

tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
print(f"Input tokens: {tokens}\n")

target_spec = LogitTarget(class_idx=pred_class)

# Save pristine model state (before any methods modify it)
import copy
pristine_model_state = copy.deepcopy(model.state_dict())

"""## 4. Run Attribution - IG DLB & LRP"""

# ============================================================================
# 4.1 INTEGRATED GRADIENTS ATTRIBUTION
# ============================================================================
print("="*70)
print("4.1 INTEGRATED GRADIENTS ATTRIBUTION")
print("="*70)

method_ig = IntegratedGradients(config={'n_steps': 50, 'return_layer_wise': True})
run_ig = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec, method=method_ig,
    task_type="text-classification", seed=42
)

print("Executing Integrated Gradients...")
results_ig = run_ig.execute()
raw_ig = results_ig["raw"]
canonical_ig = results_ig["canonical"]

print(f"IG completed")
print(f"  Method: {raw_ig.method_name}")
print(f"  Steps: {raw_ig.metadata.get('n_steps')}")
print(f"  Target scalar: {raw_ig.target_scalar_value:.4f}")
print(f"  Duration: {results_ig['resource_usage']['duration_sec']:.3f}s")

# ============================================================================
# 4.2 DLBACKTRACE ATTRIBUTION
# ============================================================================
print("\n" + "="*70)
print("4.2 DLBACKTRACE ATTRIBUTION")
print("="*70)

method_dlb = DLBacktraceMethod(config={'dl_task': 'text-classification', 'debug': False})
run_dlb = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec, method=method_dlb,
    task_type="text-classification", seed=42
)

print("Executing DLBacktrace...")
results_dlb = run_dlb.execute()
raw_dlb = results_dlb["raw"]
canonical_dlb = results_dlb["canonical"]

print(f"DLBacktrace completed")
print(f"  Method: {raw_dlb.method_name}")
print(f"  Duration: {results_dlb['resource_usage']['duration_sec']:.3f}s")

# ============================================================================
# 4.3 LRP ATTRIBUTION
# ============================================================================
print("\n" + "="*70)
print("4.3 LRP ATTRIBUTION")
print("="*70)

method_lrp = LRPMethod(config={'verbose': False, 'return_layer_wise': True})
run_lrp = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec, method=method_lrp,
    task_type="text-classification", seed=42
)

print("Executing LRP...")
results_lrp = run_lrp.execute()
raw_lrp = results_lrp["raw"]
canonical_lrp = results_lrp["canonical"]

print(f"LRP completed")
print(f"  Method: {raw_lrp.method_name}")
print(f"  Backend: {raw_lrp.metadata.get('backend', 'N/A')}")
print(f"  Target scalar: {raw_lrp.target_scalar_value:.4f}")
print(f"  Conservation error: {raw_lrp.metadata.get('conservation_error', 'N/A'):.6f}")
print(f"  Duration: {results_lrp['resource_usage']['duration_sec']:.3f}s")

"""## 5. Token-Level Attributions Comparison"""

print("\n" + "="*70)
print("TOKEN-LEVEL ATTRIBUTIONS COMPARISON")
print("="*70)

# Extract attributions from canonical output
attr_lrp = canonical_lrp.values.detach().float().cpu().numpy()
attr_ig = canonical_ig.values.detach().float().cpu().numpy()

# Create comparison table
attr_dlb = canonical_dlb.values.detach().float().cpu().numpy()
comparison_data = {
    'Token': tokens,
    'IG': attr_ig,
    'DLB': attr_dlb,
    'LRP': attr_lrp,
}

comparison_df = pd.DataFrame(comparison_data)

print("\nToken-level attributions for all three methods:")
print(comparison_df.to_string(index=False))

print(f"\nBasic statistics:")
print(f"{'Method':<12} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12} {'Sum':<12}")
print("-" * 72)

for method, attr in [('IG', attr_ig), ('DLB', attr_dlb), ('LRP', attr_lrp)]:
    print(f"{method:<12} {attr.mean():<12.4f} {attr.std():<12.4f} {attr.min():<12.4f} {attr.max():<12.4f} {attr.sum():<12.4f}")


"""## 6. Visualization & Side-by-Side Comparison"""

print("\n" + "="*70)
print("VISUALIZATION & COMPARISON")
print("="*70)

# 1. Side-by-side bar charts
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, (method, attr, ax) in enumerate([
    ('IG', attr_ig, axes[0]),
    ('DLB', attr_dlb, axes[1]),
    ('LRP', attr_lrp, axes[2])
]):
    colors = ['green' if a > 0 else 'red' for a in attr]
    ax.barh(range(len(tokens)), attr, color=colors, alpha=0.7)
    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens)
    ax.set_xlabel('Attribution Score')
    ax.set_title(f'{method}\n(Target: {raw_lrp.target_scalar_value:.3f})')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.show()
print("Individual attribution visualizations shown")

# 2. Correlation heatmap between methods
fig, ax = plt.subplots(figsize=(8, 6))

correlation_matrix = np.array([
    [1.0, np.corrcoef(attr_ig, attr_dlb)[0, 1], np.corrcoef(attr_ig, attr_lrp)[0, 1]],
    [np.corrcoef(attr_ig, attr_dlb)[0, 1], 1.0, np.corrcoef(attr_dlb, attr_lrp)[0, 1]],
    [np.corrcoef(attr_ig, attr_lrp)[0, 1], np.corrcoef(attr_dlb, attr_lrp)[0, 1], 1.0]
])

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt='.3f',
    cmap='coolwarm',
    center=0,
    vmin=-1,
    vmax=1,
    xticklabels=['IG', 'DLB', 'LRP'],
    yticklabels=['IG', 'DLB', 'LRP'],
    ax=ax,
    cbar_kws={'label': 'Correlation'}
)
ax.set_title('Attribution Correlation Between Methods')
plt.tight_layout()
plt.show()
print("Correlation heatmap shown")

# 3. Top contributing tokens per method
print("\n>>> Top 3 most important tokens per method:")
for method, attr in [('IG', attr_ig), ('DLB', attr_dlb), ('LRP', attr_lrp)]:
    top_indices = np.argsort(np.abs(attr))[-3:][::-1]
    print(f"\n{method}:")
    for i, idx in enumerate(top_indices, 1):
        print(f"  {i}. '{tokens[idx]}': {attr[idx]:+.4f}")

# 4. Ranking consistency
print("\n>>> Ranking consistency (absolute attribution magnitude):")
rankings = {
    'IG': np.argsort(np.abs(attr_ig))[::-1],
    'DLB': np.argsort(np.abs(attr_dlb))[::-1],
    'LRP': np.argsort(np.abs(attr_lrp))[::-1],
}

top_k = 5
rank_df = pd.DataFrame({
    'Rank': range(1, top_k + 1),
    'IG': [tokens[i] for i in rankings['IG'][:top_k]],
    'DLB': [tokens[i] for i in rankings['DLB'][:top_k]],
    'LRP': [tokens[i] for i in rankings['LRP'][:top_k]],
})
print("\nTop 5 important tokens ranking:")
print(rank_df.to_string(index=False))

# Compute Spearman rank correlation
from scipy.stats import spearmanr
rank_lrp = np.argsort(np.argsort(np.abs(attr_lrp))[::-1])
rank_ig = np.argsort(np.argsort(np.abs(attr_ig))[::-1])

corr_lrp_ig, _ = spearmanr(rank_lrp, rank_ig)
rank_dlb = np.argsort(np.argsort(np.abs(attr_dlb))[::-1])
corr_lrp_dlb, _ = spearmanr(rank_lrp, rank_dlb)
corr_ig_dlb, _ = spearmanr(rank_ig, rank_dlb)

print(f"\nSpearman rank correlation:")
print(f"  IG vs LRP: {corr_lrp_ig:.3f}")
print(f"  IG vs DLB: {corr_ig_dlb:.3f}")
print(f"  DLB vs LRP: {corr_lrp_dlb:.3f}")

"""## 7. Layer-Wise Analysis Comparison"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS COMPARISON")
print("="*70)

# Restore pristine model state for DLB layer-wise analysis (LRP modified it in Section 4)
model.load_state_dict(pristine_model_state)
model.eval()

# Get layer-wise scores for all methods
print("\n>>> Top 5 most important layers per method:")

lrp_layer_scores = raw_lrp.get_layer_scores()
ig_layer_scores = raw_ig.get_layer_scores()

top_lrp = sorted(lrp_layer_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
top_ig = sorted(ig_layer_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:5]

print("\nLRP Top 5:")
for i, (name, score) in enumerate(top_lrp, 1):
    print(f"  {i}. {name}: {score:.6f}")

print("\nIG Top 5:")
for i, (name, score) in enumerate(top_ig, 1):
    print(f"  {i}. {name}: {score:.6f}")

# Run DLB with layer-wise analysis enabled
method_dlb_layerwise = DLBacktraceMethod(config={
    "dl_task": "text-classification",
    "debug": False,
    "return_layer_wise": True,
})
run_dlb_layerwise = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec, method=method_dlb_layerwise,
    task_type="text-classification", seed=42
)
raw_dlb_layerwise = run_dlb_layerwise.execute()["raw"]

dlb_output_scores = raw_dlb_layerwise.get_output_neuron_scores(model=model)
top_dlb = sorted(dlb_output_scores.items(), key=lambda x: x[1].sum().item(), reverse=True)[:5]
print("\nDLB Top 5:")
for i, (name, scores) in enumerate(top_dlb, 1):
    print(f"  {i}. {name}: {scores.sum().item():.6f}")

# Layer-wise data availability
print(f"\n>>> Layer-wise data availability:")
print(f"  LRP: {len(raw_lrp.get_neuron_scores())} tracked layers")
print(f"  IG: {len(raw_ig.get_neuron_scores())} tracked layers")
print(f"  DLB: {len(dlb_output_scores)} prunable layers")

# Compact views
print("\n>>> LRP Compact View:")
raw_lrp.print_layer_wise_info_compact()

print("\n>>> IG Compact View:")
raw_ig.print_layer_wise_info_compact()

"""## 8. Evaluation & Performance Comparison"""

print("\n" + "="*70)
print("EVALUATION & PERFORMANCE COMPARISON")
print("="*70)

# Resource usage comparison
resource_comparison = pd.DataFrame({
    'Metric': ['Duration (s)', 'Peak CPU RAM (GB)', 'Peak GPU VRAM (GB)'],
    'LRP': [
        results_lrp['resource_usage']['duration_sec'],
        results_lrp['resource_usage']['peak_cpu_ram_gb'],
        results_lrp['resource_usage']['peak_gpu_vram_gb']
    ],
    'IG': [
        results_ig['resource_usage']['duration_sec'],
        results_ig['resource_usage']['peak_cpu_ram_gb'],
        results_ig['resource_usage']['peak_gpu_vram_gb']
    ],
    'DLB': [
        results_dlb['resource_usage']['duration_sec'],
        results_dlb['resource_usage']['peak_cpu_ram_gb'],
        results_dlb['resource_usage']['peak_gpu_vram_gb']
    ]
})

print("\nResource Usage Comparison:")
print(resource_comparison.to_string(index=False))

# Evaluation for each method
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

print("\n" + "-"*70)
print("LRP Evaluation")
print("-"*70)

def method_fn_lrp(m, inp):
    temp_run = ExplanationRun(
        model=m,
        inputs=inp,
        target_spec=target_spec,
        method=LRPMethod(config={'verbose': False}),
        task_type="text-classification",
        seed=None,
    )
    return temp_run.execute()["canonical"]

metrics_lrp = run_comprehensive_evaluation(
    result=results_lrp,
    model=model,
    inputs=inputs,
    task_type="text-classification",
    config=eval_config,
    tokenizer=tokenizer,
    method_fn=method_fn_lrp
)

display_evaluation_results(metrics_lrp, "text-classification")

print("\n" + "-"*70)
print("Integrated Gradients Evaluation")
print("-"*70)

def method_fn_ig(m, inp):
    temp_run = ExplanationRun(
        model=m,
        inputs=inp,
        target_spec=target_spec,
        method=IntegratedGradients(config={'n_steps': 50, 'return_layer_wise': False}),
        task_type="text-classification",
        seed=None,
    )
    return temp_run.execute()["canonical"]

metrics_ig = run_comprehensive_evaluation(
    result=results_ig,
    model=model,
    inputs=inputs,
    task_type="text-classification",
    config=eval_config,
    tokenizer=tokenizer,
    method_fn=method_fn_ig
)

display_evaluation_results(metrics_ig, "text-classification")

print("\n" + "-"*70)
print("DLBacktrace Evaluation")
print("-"*70)

# Restore pristine model state for DLB evaluation (LRP modified it in Section 4)
model.load_state_dict(pristine_model_state)
model.eval()

def method_fn_dlb(m, inp):
    temp_run = ExplanationRun(
        model=m,
        inputs=inp,
        target_spec=target_spec,
        method=DLBacktraceMethod(config={'dl_task': 'text-classification', 'debug': False}),
        task_type="text-classification",
        seed=None,
    )
    return temp_run.execute()["canonical"]

metrics_dlb = run_comprehensive_evaluation(
    result=results_dlb,
    model=model,
    inputs=inputs,
    task_type="text-classification",
    config=eval_config,
    tokenizer=tokenizer,
    method_fn=method_fn_dlb
)

display_evaluation_results(metrics_dlb, "text-classification")

"""## 9. Summary & Recommendations"""

print("\n" + "="*70)
print("METHOD COMPARISON SUMMARY")
print("="*70)

summary_table_data = {
    'Aspect': [
        'Speed',
        'Memory Usage',
        'Conservation Error',
        'Ranking Consistency',
    ],
    'LRP': [
        f"{results_lrp['resource_usage']['duration_sec']:.3f}s",
        f"{results_lrp['resource_usage']['peak_gpu_vram_gb']:.2f}GB",
        f"{raw_lrp.metadata.get('conservation_error', 'N/A'):.6f}",
        f"{corr_lrp_ig:.3f} (vs IG)",
    ],
    'IG': [
        f"{results_ig['resource_usage']['duration_sec']:.3f}s",
        f"{results_ig['resource_usage']['peak_gpu_vram_gb']:.2f}GB",
        'N/A',
        f"{corr_lrp_ig:.3f} (vs LRP)",
    ],
    'DLB': [
        f"{results_dlb['resource_usage']['duration_sec']:.3f}s",
        f"{results_dlb['resource_usage']['peak_gpu_vram_gb']:.2f}GB",
        'N/A',
        f"{corr_ig_dlb:.3f} (vs IG)",
    ],
}

summary_table = pd.DataFrame(summary_table_data)

print("\n" + summary_table.to_string())

print("\n" + "="*70)
print("INTERPRETATION GUIDE")
print("="*70)

print("""
LRP (Layer-wise Relevance Propagation):
  - Decomposes prediction into per-token contributions
  - Relevances are meant to add up to the target logit; check raw.metadata['conservation_gap']
  - Best for: signed token relevance
  - Interpretation: Positive = supports prediction, Negative = opposes

Integrated Gradients (IG):
  - Gradient-based attribution along interpolation path
  - Theoretically grounded (Shapley value-based)
  - Best for: Understanding sensitivity, gradient flow
  - Interpretation: Shows directional importance via gradients

DLBacktrace (DLB):
  - Propagates relevance through the traced computation graph; no gradients
  - Needs an NVIDIA GPU machine with the CUDA toolkit
  - How well its scores describe a model depends on the model; read
    https://interpsuite.lexsi.ai/methods/dlbacktrace/#requirements

CONSENSUS:
  - High ranking correlation suggests methods agree on important tokens
  - Differences reveal method-specific sensitivities
  - Use multiple methods for robust conclusions
  - Combine with evaluation metrics for validation
""")

"""## 10. Bundle & Multi-Method Comparison"""

print("\n" + "="*70)
print("MULTI-METHOD BUNDLE & COMPARISON")
print("="*70)

# Bundle method results together for unified analysis
bundle = MultiMethodBundle(
    raw_outputs=[raw_lrp, raw_ig, raw_dlb_layerwise],
    neuron_scores_per_method=[
        raw_lrp.get_neuron_scores(),
        raw_ig.get_neuron_scores(),
        raw_dlb_layerwise.get_neuron_scores(),
    ],
    method_names=["LRP", "IG", "DLB"],
)

print(f"\nMultiMethodBundle created with {len(bundle.method_names)} methods")
print(f"  Methods: {bundle.method_names}")
print(f"  Common layers: {len(bundle.common_layer_names)}")

# Compare canonical attributions between methods
print("\n>>> Comparing Canonical Attributions Between Methods")
print("-" * 70)

comparison_lrp_ig = compare_canonical_attributions(canonical_lrp, canonical_ig)
comparison_lrp_dlb = compare_canonical_attributions(canonical_lrp, canonical_dlb)
comparison_ig_dlb = compare_canonical_attributions(canonical_ig, canonical_dlb)

print(f"\nLRP vs IG:  spearman={comparison_lrp_ig['spearman']:.3f}, pearson={comparison_lrp_ig['pearson']:.3f}")
print(f"LRP vs DLB: spearman={comparison_lrp_dlb['spearman']:.3f}, pearson={comparison_lrp_dlb['pearson']:.3f}")
print(f"IG vs DLB:  spearman={comparison_ig_dlb['spearman']:.3f}, pearson={comparison_ig_dlb['pearson']:.3f}")

"""## 11. Artifact Management with ArtifactManager"""

print("\n" + "="*70)
print("ARTIFACT MANAGEMENT & PERSISTENCE")
print("="*70)

from datetime import datetime

artifact_manager = ArtifactManager(base_path="./comparison_artifacts")

manifest = RunManifest(
    run_id=f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    model_name=MODEL_NAME,
    task_type="text-classification",
    metrics={
        "methods": ["LRP", "IG", "DLB"],
        "predicted_class": class_names[pred_class],
        "predicted_logit": float(raw_lrp.target_scalar_value),
        "input_tokens": len(tokens),
        "token_correlations": {
            "LRP_vs_IG": float(corr_lrp_ig),
            "LRP_vs_DLB": float(corr_lrp_dlb),
            "IG_vs_DLB": float(corr_ig_dlb),
        },
    },
)

save_options = SaveOptions(attribution_only=False, chunk_layer_wise=False)

artifact_manager.save_run(
    manifest,
    results_lrp["raw"],
    results_lrp["canonical"],
    resource_usage=results_lrp["resource_usage"],
    save_options=save_options,
)
print(f"\nResults saved")
print(f"  Run ID: {manifest.run_id}")
print(f"  Path: {artifact_manager.base_path / manifest.run_id}")
print(f"  Exists: {artifact_manager.run_exists(manifest.run_id)}")

print("\n" + "="*70)
print("COMPREHENSIVE METHOD COMPARISON COMPLETE")
print("="*70)

print(f"\nInput: {sentence}")
print(f"Predicted: {class_names[pred_class]}")
print(f"Methods: LRP, IG, DLB")
print(f"Token correlation: LRP↔IG={corr_lrp_ig:.3f}, LRP↔DLB={corr_lrp_dlb:.3f}, IG↔DLB={corr_ig_dlb:.3f}")
print(f"\nArtifacts: {artifact_manager.base_path / manifest.run_id}")
