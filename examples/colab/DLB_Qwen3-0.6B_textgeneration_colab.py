# -*- coding: utf-8 -*-
"""InterpSuite DLBacktrace — Text Generation with Qwen3-0.6B

DLBacktrace is a computation-graph tracing method that explains model predictions
by backtracing through the forward computation. This notebook demonstrates:
- Running DLBacktrace on Qwen3 for text generation (single and multi-token)
- Extracting per-token relevance traces
- Visualizing the computation graph
- Measuring neuron importance for pruning
- Evaluating explanation quality across generation strategies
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
from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import GenerationTarget
from interpsuite.core.methods.relevance import DLBacktraceMethod
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_LOGS"] = "+dynamic"

"""## 3. Load Model & Data"""

MODEL_NAME = "Qwen/Qwen3-0.6B"
AUTH_TOKEN = None

class QwenWrapper(nn.Module):
    """Wrapper for Qwen model to work with DLBacktrace."""
    def __init__(self, model_id, token):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            token=token
        ).eval()

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

model = QwenWrapper(MODEL_NAME, AUTH_TOKEN).eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=AUTH_TOKEN)
tokenizer.pad_token = tokenizer.eos_token

print(f"Model loaded: {MODEL_NAME}")
print(f"Model device: {next(model.parameters()).device}")
print("ℹ  Note: Model on CPU, DLBacktrace will use CUDA internally")

sentence = "What is the capital of France?"
tokens = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True)
inputs = {
    "input_ids": tokens["input_ids"],
    "attention_mask": tokens["attention_mask"]
}

print(f"\nInput prompt: {sentence}")
print(f"Input IDs shape: {inputs['input_ids'].shape}")

tokens_list = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

"""## 4. Run Attribution"""

print("\n" + "="*70)
print("DLBACKTRACE TEXT GENERATION")
print("="*70)

method_single = DLBacktraceMethod(
    config={
        "dl_task": "generation",
        "tokenizer": tokenizer,
        "max_new_tokens": 1,
        "debug": False
    }
)

target_spec = GenerationTarget()

run_single = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method_single,
    task_type="generation",
    seed=42
)

print("\nExecuting single-token DLBacktrace...")
results_single = run_single.execute()

raw = results_single["raw"]
# DLBacktrace compares its first-token logits with the model's. reproduces_model must be True before using the scores.
print("First-token check:", raw.metadata.get("first_token_check"))
canonical = results_single["canonical"]
resource_usage = results_single["resource_usage"]

generated_ids = raw.metadata["generated_ids"]
input_length = inputs["input_ids"].shape[1]
new_token_ids = generated_ids[0][input_length:]
new_tokens_text = tokenizer.decode(new_token_ids)

print(f"\nGenerated {len(new_token_ids)} new token(s): {new_tokens_text}")

# ============================================================================
# LAYER-WISE RELEVANCE ANALYSIS (SINGLE TOKEN)
# ============================================================================
"""## 5. Token-Level Attributions"""

print("\n" + "="*70)
print("TOKEN-LEVEL ATTRIBUTIONS")
print("="*70)

relevance_trace = raw.values["relevance_trace"]   # one dict per generated token
print(f"\nRelevance trace: {len(relevance_trace)} step(s)")

step_0 = relevance_trace[0]
print(f"\nStep 0 (first generated token):")
print(f"  Available keys: {list(step_0.keys())}")

print(f"\n  Layer-wise relevance shapes:")
for key, value in step_0.items():
    if isinstance(value, torch.Tensor):
        print(f"    {key}: {value.shape}")
    elif isinstance(value, list):
        print(f"    {key}: list with {len(value)} elements")
    else:
        print(f"    {key}: {type(value).__name__}")

input_relevance = step_0['input_ids'][0]
print(f"\n  Input token relevance (step 0):")
for i, (tok, rel) in enumerate(zip(tokens_list, input_relevance)):
    print(f"    {i:2d}. {tok:>15s} : {float(rel):>10.4f}")

print("\n>>> Detailed relevance information for all layers:")
print("-" * 70)
raw.print_all_relevance_info()

"""## 6. DLBacktrace Visualization & Relevance Info"""

print("\n" + "="*70)
print("COMPUTATION GRAPH & RELEVANCE INFO")
print("="*70)

print("\n>>> Generating computation graph visualization...")
raw.visualize_dlbacktrace(output_path="interpsuite_qwen3_single", engine_auto_threshold=2500)
print("Graph visualization saved")

"""## 7. Layer-Wise Analysis & Neuron Importance"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS & NEURON IMPORTANCE")
print("="*70)

if 'scores_trace' in raw.metadata and raw.metadata['scores_trace'] is not None:
    scores_trace = raw.metadata['scores_trace']
    step_0_scores = scores_trace[0]
    print(f"\nTop-5 predicted tokens (step 0):")
    top_5_indices = step_0_scores[0].topk(5).indices
    top_5_tokens = tokenizer.convert_ids_to_tokens(top_5_indices.tolist())
    top_5_scores = step_0_scores[0].topk(5).values
    for i, (tok, score) in enumerate(zip(top_5_tokens, top_5_scores)):
        print(f"  {i+1}. {tok:>15s} : {float(score):>10.4f}")

method_layerwise = DLBacktraceMethod(config={
    "dl_task": "generation",
    "tokenizer": tokenizer,
    "max_new_tokens": 1,
    "return_layer_wise": True,
})
run_layerwise = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method_layerwise,
    task_type="generation",
    seed=42,
)
raw_layerwise = run_layerwise.execute()["raw"]

output_scores = raw_layerwise.get_output_neuron_scores(model=model)
print(f"\nget_output_neuron_scores(): {len(output_scores)} prunable layers")
print(f"  (Linear, Embedding — output-channel scores)")
if output_scores:
    example_layer = list(output_scores.keys())[0]
    print(f"  Example - {example_layer}: {output_scores[example_layer].shape}")
    top_5 = sorted(output_scores.items(), key=lambda x: x[1].sum().item(), reverse=True)[:5]
    print(f"\n  Top 5 most important prunable layers:")
    for name, scores in top_5:
        print(f"    {name}: total={scores.sum().item():.4f}, out_neurons={scores.numel()}")

"""## 8. Evaluation"""

print("\n" + "="*70)
print("EXPLANATION QUALITY EVALUATION")
print("="*70)

EVALUATION_CONFIG_SINGLE = {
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

def method_fn_single(m, inp):
    temp_run = ExplanationRun(
        model=m,
        inputs=inp,
        target_spec=target_spec,
        method=DLBacktraceMethod(config={
            "dl_task": "generation",
            "tokenizer": tokenizer,
            "max_new_tokens": 1,
            "debug": False,
        }),
        task_type="generation",
        seed=None,
    )
    return temp_run.execute()["canonical"]

print("\nRunning comprehensive evaluation for single-token generation...")
print("Metrics included:")
print("  Sanity checks (numeric validity, sensitivity)")
print("  LOO correlation (feature importance)")
print("  Stability analysis (multi-seed reproducibility)")

metrics_single = run_comprehensive_evaluation(
    result=results_single,
    model=model,
    inputs=inputs,
    task_type="generation",
    config=EVALUATION_CONFIG_SINGLE,
    tokenizer=tokenizer,
    method_fn=method_fn_single
)

display_evaluation_results(metrics_single, "generation")
results_single["metrics"] = metrics_single

print("\nSingle-token evaluation complete!")

"""## 9. Multi-Token Generation & Analysis"""

print("\n" + "="*70)
print("DLBACKTRACE TEXT GENERATION (Multi-Token)")
print("="*70)

torch.cuda.empty_cache()

target_spec = GenerationTarget()

method_greedy = DLBacktraceMethod(
    config={
        "dl_task": "generation",
        "tokenizer": tokenizer,
        "max_new_tokens": 5,
        "min_new_tokens": 5,
        "do_sample": False,
        "debug": False
    }
)

run_greedy = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method_greedy,
    task_type="generation",
    seed=42
)

print("\nExecuting multi-token DLBacktrace...")
results_greedy = run_greedy.execute()
raw_greedy = results_greedy["raw"]
print("First-token check:", raw_greedy.metadata.get("first_token_check"))  # reproduces_model must be True
canonical_greedy = results_greedy["canonical"]

generated_ids_greedy = raw_greedy.metadata["generated_ids"]
new_token_ids_greedy = generated_ids_greedy[0][input_length:]
new_tokens_text_greedy = tokenizer.decode(new_token_ids_greedy)

print(f"\nGenerated {len(new_token_ids_greedy)} new tokens: {new_tokens_text_greedy}")

print("\n" + "-"*70)
print("9.1 RESOURCE MONITORING")
print("-"*70)

resource_usage_greedy = results_greedy["resource_usage"]
print(f"\nResource Usage:")
print(f"  Duration: {resource_usage_greedy['duration_sec']:.3f}s")
print(f"  Peak CPU RAM: {resource_usage_greedy['peak_cpu_ram_gb']:.2f} GB")
print(f"  Peak GPU VRAM (explanation pass): {resource_usage_greedy['peak_gpu_vram_gb']:.2f} GB")
if resource_usage_greedy.get('examples_per_sec') is not None:
    print(f"  Throughput: {resource_usage_greedy['examples_per_sec']:.4f} examples/sec")
if resource_usage_greedy.get('tokens_per_sec') is not None:
    print(f"  Throughput: {resource_usage_greedy['tokens_per_sec']:.4f} tokens/sec")

print("\n" + "-"*70)
print("9.2 ATTRIBUTION ANALYSIS")
print("-"*70)

attribution_matrix = canonical_greedy.values
n_input, n_generated = attribution_matrix.shape

print(f"\nAttribution matrix shape: {attribution_matrix.shape}")
print(f"  Input tokens: {n_input}")
print(f"  Generated tokens: {n_generated}")

print(f"\nPer-token attribution analysis:")
for step_idx in range(n_generated):
    input_rel = attribution_matrix[:, step_idx]
    print(f"  Step {step_idx}: shape={input_rel.shape}, mean={input_rel.mean():.4f}, std={input_rel.std():.4f}")

    if step_idx < 3:
        print(f"    Top 3 contributing input tokens:")
        top_indices = input_rel.abs().topk(min(3, len(input_rel))).indices
        for i, idx in enumerate(top_indices):
            token = tokens_list[idx] if idx < len(tokens_list) else f"[{idx}]"
            relevance = input_rel[idx].item()
            print(f"      {i+1}. {token:>15s} : {relevance:>10.4f}")

print("\n>>> Detailed layer-wise relevance information:")
print("-" * 70)
raw_greedy.print_all_relevance_info()

print("\n>>> Generating computation graph visualization (multi-token)...")
raw_greedy.visualize_dlbacktrace(output_path="interpsuite_qwen3_multi", engine_auto_threshold=2500)
print("Multi-token graph visualization saved")

print("\n" + "-"*70)
print("9.3 STEP-BY-STEP TOKEN ANALYSIS")
print("-"*70)

generated_ids = raw_greedy.metadata["generated_ids"]
new_tokens = generated_ids[0][input_length:]

print(f"\nGenerated tokens:")
for i, token_id in enumerate(new_tokens):
    token = tokenizer.decode([token_id])
    print(f"  Step {i}: {token} (ID: {token_id})")

print(f"\nRelevance analysis per generation step:")
for step_idx in range(min(n_generated, len(new_tokens))):
    input_rel = attribution_matrix[:, step_idx]
    generated_token = tokenizer.decode([new_tokens[step_idx]])

    print(f"\n  Step {step_idx} - Generated: '{generated_token}'")
    print(f"    Input relevance stats:")
    print(f"      Mean: {input_rel.mean():.6f}")
    print(f"      Std:  {input_rel.std():.6f}")
    print(f"      Min:  {input_rel.min():.6f}")
    print(f"      Max:  {input_rel.max():.6f}")

    pos_idx = input_rel.argmax()
    neg_idx = input_rel.argmin()

    pos_token = tokens_list[pos_idx] if pos_idx < len(tokens_list) else f"[{pos_idx}]"
    neg_token = tokens_list[neg_idx] if neg_idx < len(tokens_list) else f"[{neg_idx}]"

    print(f"    Most positive: {pos_token:>15s} ({input_rel[pos_idx]:.6f})")
    print(f"    Most negative: {neg_token:>15s} ({input_rel[neg_idx]:.6f})")

print("\n" + "-"*70)
print("9.4 ATTRIBUTION HEATMAP")
print("-"*70)

attribution_matrix_np = attribution_matrix.cpu().numpy()

output_tokens = []
for step_idx in range(n_generated):
    if step_idx < len(new_tokens):
        output_tokens.append(tokenizer.decode([new_tokens[step_idx]]))
    else:
        output_tokens.append(f"Token_{step_idx}")

tokens_list_truncated = tokens_list[:n_input]

fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(
    attribution_matrix_np,
    xticklabels=output_tokens,
    yticklabels=tokens_list_truncated,
    cmap="RdBu_r",
    center=0,
    annot=True,
    fmt='.3f',
    ax=ax,
    cbar_kws={'label': 'Relevance Score'}
)
ax.set_xlabel("Generated Tokens")
ax.set_ylabel("Input Tokens")
ax.set_title("DLBacktrace Multi-Token Attribution\nHow input tokens influence each generated token")
plt.tight_layout()
plt.show()

print("\n" + "-"*70)
print("9.5 MULTI-TOKEN EVALUATION")
print("-"*70)

EVALUATION_CONFIG_MULTI = {
    "sanity_checks": {
        "numeric_validity": True,
        "sensitivity": True,
        "conservation": True,
        "randomization": False,
    },
    "faithfulness": {
        "deletion_curve": False,
        "insertion_curve": False,
        "loo_correlation": False,
        "loo_batch_size": 4,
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

def method_fn_multi():
    return DLBacktraceMethod(
        config={
            "dl_task": "generation",
            "tokenizer": tokenizer,
            "max_new_tokens": 5,
            "min_new_tokens": 5,
            "do_sample": False,
            "debug": False
        }
    )

print("\nRunning comprehensive evaluation for multi-token generation...")
print("Multi-token metrics:")
print("  Sanity checks (numeric validity, sensitivity, conservation)")
print("  Attribution dynamics (how patterns evolve)")
print("  Stability analysis (multi-seed reproducibility)")
print("\nMulti-token evaluation notes:")
print("   - Sequential evaluation: analyzes all generation steps")
print("   - Per-token and aggregated metrics")
print("   - Attribution dynamics show pattern evolution")
print("   - Stability tested across multiple generation runs")
print("\n Note: DLBacktrace library prints its own output above.")
print("   The evaluation display below provides structured metrics.")

metrics_multi = run_comprehensive_evaluation(
    result=results_greedy,
    model=model,
    inputs=inputs,
    task_type="generation",
    config=EVALUATION_CONFIG_MULTI,
    tokenizer=tokenizer,
    method_fn=method_fn_multi
)

display_evaluation_results(metrics_multi, "generation")

results_greedy["metrics"] = metrics_multi

print("\nMulti-token generation succeeded!")
print(f"Generated {len(new_tokens)} tokens: {[tokenizer.decode([t]) for t in new_tokens]}")
print(f"Layer-wise analysis completed")
print(f"Evaluation completed")

# ============================================================================
# ADDITIONAL GENERATION STRATEGIES
# ============================================================================
print("\n" + "="*70)
print("ADDITIONAL GENERATION STRATEGIES")
print("="*70)

print("\n>>> Sampling (Temperature + Top-p):")

torch.cuda.empty_cache()

method_sampling = DLBacktraceMethod(config={
    "dl_task": "generation",
    "tokenizer": tokenizer,
    "max_new_tokens": 3,
    "temperature": 0.7,
    "top_p": 0.9,
    "debug": False,
})

try:
    run_sampling = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target_spec,
        method=method_sampling,
        task_type="generation",
        seed=42,
    )
    results_sampling = run_sampling.execute()
    raw_sampling = results_sampling["raw"]
    ru_sampling = results_sampling["resource_usage"]

    new_ids_sampling = raw_sampling.metadata["generated_ids"][0][input_length:]
    new_text_sampling = tokenizer.decode(new_ids_sampling)

    print(f"\n  Input:     {sentence}")
    print(f"  Generated: {new_text_sampling}")
    print(f"  Steps:     {raw_sampling.metadata['num_generation_steps']}")
    print(f"  Duration:  {ru_sampling['duration_sec']:.3f}s")
    print(f"  Throughput: {ru_sampling.get('tokens_per_sec', 0):.4f} tokens/sec")
    print("\n  Temperature + Top-p sampling succeeded!")
except Exception as e:
    print(f"\nSampling failed: {e}")

print("\n>>> Sampling (Temperature + Top-k):")

torch.cuda.empty_cache()

method_topk = DLBacktraceMethod(config={
    "dl_task": "generation",
    "tokenizer": tokenizer,
    "max_new_tokens": 3,
    "temperature": 0.7,
    "top_k": 40,
    "debug": False,
})

try:
    run_topk = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target_spec,
        method=method_topk,
        task_type="generation",
        seed=42,
    )
    results_topk = run_topk.execute()
    raw_topk = results_topk["raw"]
    ru_topk = results_topk["resource_usage"]

    new_ids_topk = raw_topk.metadata["generated_ids"][0][input_length:]
    new_text_topk = tokenizer.decode(new_ids_topk)

    print(f"\n  Input:     {sentence}")
    print(f"  Generated: {new_text_topk}")
    print(f"  Steps:     {raw_topk.metadata['num_generation_steps']}")
    print(f"  Duration:  {ru_topk['duration_sec']:.3f}s")
    print(f"  Throughput: {ru_topk.get('tokens_per_sec', 0):.4f} tokens/sec")
except Exception as e:
    print(f"\nTop-k sampling failed: {e}")

print("\n>>> Beam Search:")

torch.cuda.empty_cache()

method_beam = DLBacktraceMethod(config={
    "dl_task": "generation",
    "tokenizer": tokenizer,
    "num_beams": 2,
    "num_return_sequences": 1,
    "length_penalty": 1.0,
    "early_stopping": True,
    "max_new_tokens": 3,
    "min_new_tokens": 1,
    "debug": False,
})

try:
    run_beam = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target_spec,
        method=method_beam,
        task_type="generation",
        seed=42,
    )
    results_beam = run_beam.execute()
    raw_beam = results_beam["raw"]
    ru_beam = results_beam["resource_usage"]

    new_ids_beam = raw_beam.metadata["generated_ids"][0][input_length:]
    new_text_beam = tokenizer.decode(new_ids_beam)

    print(f"\n  Input:     {sentence}")
    print(f"  Generated: {new_text_beam}")
    print(f"  Steps:     {raw_beam.metadata['num_generation_steps']}")
    print(f"  Duration:  {ru_beam['duration_sec']:.3f}s")
    print(f"  Throughput: {ru_beam.get('tokens_per_sec', 0):.4f} tokens/sec")
except Exception as e:
    print(f"\nBeam search failed: {e}")
