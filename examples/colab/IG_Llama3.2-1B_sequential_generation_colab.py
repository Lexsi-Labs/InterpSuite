# Integrated Gradients Sequential Attribution for Multi-Token Generation with LLaMA 3.2 - Colab Notebook
# This demonstrates sequential attribution using Integrated Gradients for multi-token text generation
# Each generated token is explained independently, producing an attribution matrix

USERNAME = "Lexsi-Labs"
REPO     = "interpsuite"
BRANCH   = "main"

REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}

# ============================================================================
# IMPORTS
# ============================================================================
import warnings
warnings.filterwarnings('ignore')  # Suppress all warnings from the start

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer
from transformers.models.llama import modeling_llama
from interpsuite.core.run import ExplanationRun, GenerationConfig
from interpsuite.core.target import MaxLogitTarget
from interpsuite.core.methods.gradient import IntegratedGradients

# Comprehensive warning suppression
import warnings
import logging

# Comprehensive warning suppression
warnings.filterwarnings('ignore')  # Suppress all warnings
warnings.simplefilter('ignore')


# Set environment variable to suppress CUDA deterministic warnings
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

# Additional warning suppression for transformers and torch
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)
logging.getLogger("lxt").setLevel(logging.ERROR)

# Disable all warnings at the Python level
import sys
if not sys.warnoptions:
    warnings.simplefilter("ignore")

print("="*60)
print("INTEGRATED GRADIENTS SEQUENTIAL ATTRIBUTION FOR MULTI-TOKEN GENERATION")
print("="*60)
print("\nWHAT THIS DEMONSTRATES:")
print("   - Sequential attribution: Explain each generated token independently")
print("   - Attribution matrix: [input_tokens × generated_tokens]")
print("   - Free generation: Model chooses tokens naturally")
print("   - Method agnostic: Works with IG, LRP, Saliency, etc.")
print("\nHOW IT WORKS:")
print("   1. Generate token 1 → Explain why model chose it")
print("   2. Add token 1 to context → Generate token 2 → Explain")
print("   3. Repeat for N tokens → Build attribution matrix")
print("\nCOMPARISON WITH SINGLE-TOKEN IG:")
print("   - Single-token: Explains 1 token given fixed context")
print("   - Sequential: Explains N tokens with growing context")
print("   - Matrix shows how input importance evolves during generation")
print("="*60)

# ============================================================================
# HUGGING FACE TOKEN SETUP
# ============================================================================
print("\n" + "="*60)
print("HUGGING FACE TOKEN SETUP")
print("="*60)
print("\nLLaMA 3.2 requires accepting the license and providing a HF token.")
print("Steps:")
print("1. Go to: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct")
print("2. Click 'Agree and access repository'")
print("3. Get your token from: https://huggingface.co/settings/tokens")
print("4. Set it below:\n")

# Set your Hugging Face token here
HF_TOKEN = None # Replace with your token

if HF_TOKEN is None:
    print(" WARNING: No HF_TOKEN set!")
    print("   Please set HF_TOKEN above before running the next cell.")
    print("   Example: HF_TOKEN = 'hf_...'")
else:
    print("HF_TOKEN is set")

# ============================================================================
# SETUP: Load Model and Tokenizer
# ============================================================================
MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
print(f"\n{'='*60}")
print("LOADING MODEL")
print("="*60)
print(f"Model: {MODEL_NAME}")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
    # LLaMA tokenizer doesn't have pad token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print("Tokenizer loaded")
    
    # Load raw model — no wrapper needed for IG.
    # IG uses model.get_input_embeddings() (HF standard API), handles HF dataclass
    # output via outputs.logits, and injects use_cache=False automatically.
    # bfloat16 is fine — IG uses standard PyTorch autograd, not FX tracing.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=HF_TOKEN
    ).eval()
    print("Model loaded")
    
    # Verify device placement
    model_device = next(model.parameters()).device
    print(f"Model device: {model_device}")
    print(f"Model dtype: {next(model.parameters()).dtype}")
    
    # Ensure model is on CUDA if available
    if torch.cuda.is_available() and model_device.type == 'cpu':
        print("Model is on CPU but CUDA is available. Consider moving to GPU for better performance.")
    elif torch.cuda.is_available() and model_device.type == 'cuda':
        print("Model successfully placed on GPU")
    
except Exception as e:
    print(f"Error loading model: {e}")
    print("\nTroubleshooting:")
    print("1. Check your HF_TOKEN is valid")
    print("2. Ensure you've accepted the LLaMA license")
    print("3. Try restarting the runtime")
    raise

# ============================================================================
# EXAMPLE 1: Single-Token Attribution (for comparison)
# ============================================================================
print("\n" + "="*60)
print("EXAMPLE 1: Single-Token Attribution (Baseline)")
print("="*60)

# Test prompt
sentence = "The capital of France is"
inputs = tokenizer(sentence, return_tensors="pt")

# Move inputs to model device
model_device = next(model.parameters()).device
inputs = {k: v.to(model_device) if hasattr(v, 'to') else v for k, v in inputs.items()}

print(f"Input prompt: '{sentence}'")
print(f"Input device: {inputs['input_ids'].device}")
print(f"Model device: {next(model.parameters()).device}")
print(f"Input tokens: {tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])}")

# Create IG method and target
method = IntegratedGradients(config={
    'n_steps': 50,  # Number of interpolation steps
    'return_layer_wise': False  # Disable layer-wise for cleaner output
})
target_spec = MaxLogitTarget()  # Explains the predicted token

# Single-token attribution (current behavior)
run_single = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method,
    task_type="generation",
    seed=42
    # No generation_config = single-token mode
)

print("\nExecuting single-token Integrated Gradients...")
results_single = run_single.execute()

# Extract results
raw_single = results_single["raw"]
canonical_single = results_single["canonical"]

print(f"\nSingle-token results:")
print(f"Method: {raw_single.method_name}")
print(f"Target scalar value: {raw_single.target_scalar_value:.4f}")
print(f"Attribution shape: {canonical_single.values.shape}")
print(f"Integration steps: {raw_single.metadata.get('n_steps', 'N/A')}")

# Show attribution values
input_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
attribution_values = canonical_single.values.float().cpu().numpy()

print(f"\nToken attributions:")
attribution_sum = 0
for token, attr in zip(input_tokens, attribution_values):
    print(f"  '{token}': {attr:.4f}")
    attribution_sum += attr

print(f"\nAttribution statistics:")
print(f"  Attribution sum: {attribution_sum:.6f}")
print(f"  Target scalar: {raw_single.target_scalar_value:.6f}")
print(f"  Mean attribution: {attribution_sum / len(attribution_values):.6f}")
print(f"  Max attribution: {max(attribution_values):.6f}")
print(f"  Min attribution: {min(attribution_values):.6f}")

print("Single-token attribution complete!")

# ============================================================================
# EXAMPLE 2: Sequential Attribution (Multi-Token)
# ============================================================================
print("\n" + "="*60)
print("EXAMPLE 2: Sequential Attribution (Multi-Token)")
print("="*60)

# Same prompt and method
print(f"Input prompt: '{sentence}'")
print("Generating 3 tokens with sequential attribution...")

# Create generation config
gen_config = GenerationConfig(max_new_tokens=3)

# Sequential attribution
run_sequential = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,  # Same MaxLogitTarget
    method=method,
    task_type="generation",
    tokenizer=tokenizer,  # Required for sequential
    generation_config=gen_config,  # Enables sequential mode
    seed=42
)

print("\nExecuting sequential Integrated Gradients...")
results_sequential = run_sequential.execute()

# Extract results
raw_sequential = results_sequential["raw"]
canonical_sequential = results_sequential["canonical"]

print(f"\nSequential results:")
print(f"Method: {raw_sequential.method_name}")
print(f"Generated text: '{raw_sequential.metadata['generated_text']}'")
print(f"Attribution matrix shape: {canonical_sequential.values.shape}")

# Extract data for analysis
attribution_matrix = canonical_sequential.values.float().cpu().numpy()  # [n_input, n_generated]
generated_tokens = raw_sequential.values["generated_tokens"]
step_metadata = raw_sequential.metadata["step_metadata"]

print(f"\nGenerated tokens:")
for i, (token_id, step_info) in enumerate(zip(generated_tokens, step_metadata)):
    token_text = step_info["token_text"]
    target_scalar = step_info.get("target_scalar_value", 0)
    print(f"  Step {i}: {token_id} = '{token_text}' (target: {target_scalar:.6f})")

print("Sequential attribution complete!")

# ============================================================================
# VISUALIZATION: Attribution Matrix Heatmap
# ============================================================================
print("\n" + "="*60)
print("VISUALIZATION: Attribution Matrix Heatmap")
print("="*60)

# Prepare data for visualization
output_tokens = [step_info["token_text"] for step_info in step_metadata]

# Create heatmap
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(
    attribution_matrix,
    xticklabels=output_tokens,
    yticklabels=input_tokens,
    cmap="RdBu_r",
    center=0,
    annot=True,
    fmt='.3f',
    ax=ax,
    cbar_kws={'label': 'Attribution Score'}
)
ax.set_xlabel("Generated Tokens")
ax.set_ylabel("Input Tokens")
ax.set_title("Sequential Attribution Matrix (Integrated Gradients)\nHow input tokens influence each generated token")
plt.tight_layout()
plt.show()

# ============================================================================
# ANALYSIS: Per-Step Attribution Patterns
# ============================================================================
print("\n" + "="*60)
print("ANALYSIS: Per-Step Attribution Patterns")
print("="*60)

def analyze_sequential_attribution(attribution_matrix, step_metadata, input_tokens):
    """Analyze sequential attribution patterns."""
    n_input, n_output = attribution_matrix.shape
    
    analysis = {
        "per_step_statistics": [],
        "step_consistency": [],
        "top_tokens_per_step": [],
        "attribution_evolution": {}
    }
    
    # Per-step analysis
    for step in range(n_output):
        step_attr = attribution_matrix[:, step]
        step_meta = step_metadata[step]
        
        # Statistics
        step_stats = {
            "step": step,
            "token": step_meta.get("token_text", "?"),
            "target_scalar": step_meta.get("target_scalar_value", 0),
            "attribution_sum": step_attr.sum(),
            "attribution_mean": step_attr.mean(),
            "attribution_std": step_attr.std(),
            "attribution_max": step_attr.max(),
            "attribution_min": step_attr.min()
        }
        analysis["per_step_statistics"].append(step_stats)
        
        # Top contributing tokens
        top_k = min(3, n_input)
        top_indices = np.argsort(np.abs(step_attr))[-top_k:][::-1]
        top_tokens = [(input_tokens[i], step_attr[i]) for i in top_indices]
        analysis["top_tokens_per_step"].append(top_tokens)
        
        # Consistency with previous step
        if step > 0:
            prev_attr = attribution_matrix[:, step-1]
            correlation = np.corrcoef(prev_attr, step_attr)[0, 1]
            analysis["step_consistency"].append(correlation)
    
    # Attribution evolution (how each input token's importance changes)
    for i, token in enumerate(input_tokens):
        token_evolution = attribution_matrix[i, :].tolist()
        analysis["attribution_evolution"][token] = token_evolution
    
    return analysis

# Run analysis
analysis = analyze_sequential_attribution(attribution_matrix, step_metadata, input_tokens)

print("Per-step analysis:")
for step_stats in analysis["per_step_statistics"]:
    step = step_stats["step"]
    token_text = step_stats["token"]
    target_scalar = step_stats["target_scalar"]
    attr_sum = step_stats["attribution_sum"]
    attr_mean = step_stats["attribution_mean"]
    
    print(f"\nStep {step}: Generated '{token_text}'")
    print(f"  Target scalar: {target_scalar:.6f}")
    print(f"  Attribution sum: {attr_sum:.6f}")
    print(f"  Attribution mean: {attr_mean:.6f}")
    print(f"  Attribution range: [{step_stats['attribution_min']:.4f}, {step_stats['attribution_max']:.4f}]")
    
    top_tokens = analysis["top_tokens_per_step"][step]
    print(f"  Top attributions:")
    for token, attr in top_tokens:
        print(f"    '{token}': {attr:.4f}")

if len(analysis["step_consistency"]) > 0:
    mean_consistency = np.mean(analysis["step_consistency"])
    print(f"\nStep-to-step consistency:")
    print(f"  Individual correlations: {[f'{c:.3f}' for c in analysis['step_consistency']]}")
    print(f"  Mean correlation: {mean_consistency:.3f}")
    
    if mean_consistency > 0.7:
        print("  High consistency - attribution patterns are stable")
    elif mean_consistency > 0.4:
        print("  ~ Moderate consistency - some attribution drift")
    else:
        print("  Low consistency - significant attribution changes between steps")

# ============================================================================
# COMPARISON: Sequential vs Single-Token Attribution
# ============================================================================
print("\n" + "="*60)
print("COMPARISON: Sequential vs Single-Token Attribution")
print("="*60)

# Compare first step of sequential with single-token
sequential_first_step = attribution_matrix[:, 0]
single_attr = attribution_values

# Compute correlation
correlation = np.corrcoef(single_attr, sequential_first_step)[0, 1]

print(f"Correlation between single-token and sequential (step 0): {correlation:.4f}")

if correlation > 0.95:
    print("High correlation - implementations are consistent")
elif correlation > 0.8:
    print("~ Good correlation - minor differences expected")
else:
    print("Low correlation - potential implementation issue")

# Show side-by-side comparison
print(f"\nSide-by-side comparison:")
print(f"{'Token':<15} {'Single':<10} {'Sequential':<10} {'Diff':<10}")
print("-" * 50)
for i, token in enumerate(input_tokens):
    single_val = single_attr[i].item() if hasattr(single_attr[i], 'item') else single_attr[i]
    sequential_val = sequential_first_step[i].item() if hasattr(sequential_first_step[i], 'item') else sequential_first_step[i]
    diff = abs(single_val - sequential_val)
    print(f"{str(token):<15} {single_val:<10.4f} {sequential_val:<10.4f} {diff:<10.4f}")

# ============================================================================
# ATTRIBUTION EVOLUTION VISUALIZATION
# ============================================================================
print("\n" + "="*60)
print("ATTRIBUTION EVOLUTION: How Input Token Importance Changes")
print("="*60)

# Plot attribution evolution for each input token
fig, ax = plt.subplots(figsize=(12, 6))

for i, token in enumerate(input_tokens):
    token_evolution = attribution_matrix[i, :]
    ax.plot(range(len(output_tokens)), token_evolution, marker='o', label=f"'{token}'")

ax.set_xlabel("Generation Step")
ax.set_ylabel("Attribution Score")
ax.set_title("Attribution Evolution Across Generation Steps (Integrated Gradients)")
ax.set_xticks(range(len(output_tokens)))
ax.set_xticklabels([f"Step {i}\n'{token}'" for i, token in enumerate(output_tokens)])
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================================
# COMPREHENSIVE EVALUATION (Using InterpSuite Evaluation System)
# ============================================================================
print("\n" + "="*60)
print("COMPREHENSIVE EVALUATION")
print("="*60)

from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results

# Configure evaluation for sequential attribution
sequential_eval_config = {
    "sanity_checks": {
        "numeric_validity": True,
        "sensitivity": True,
        "conservation": False  # IG doesn't have strict conservation like LRP
    },
    "faithfulness": {
        "loo_correlation": False,      # Optional (expensive) - can be enabled if needed
        "deletion_curve": False,       # Not applicable for sequential (would change generation)
        "insertion_curve": False,      # Not applicable for sequential (would change generation)
        "loo_batch_size": 16          # Batch size for LOO if enabled
    },
    "dynamics": {
        "attribution_dynamics": True   # How attribution patterns evolve during generation
    },
    "stability": {
        "enabled": True,   # Stability analysis across different seeds
        "num_seeds": 3,    # Number of seeds to test for reproducibility
        "base_seed": 42    # Base seed for comparison
    }
}

print("\nRunning comprehensive evaluation...")

# Method-agnostic evaluation function
def create_ig_method():
    """Create a new IG method instance for evaluation."""
    return IntegratedGradients(config={
        'n_steps': 50,
        'return_layer_wise': False
    })

# Run evaluation
try:
    # Additional warning suppression right before evaluation
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        
        eval_metrics = run_comprehensive_evaluation(
            result=results_sequential,
            model=model,
            inputs=inputs,
            task_type="generation",
            config=sequential_eval_config,
            tokenizer=tokenizer,
            method_fn=create_ig_method  # Method-agnostic: works with any method
        )
    
    # Display results using the unified display function
    display_evaluation_results(eval_metrics, task_type="generation")
    
except Exception as e:
    print(f"\nEvaluation encountered an issue: {e}")
    print("Continuing with manual evaluation summary...")
    
    # Fallback: Show basic matrix statistics
    print(f"\nBasic matrix statistics:")
    print(f"  Shape: {attribution_matrix.shape}")
    print(f"  Mean: {attribution_matrix.mean():.4f}")
    print(f"  Std: {attribution_matrix.std():.4f}")
    print(f"  Range: [{attribution_matrix.min():.4f}, {attribution_matrix.max():.4f}]")

# ============================================================================
# EXAMPLE 3: Sequential Attribution with Layer-Wise Analysis
# ============================================================================
print("\n" + "="*60)
print("EXAMPLE 3: Sequential Attribution with Layer-Wise Analysis")
print("="*60)

print("Generating 2 tokens with layer-wise analysis...")
print("This shows how each layer contributes to the attribution for each generated token.\n")

# Setup inputs and target (if not already done in Example 1)
# You can run this example directly after SETUP section
if 'inputs' not in locals() or 'target_spec' not in locals():
    print("Setting up inputs and target for Example 3...")
    
    # Test prompt
    sentence = "The capital of France is"
    inputs = tokenizer(sentence, return_tensors="pt")
    
    # Move inputs to model device
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    
    # Create target
    target_spec = MaxLogitTarget()
    
    print(f"Input prompt: '{sentence}'")
    print(f"Input tokens: {tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])}\n")

# Create IG method with layer-wise enabled
method_layerwise = IntegratedGradients(config={
    'n_steps': 50,
    'return_layer_wise': True,  # Enable layer-wise analysis
    # Note: layer_wise_pattern filters AFTER collection, so we collect all layers
    # If you want to filter, use: 'layer_wise_pattern': 'model.layers.*'
})

# Create generation config for 2 tokens (fewer for cleaner output)
gen_config_layerwise = GenerationConfig(max_new_tokens=2)

# Sequential attribution with layer-wise
run_layerwise = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method_layerwise,
    task_type="generation",
    tokenizer=tokenizer,
    generation_config=gen_config_layerwise,
    seed=42
)

print("Executing sequential IG with layer-wise analysis...")
results_layerwise = run_layerwise.execute()

# Extract results
raw_layerwise = results_layerwise["raw"]

print(f"\nSequential layer-wise results:")
print(f"Generated text: '{raw_layerwise.metadata['generated_text']}'")
print(f"Attribution matrix shape: {raw_layerwise.values['attribution_matrix'].shape}")

# Check if layer-wise data is available
if raw_layerwise.metadata.get('sequential_layer_wise'):
    print(f"Layer-wise data collected for {len(raw_layerwise.metadata['sequential_layer_wise'])} steps")
    
    # Show layer counting info
    print(f"\nLayer-wise tracking enabled:")
    print(f"  Linear/Conv/Embedding layers: {raw_layerwise.metadata.get('linear_layers', 'N/A')}")
    print(f"  All layers tracked: {raw_layerwise.metadata.get('all_layers', 'N/A')}")
    
    # 1. Compact View (DLBacktrace Style) - Aggregated across all steps
    print("\n1. COMPACT VIEW (Aggregated Across All Steps)")
    print("-" * 80)
    raw_layerwise.print_layer_wise_info_compact()
    
    # 2. Comprehensive Summary - Top layers, layer types, data access guide
    print("\n2. COMPREHENSIVE SUMMARY")
    print("-" * 80)
    raw_layerwise.print_layer_wise_summary()
    
    # 3. Programmatic Access Examples for Sequential Generation
    print("\n3. PROGRAMMATIC ACCESS EXAMPLES (Sequential)")
    print("-" * 80)
    
    sequential_data = raw_layerwise.metadata['sequential_layer_wise']
    print(f"\nSteps tracked: {len(sequential_data)}")
    
    # Example: Access neuron data for step 0
    step_0 = sequential_data[0]
    if 'layer_wise_neuron_relevance' in step_0 and step_0['layer_wise_neuron_relevance']:
        example_layer = list(step_0['layer_wise_neuron_relevance'].keys())[0]
        neuron_data = step_0['layer_wise_neuron_relevance'][example_layer]
        print(f"\nExample - {example_layer} at step 0:")
        print(f"  Shape: {neuron_data.shape}")
        print(f"  Use for: Per-step neuron importance analysis")
    
    # Aggregate neuron importance across all steps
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
    
    # Show top 5 most important layers (aggregated)
    if layer_importance:
        layer_totals = {name: scores.sum().item() for name, scores in layer_importance.items()}
        top_5 = sorted(layer_totals.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"\nTop 5 most important layers (aggregated across all steps):")
        for name, total in top_5:
            print(f"  {name}: {total:.6f}")

else:
    print("No layer-wise data available")
    print("   This may occur if:")
    print("   - return_layer_wise=False in method config")
    print("   - Layer-wise collection failed")

print("\nLayer-wise sequential attribution complete!")

print(f"\nSequential attribution demonstration complete!")
print(f"   Generated text: '{raw_layerwise.metadata['generated_text']}'")
print(f"   Attribution matrix captures how input tokens influence each generated token")
print("="*60)