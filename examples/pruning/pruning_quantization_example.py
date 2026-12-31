"""
Comprehensive Example: Using InterpSuite Layer-Wise Data for Pruning and Quantization

This example demonstrates how to use InterpSuite's layer-wise relevance data
for both pruning (neuron-level) and quantization (layer-level) operations.

Key Features:
- Captures ALL weight-bearing and normalization layers
- Provides neuron-level detail for pruning
- Provides layer-level scores for quantization
- Works with both transformers (BERT, GPT, LLaMA) and CNNs (VGG, ResNet)
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import LogitTarget
from interpsuite.core.methods.relevance import LRPMethod

# ============================================================================
# SETUP: Load Model
# ============================================================================
MODEL_NAME = "textattack/bert-base-uncased-SST-2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class BERTForLRP(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.bert = AutoModelForSequenceClassification.from_pretrained(model_name)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None, **kwargs):
        return self.bert(
            input_ids=input_ids if inputs_embeds is None else None,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds
        ).logits
    
    def get_input_embeddings(self):
        return self.bert.bert.embeddings.word_embeddings

model = BERTForLRP(MODEL_NAME).eval()
print(f"Model loaded: {MODEL_NAME}")

# ============================================================================
# COMPUTE LRP WITH LAYER-WISE RELEVANCE
# ============================================================================
sentence = "This movie is absolutely fantastic!"
inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True)

# Get prediction
with torch.no_grad():
    logits = model(**inputs)
    pred_class = logits.argmax(dim=-1).item()

print(f"\nInput: {sentence}")
print(f"Predicted class: {pred_class} (0=negative, 1=positive)")

# Create LRP method with layer-wise relevance enabled
method = LRPMethod(config={
    'return_layer_wise': True,  # CRITICAL: Enable layer-wise collection
    'verbose': False
})

target_spec = LogitTarget(class_idx=pred_class)

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method,
    task_type="text-classification",
    seed=42
)

print("\n" + "="*80)
print("COMPUTING LRP WITH COMPREHENSIVE LAYER-WISE DATA")
print("="*80)
results = run.execute()
raw = results["raw"]

# ============================================================================
# INSPECT LAYER-WISE DATA
# ============================================================================
print("\n" + "="*80)
print("LAYER-WISE DATA SUMMARY")
print("="*80)

print(f"\nTotal layers tracked: {raw.metadata['num_layers']}")
print(f"Prunable layers: {raw.metadata.get('linear_layers', 'N/A')} (Linear, Conv, Embedding)")
print(f"All layers: {raw.metadata.get('all_layers', 'N/A')} (all weight-bearing + normalization)")

# Show layer types
layer_types = {}
for layer_name in raw.metadata['layer_wise_relevance'].keys():
    # Extract layer type from name
    if 'linear' in layer_name.lower() or 'dense' in layer_name.lower():
        layer_type = 'Linear'
    elif 'conv' in layer_name.lower():
        layer_type = 'Conv'
    elif 'norm' in layer_name.lower():
        layer_type = 'Norm'
    elif 'embedding' in layer_name.lower():
        layer_type = 'Embedding'
    else:
        layer_type = 'Other'
    layer_types[layer_type] = layer_types.get(layer_type, 0) + 1

print(f"\nLayer type breakdown: {layer_types}")

# Show example layers
print(f"\nExample layers (first 10):")
for i, layer_name in enumerate(list(raw.metadata['layer_wise_relevance'].keys())[:10]):
    shape = raw.metadata['layer_conservation_info'][layer_name]['shape']
    neuron_count = raw.metadata['layer_conservation_info'][layer_name]['neuron_count']
    print(f"  {i+1}. {layer_name}")
    print(f"     Shape: {shape}, Neurons: {neuron_count}")

# ============================================================================
# PRUNING: Get Per-Neuron Importance Scores
# ============================================================================
print("\n" + "="*80)
print("PRUNING: PER-NEURON IMPORTANCE SCORES")
print("="*80)

# Get pruning scores (one score per neuron/filter) — weight-bearing layers only
pruning_scores = raw.get_prunable_neuron_scores(aggregate='sum')

print(f"\nPruning scores computed for {len(pruning_scores)} layers")
print(f"Each layer has one score per neuron/filter")

# Show examples
print(f"\nExample pruning scores:")
for i, (layer_name, scores) in enumerate(list(pruning_scores.items())[:5]):
    print(f"\n{i+1}. {layer_name}")
    print(f"   Neuron count: {scores.shape[0]}")
    print(f"   Score range: [{scores.min():.6f}, {scores.max():.6f}]")
    print(f"   Top 3 neurons: {scores.topk(3).indices.tolist()}")
    print(f"   Top 3 scores: {scores.topk(3).values.tolist()}")

# ============================================================================
# PRUNING WORKFLOW: Global Neuron Pruning
# ============================================================================
print("\n" + "="*80)
print("PRUNING WORKFLOW: GLOBAL NEURON PRUNING")
print("="*80)

# 1. Flatten all neuron scores
all_scores = torch.cat([scores.flatten() for scores in pruning_scores.values()])
print(f"\nTotal neurons across all layers: {len(all_scores):,}")

# 2. Determine pruning threshold (e.g., prune bottom 20%)
pruning_percentage = 0.20
threshold = torch.quantile(all_scores, pruning_percentage)
print(f"Pruning {pruning_percentage*100}% of neurons")
print(f"Threshold: {threshold:.6f}")

# 3. Identify neurons to prune per layer
pruning_plan = {}
total_neurons = 0
total_pruned = 0

for layer_name, scores in pruning_scores.items():
    # Find neurons below threshold
    prune_mask = scores < threshold
    neurons_to_prune = prune_mask.sum().item()
    total_neurons_in_layer = len(scores)
    
    pruning_plan[layer_name] = {
        'total_neurons': total_neurons_in_layer,
        'neurons_to_prune': neurons_to_prune,
        'prune_percentage': 100 * neurons_to_prune / total_neurons_in_layer,
        'prune_indices': prune_mask.nonzero(as_tuple=True)[0].tolist()
    }
    
    total_neurons += total_neurons_in_layer
    total_pruned += neurons_to_prune

print(f"\nPruning plan:")
print(f"  Total neurons: {total_neurons:,}")
print(f"  Neurons to prune: {total_pruned:,} ({100*total_pruned/total_neurons:.2f}%)")

# Show per-layer breakdown (first 10 layers)
print(f"\nPer-layer pruning (first 10 layers):")
for i, (layer_name, plan) in enumerate(list(pruning_plan.items())[:10]):
    print(f"  {i+1}. {layer_name}")
    print(f"     Prune {plan['neurons_to_prune']}/{plan['total_neurons']} neurons ({plan['prune_percentage']:.1f}%)")

# ============================================================================
# QUANTIZATION: Get Per-Layer Importance Scores
# ============================================================================
print("\n" + "="*80)
print("QUANTIZATION: PER-LAYER IMPORTANCE SCORES")
print("="*80)

# Get quantization scores (one score per layer)
quantization_scores = raw.get_quantization_scores(aggregate='sum')

print(f"\nQuantization scores computed for {len(quantization_scores)} layers")
print(f"Each layer has one scalar importance score")

# Rank layers by importance
sorted_layers = sorted(quantization_scores.items(), key=lambda x: x[1], reverse=True)

print(f"\nTop 10 most important layers:")
for i, (layer_name, score) in enumerate(sorted_layers[:10]):
    print(f"  {i+1}. {layer_name}: {score:.2f}")

print(f"\nBottom 10 least important layers:")
for i, (layer_name, score) in enumerate(sorted_layers[-10:]):
    print(f"  {i+1}. {layer_name}: {score:.2f}")

# ============================================================================
# QUANTIZATION WORKFLOW: Mixed-Precision Assignment
# ============================================================================
print("\n" + "="*80)
print("QUANTIZATION WORKFLOW: MIXED-PRECISION ASSIGNMENT")
print("="*80)

# Define bit-width assignment based on importance percentiles
scores_tensor = torch.tensor([score for _, score in sorted_layers])
high_threshold = torch.quantile(scores_tensor, 0.7)  # Top 30%
medium_threshold = torch.quantile(scores_tensor, 0.3)  # Middle 40%

print(f"\nBit-width assignment thresholds:")
print(f"  8-bit (high importance): score > {high_threshold:.2f}")
print(f"  4-bit (medium importance): {medium_threshold:.2f} < score ≤ {high_threshold:.2f}")
print(f"  2-bit (low importance): score ≤ {medium_threshold:.2f}")

# Assign bit-widths
quantization_plan = {}
bit_width_counts = {8: 0, 4: 0, 2: 0}

for layer_name, score in quantization_scores.items():
    if score > high_threshold:
        bit_width = 8
    elif score > medium_threshold:
        bit_width = 4
    else:
        bit_width = 2
    
    quantization_plan[layer_name] = {
        'importance_score': score,
        'bit_width': bit_width
    }
    bit_width_counts[bit_width] += 1

print(f"\nQuantization plan:")
print(f"  8-bit layers: {bit_width_counts[8]} ({100*bit_width_counts[8]/len(quantization_plan):.1f}%)")
print(f"  4-bit layers: {bit_width_counts[4]} ({100*bit_width_counts[4]/len(quantization_plan):.1f}%)")
print(f"  2-bit layers: {bit_width_counts[2]} ({100*bit_width_counts[2]/len(quantization_plan):.1f}%)")

# Show examples
print(f"\nExample bit-width assignments (first 10 layers):")
for i, (layer_name, plan) in enumerate(list(quantization_plan.items())[:10]):
    print(f"  {i+1}. {layer_name}")
    print(f"     Importance: {plan['importance_score']:.2f} → {plan['bit_width']}-bit")

# ============================================================================
# MIXED STRATEGY: Pruning + Quantization
# ============================================================================
print("\n" + "="*80)
print("MIXED STRATEGY: PRUNING + QUANTIZATION")
print("="*80)

print("\nCombining both strategies:")
print("1. First prune neurons within each layer (20% globally)")
print("2. Then quantize remaining weights based on layer importance")

# Calculate model size reduction
original_params = sum(p.numel() for p in model.parameters())
pruned_params = original_params * (1 - pruning_percentage)

# Build a name→param_count map from the actual model weights so the
# compression estimate uses real parameter counts, not output-dim neuron counts.
param_counts = {}
for param_name, param in model.named_parameters():
    # Map "bert.bert.encoder.layer.0.attention.self.query.weight" →
    #      "bert.bert.encoder.layer.0.attention.self.query"
    layer_path = param_name.rsplit('.weight', 1)[0].rsplit('.bias', 1)[0]
    param_counts[layer_path] = param_counts.get(layer_path, 0) + param.numel()

# Estimate quantized bits: for each tracked layer sum (bit_width × remaining_params)
# where remaining_params = total_params × (1 - prune_fraction).
# We restrict to layers present in both plans and known to the model's param map.
quantized_bits = 0
tracked_params = 0
for layer_name, plan in quantization_plan.items():
    if layer_name not in pruning_plan:
        continue
    n_params = param_counts.get(layer_name)
    if n_params is None:
        continue
    prune_frac = (pruning_plan[layer_name]['neurons_to_prune'] /
                  pruning_plan[layer_name]['total_neurons'])
    quantized_bits += plan['bit_width'] * n_params * (1 - prune_frac)
    tracked_params += n_params

baseline_bits = tracked_params * 32  # compare apples-to-apples
compression_ratio = baseline_bits / quantized_bits if quantized_bits > 0 else float('inf')

print(f"\nModel compression estimate (tracked layers only):")
print(f"  Original parameters: {original_params:,}")
print(f"  After pruning (20%): {int(pruned_params):,} parameters")
print(f"  After quantization: ~{compression_ratio:.1f}x compression")
print(f"  Final model size: ~{100/compression_ratio:.1f}% of original")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("SUMMARY")
print("="*80)

print(f"""
Layer-wise data successfully collected for {raw.metadata['num_layers']} layers

Data formats available:
1. layer_wise_relevance: Summed over neurons (for analysis)
2. layer_wise_neuron_relevance: Full neuron detail (for PRUNING)
3. layer_wise_raw_relevance: Raw gradients (for reference)

Pruning capabilities:
- {raw.metadata.get('linear_layers', 'N/A')} prunable layers (Linear, Conv, Embedding)
- Per-neuron importance scores available
- Global or per-layer pruning strategies supported

Quantization capabilities:
- {raw.metadata.get('all_layers', 'N/A')} quantizable layers (all weight-bearing + normalization)
- Per-layer importance scores available
- Mixed-precision assignment supported

Next steps:
1. Apply pruning masks to model using PyTorch's torch.nn.utils.prune
2. Apply quantization using torch.quantization or custom quantizers
3. Fine-tune pruned/quantized model to recover accuracy
4. Evaluate compressed model performance
""")

print("="*80)
print("EXAMPLE COMPLETE")
print("="*80)
