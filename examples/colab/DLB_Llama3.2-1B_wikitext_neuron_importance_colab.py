"""
DLBacktrace Dataset-level Neuron Importance — LLaMA 3.2-1B on WikiText-2

Runs DLBacktrace (single-token generation) over N samples from wikitext-2-raw-v1
and aggregates per-neuron output-channel importance scores for prunable layers
(Linear, Embedding) and optionally shape-preserving leaf layers (SiLU, ReLU).

Key differences from LRP and IG:
  - DLB traces the FX computation graph and stores relevance for the DATA INPUTS
    of each node in all_wt. Output activations are resolved via FX graph child
    BFS — not a linear index shift.
  - float32 required — bfloat16 causes FX tracing failures. ImportanceScorer
    handles this internally: it casts the model to float32 per sample.
  - A fresh DLBacktraceMethod is created per sample because DLB re-traces the
    model graph for each new sequence length.
  - normalize_per_sample=False by default — DLB does not propagate a per-sample
    scalar output backwards, so total attribution mass is not tied to model
    confidence the way LRP/IG totals are.
  - Use ImportanceScorer for DLB. CalibrationRunner reads layer_wise_neuron_relevance, which
    DLB fills only when its node-to-module map is available (see interpsuite/query/_constants.py);
    that path has not been checked for pruning.

layer_filter options:
  "prunable" — Linear + Embedding only (114 layers for LLaMA 3.2-1B)
  "all"      — also includes SiLU/ReLU/GELU (130 layers for LLaMA 3.2-1B)
               LlamaRMSNorm is excluded: 8 FX nodes per path, no single output tensor.

Results are printed and held in memory as importance dict.
Your teammate accesses this dict directly — no files, no transfer.

Copy each CELL section into a separate Colab cell and run in order.
"""

# ═══════════════════════════════════════════════════════════════════════════
# CELL 1: Install InterpSuite
# ═══════════════════════════════════════════════════════════════════════════

USERNAME = "Lexsi-Labs"
REPO     = "interpsuite"
BRANCH   = "main"

REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}

import torch
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 3: Configuration
# ═══════════════════════════════════════════════════════════════════════════

# ── Hugging Face token (required for LLaMA) ──
HF_TOKEN = None  # Set to your token: "hf_..."
# Get token from: https://huggingface.co/settings/tokens
# Accept license at: https://huggingface.co/meta-llama/Llama-3.2-1B


# ── How many samples to run ──
# DLB re-traces the model graph per sample — slower than LRP for long sequences.
# Start with 10 to verify everything works, then increase to 100+.
N_SAMPLES = 10

# Shuffle the dataset before sampling so we don't always use the first N sentences
SHUFFLE_SEED = 42

# layer_filter: "prunable" = Linear + Embedding (114 layers)
#               "all"      = + SiLU/ReLU/GELU   (130 layers)
LAYER_FILTER = "prunable"

print(f"Config:")
print(f"  N_SAMPLES    = {N_SAMPLES}  (change to 100+ for full run)")
print(f"  SHUFFLE_SEED = {SHUFFLE_SEED}")
print(f"  LAYER_FILTER = {LAYER_FILTER!r}")
print(f"  Note: float32 required for DLB FX tracing (vs bfloat16 for LRP/IG)")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 4: Load Model and Tokenizer
# ═══════════════════════════════════════════════════════════════════════════

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "meta-llama/Llama-3.2-1B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
print(f"Tokenizer loaded: {MODEL_NAME}")

# Load raw HuggingFace model — ImportanceScorer handles DLB wrapping internally.
# It casts to float32 per sample (required for FX tracing) and builds the
# correct wrapper structure (self.model = inner model) automatically.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,   # loaded in bfloat16 to save memory
    device_map="cuda",
    token=HF_TOKEN,
).eval()

print(f"Model loaded: {MODEL_NAME}")
print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
print(f"  Note: ImportanceScorer casts to float32 internally for DLB FX tracing.")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 5: Run DLBacktrace and Aggregate Neuron Importance
# ═══════════════════════════════════════════════════════════════════════════

from interpsuite import ImportanceScorer

# ImportanceScorer with method="DLBacktrace":
#   - Auto-loads WikiText-2 train split, filters empty lines and headers
#   - Shuffles with SHUFFLE_SEED, uses first N_SAMPLES sentences
#   - Creates a fresh DLBacktraceMethod per sample (DLB re-traces the FX graph
#     for each new sequence length — reusing the same instance would fail)
#   - Resolves output activations via FX graph child BFS:
#       * Prunable layers (Linear, Embedding): BFS finds the child node whose
#         all_wt slice matches weight.shape[0], sums across all matching children
#       * Shape-preserving leaves (SiLU, ReLU): all_wt[node] used directly
#   - normalize_per_sample=False (default for DLB): DLB does not propagate a
#     per-sample scalar backwards, so total mass is not tied to confidence
#   - Mean aggregation across N_SAMPLES samples
#
# layer_filter="prunable": Linear + Embedding only (114 layers for LLaMA 3.2-1B)
# layer_filter="all":      + SiLU/ReLU/GELU      (130 layers for LLaMA 3.2-1B)
#   LlamaRMSNorm excluded: 8 FX nodes per path, no single output tensor possible.

print(f"Running DLBacktrace over {N_SAMPLES} WikiText-2 samples...")
print(f"Note: DLB re-traces the FX graph per sample — slower for long sequences.")

scorer = ImportanceScorer(
    model=model,                  # raw AutoModelForCausalLM — DLB wrapping handled internally
    method="DLBacktrace",
    dataset="wikitext-2",         # auto-loaded and tokenized internally
    tokenizer=tokenizer,
    n_samples=N_SAMPLES,
    task_type="generation",
    layer_filter=LAYER_FILTER,
    dlb_tokenizer=tokenizer,      # required for DLB generation
)
importance = scorer.run()
# {layer_name: Tensor[neurons]} — output-channel scores, ready for pruning

print(f"\nDone.")
print(f"Total layers scored: {len(importance)}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 6: Print Layer Names, Tensors, Top/Bottom 10
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print(f"ALL LAYERS — {len(importance)} layers  ({N_SAMPLES} samples, filter={LAYER_FILTER!r})")
print("=" * 70)
for name, tensor in importance.items():
    print(f"{name}: {tensor}")

print()
print("=" * 70)
print("TOP 10 MOST IMPORTANT LAYERS (by mean neuron score)")
print("=" * 70)
top10 = sorted(importance.items(), key=lambda x: x[1].mean().item(), reverse=True)[:10]
for name, scores in top10:
    print(f"  {name:<60} shape={tuple(scores.shape)}  mean={scores.mean().item():.6f}")

print()
print("=" * 70)
print("BOTTOM 10 LEAST IMPORTANT LAYERS (prune these first)")
print("=" * 70)
bottom10 = sorted(importance.items(), key=lambda x: x[1].mean().item())[:10]
for name, scores in bottom10:
    print(f"  {name:<60} shape={tuple(scores.shape)}  mean={scores.mean().item():.6f}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 7: How To Access This Data
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("HOW TO ACCESS THE DATA")
print("=" * 70)

# importance: {layer_name: Tensor[out_dim]}
# Prunable layers (+ SiLU/ReLU if layer_filter="all"). 1D tensor per layer.
# Each value = mean(abs(output_activation_relevance)) per output neuron, dataset-level.

# Iterate all layers
print("\nAll layers (name → shape → mean score):")
for layer_name, scores in importance.items():
    print(f"  {layer_name}: shape={tuple(scores.shape)}, mean={scores.mean().item():.4f}")

# Access a specific layer by name
first_layer = list(importance.keys())[0]
first_scores = importance[first_layer]
print(f"\nExample — '{first_layer}':")
print(f"  Shape: {tuple(first_scores.shape)}")
print(f"  Min:   {first_scores.min().item():.6f}")
print(f"  Max:   {first_scores.max().item():.6f}")
print(f"  Mean:  {first_scores.mean().item():.6f}")

# Rank all neurons globally across all layers
all_flat = torch.cat([v.flatten() for v in importance.values()])
threshold_30pct = torch.quantile(all_flat, 0.30)
print(f"\nGlobal neuron ranking:")
print(f"  Total neurons across all layers: {all_flat.numel()}")
print(f"  Bottom 30% threshold: {threshold_30pct:.6f}")
print(f"  Neurons below threshold (prune candidates): {(all_flat < threshold_30pct).sum().item()}")
