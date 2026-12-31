"""
LRP Dataset-level Neuron Importance — LLaMA 3.2-1B on WikiText-2

Runs LRP (single-token generation) over N samples from wikitext-2-raw-v1
and aggregates per-neuron importance scores for ALL layers tracked by LRP.

Uses the standard InterpSuite workflow:
  ExplanationRun → raw.get_neuron_scores() → 1D tensor per layer, no filtering.

Results are printed and held in memory as importance_all dict.
Your teammate accesses this dict directly — no files, no transfer.

Copy each CELL section into a separate Colab cell and run in order.
"""

# ═══════════════════════════════════════════════════════════════════════════
# CELL 1: Install Dependencies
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
# Start with 10 to verify everything works, then increase to 500+
N_SAMPLES = 10

# Shuffle the dataset before sampling so we don't always use the first N sentences
SHUFFLE_SEED = 42

# Sequence length cap
MAX_LENGTH = None   # None = no truncation (recommended)

print(f"Config:")
print(f"  N_SAMPLES    = {N_SAMPLES}  (change to 500+ for full run)")
print(f"  SHUFFLE_SEED = {SHUFFLE_SEED}")
print(f"  MAX_LENGTH   = {MAX_LENGTH if MAX_LENGTH else 'no truncation (natural sentence length)'}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 4: Load Model and Tokenizer
# ═══════════════════════════════════════════════════════════════════════════

import torch
import torch.nn as nn
import warnings
from transformers import AutoTokenizer
from transformers.models.llama import modeling_llama

warnings.filterwarnings('ignore', message='already patched')
warnings.filterwarnings('ignore', message='Failed to patch')

MODEL_NAME = "meta-llama/Llama-3.2-1B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
print(f"Tokenizer loaded: {MODEL_NAME}")


class LlamaForLRP(nn.Module):
    """LLaMA wrapper for InterpSuite LRP — returns logits, exposes embeddings."""
    def __init__(self, model_name, token=None):
        super().__init__()
        self.llama = modeling_llama.LlamaForCausalLM.from_pretrained(
            model_name,
            device_map='cuda',
            torch_dtype=torch.bfloat16,
            token=token,
        )

    def forward(self, input_ids=None, attention_mask=None,
                inputs_embeds=None, **kwargs):
        return self.llama(
            input_ids=input_ids if inputs_embeds is None else None,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=False,  # required for LRP
        ).logits

    def get_input_embeddings(self):
        return self.llama.get_input_embeddings()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LlamaForLRP(MODEL_NAME, token=HF_TOKEN).eval()
print(f"Model loaded: {MODEL_NAME}")
print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 5: Load WikiText-2 Dataset
# ═══════════════════════════════════════════════════════════════════════════

from datasets import load_dataset
import random

raw_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

# Filter: remove empty lines and section headers (= ... =)
texts = [
    row["text"].strip()
    for row in raw_dataset
    if row["text"].strip() and not row["text"].strip().startswith("=")
]

# Shuffle so we sample randomly, not always the first N sentences
random.seed(SHUFFLE_SEED)
random.shuffle(texts)

print(f"WikiText-2 train: {len(raw_dataset)} raw rows → {len(texts)} usable sentences")
print(f"  Shuffled with seed={SHUFFLE_SEED}, using first {N_SAMPLES} after shuffle")
print(f"  Example: '{texts[0][:100]}'")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 6: Run LRP and Aggregate Neuron Importance (All Layers)
# ═══════════════════════════════════════════════════════════════════════════

from interpsuite import CalibrationRunner
from interpsuite.core.target import MaxLogitTarget

# CalibrationRunner wraps the ExplanationRun loop internally:
#   - Runs LRP on each batch (batch_size=1 here)
#   - Applies neuron_1d shape: abs().mean(dim=(batch,seq)) → [hidden_dim] per layer
#   - Aggregates across all batches with reduce="mean"
#   - Returns CalibrationResult with .neuron_importance dict
#
# signed=False: take abs() before reducing (magnitude of participation).
# signed=True (default) would keep signs and allow cancellation — wrong for pruning.
# layer_kind=None: no filtering — all hooked layers included.
# shape_mode="neuron_1d": keeps last dim (hidden/neurons), reduces all others.

runner = CalibrationRunner(
    method_name="LRP",
    target_spec=MaxLogitTarget(),   # explain the predicted next token
    task_type="generation",
    reduce="mean",                  # mean across samples (cross-sample aggregation)
    signed=False,                   # abs() first, then reduce — magnitude not direction
    shape_mode="neuron_1d",         # → 1D tensor per layer
    neuron_aggregate="mean",        # mean over (batch, seq) within each sample
                                    # — length-independent: a neuron firing equally
                                    # strongly on 10-token and 100-token sentences
                                    # gets the same score. Use "sum" only if all
                                    # sequences have the same length.
    method_config={"return_layer_wise": True},
)

def wikitext_batches(texts, tokenizer, max_length, n_samples, device):
    """Yield one tokenized sample at a time as inputs dict."""
    for text in texts[:n_samples]:
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=(max_length is not None),
            max_length=max_length,
            padding=False,
        )
        if enc["input_ids"].shape[1] < 2:
            continue
        yield {k: v.to(device) for k, v in enc.items()}

print(f"Running LRP over {N_SAMPLES} WikiText-2 samples via CalibrationRunner...")

result = runner.run(
    model=model,
    batches=wikitext_batches(texts, tokenizer, MAX_LENGTH, N_SAMPLES, device),
    layer_kind=None,   # all layers, no filtering
    # max_batches not set — generator already limits to N_SAMPLES texts,
    # and skips any that are too short. result.n_samples_seen reflects
    # the actual number processed.
)

importance_all = result.neuron_importance  # {layer_name: Tensor[out_dim]}

print(f"\nProcessed: {result.n_samples_seen} samples (out of {N_SAMPLES} requested)")
print(f"Total layers: {len(importance_all)}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 7: Print Layer Names, Tensors, Top/Bottom 10
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print(f"ALL LAYERS — {len(importance_all)} layers  ({result.n_samples_seen} samples)")
print("=" * 70)
for name, tensor in importance_all.items():
    print(f"{name}: {tensor}")

print()
print("=" * 70)
print("TOP 10 MOST IMPORTANT LAYERS (by mean neuron score)")
print("=" * 70)
top10 = sorted(importance_all.items(), key=lambda x: x[1].mean().item(), reverse=True)[:10]
for name, scores in top10:
    print(f"  {name:<60} shape={tuple(scores.shape)}  mean={scores.mean().item():.6f}")

print()
print("=" * 70)
print("BOTTOM 10 LEAST IMPORTANT LAYERS (prune these first)")
print("=" * 70)
bottom10 = sorted(importance_all.items(), key=lambda x: x[1].mean().item())[:10]
for name, scores in bottom10:
    print(f"  {name:<60} shape={tuple(scores.shape)}  mean={scores.mean().item():.6f}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 8: How To Accesses This Data
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("HOW TO ACCESS THE DATA")
print("=" * 70)

# importance_all: {layer_name: Tensor[out_dim]}
# All layers LXT hooked — no filtering. 1D tensor per layer.
# Each value = mean(abs(activation × gradient)) over (batch, seq, samples).

# Iterate all layers
print("\nAll layers (name → shape → mean score):")
for layer_name, scores in importance_all.items():
    print(f"  {layer_name}: shape={tuple(scores.shape)}, mean={scores.mean().item():.4f}")

# Access a specific layer by name
first_layer = list(importance_all.keys())[0]
first_scores = importance_all[first_layer]
print(f"\nExample — '{first_layer}':")
print(f"  Shape: {tuple(first_scores.shape)}")
print(f"  Min:   {first_scores.min().item():.6f}")
print(f"  Max:   {first_scores.max().item():.6f}")
print(f"  Mean:  {first_scores.mean().item():.6f}")

# Per-layer stats from CalibrationResult (mean, std, max, min, n_neurons)
print(f"\nPer-layer stats for '{first_layer}':")
print(f"  {result.per_layer_stats[first_layer]}")

# Rank all neurons globally across all layers
all_flat = torch.cat([v.flatten() for v in importance_all.values()])
threshold_30pct = torch.quantile(all_flat, 0.30)
print(f"\nGlobal neuron ranking:")
print(f"  Total neurons across all layers: {all_flat.numel()}")
print(f"  Bottom 30% threshold: {threshold_30pct:.6f}")
print(f"  Neurons below threshold (prune candidates): {(all_flat < threshold_30pct).sum().item()}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 9: ImportanceScorer — Unified Interface for Your Teammate
# ═══════════════════════════════════════════════════════════════════════════

# ImportanceScorer is the single class your teammate uses for all methods.
# It handles dataset loading, model wrapping, and aggregation internally.
# The raw AutoModelForCausalLM is passed directly — no manual wrapper needed.

from transformers import AutoModelForCausalLM
from interpsuite import ImportanceScorer

raw_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
    token=HF_TOKEN,
).eval()

scorer = ImportanceScorer(
    model=raw_model,              # raw HF model — auto-wrapped internally
    method="LRP",
    dataset="wikitext-2",         # auto-loaded and tokenized internally
    tokenizer=tokenizer,
    n_samples=N_SAMPLES,
    task_type="generation",
    layer_filter="all",           # "prunable" for Linear/Conv/Embedding only
)
importance_scorer = scorer.run()
# {layer_name: Tensor[neurons]} — identical format to importance_all above

print(f"ImportanceScorer result: {len(importance_scorer)} layers")
print(f"  Same interface works for IG: method='IntegratedGradients', n_steps=50")
print(f"  Same interface works for DLB: method='DLBacktrace', dlb_tokenizer=tokenizer")
