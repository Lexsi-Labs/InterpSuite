"""
Integrated Gradients Text Generation — Qwen3.5-4B

Demonstrates InterpSuite IG for text generation with Qwen3.5-4B:
  - Single-token attribution (single sample)
  - Single-token attribution (multi-sample aggregation via CalibrationRunner)
  - Multi-token sequential attribution (GenerationConfig)
  - Layer-wise neuron importance scores
  - ImportanceScorer unified interface

IG-specific notes:
  - Pure PyTorch autograd — no LXT, no lxt package needed
  - Runs n_steps forward+backward passes per sample (default 50)
  - Baseline = zero-embedding (PAD token embeddings, id=0)
  - bfloat16 is fine — IG uses standard autograd, not FX tracing
  - No HF token required — Qwen3.5-4B is a public model

Transformers version note:
  - Qwen3.5 uses model_type='qwen3_5' which requires transformers>=5.5.0
  - LXT (needed for LRP) does NOT work with transformers>=5 — use IG for Qwen3.5
  - This colab installs the latest transformers and does NOT install lxt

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

# Note: Qwen3.5 uses model_type='qwen3_5' which requires transformers>=5.5.0.
# LXT does not support transformers>=5, so use IG (not LRP) for Qwen3.5.
!pip install --upgrade transformers

import torch
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 3: Configuration
# ═══════════════════════════════════════════════════════════════════════════

MODEL_NAME   = "Qwen/Qwen3.5-4B"
N_SAMPLES    = 10      # samples for multi-sample aggregation
N_STEPS      = 50      # IG integration steps (20 = fast, 50 = standard)
N_STEPS_SEQ  = 3       # tokens to generate in sequential attribution
SHUFFLE_SEED = 42
MAX_LENGTH   = 128     # truncation for multi-sample run

print(f"Config:")
print(f"  Model:       {MODEL_NAME}")
print(f"  N_SAMPLES:   {N_SAMPLES}  (multi-sample aggregation)")
print(f"  N_STEPS:     {N_STEPS}   (IG integration steps per sample)")
print(f"  N_STEPS_SEQ: {N_STEPS_SEQ}  (sequential generation steps)")
print(f"  MAX_LENGTH:  {MAX_LENGTH}")
print(f"\n  Note: IG runs {N_STEPS} forward+backward passes per sample.")
print(f"  Estimated time: ~{N_SAMPLES * N_STEPS // 60 + 1} min on T4 for {N_SAMPLES} samples.")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 4: Load Model and Tokenizer
# ═══════════════════════════════════════════════════════════════════════════

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
print(f"Tokenizer loaded: {MODEL_NAME}")


class Qwen35ForIG(nn.Module):
    """
    Qwen3.5 wrapper for InterpSuite IG.

    NOTE: This wrapper is kept for clarity but is no longer strictly required.
    InterpSuite's IG handles:
      - HF dataclass output via: outputs.logits if hasattr(outputs, "logits")
      - use_cache=False automatically when the model signature supports it
      - get_input_embeddings() via ModelAdapter using HF standard API

    The wrapper is retained here to make the inputs_embeds routing explicit
    and to document the expected interface for IG with causal LMs.
    """
    def __init__(self, model_name):
        super().__init__()
        self.qwen = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )

    def forward(self, input_ids=None, attention_mask=None,
                inputs_embeds=None, **kwargs):
        return self.qwen(
            input_ids=input_ids if inputs_embeds is None else None,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=False,
        ).logits

    def get_input_embeddings(self):
        return self.qwen.get_input_embeddings()


model = Qwen35ForIG(MODEL_NAME).eval()
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Model loaded: {MODEL_NAME} ({n_params:.0f}M params, bfloat16)")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 5: Single-Sample Single-Token IG
# ═══════════════════════════════════════════════════════════════════════════

# IG formula per layer:
#   contribution = (output - baseline) × avg_gradient_along_path
#   baseline = zero-embedding (all-zeros in embedding space)
#   path = n_steps linear interpolations from baseline to input
#
# MaxLogitTarget: targets the highest-logit token at the last position
# (greedy prediction) — no token ID needed in advance.

from interpsuite import ExplanationRun
from interpsuite.core.methods.gradient import IntegratedGradients
from interpsuite.core.target import MaxLogitTarget

PROMPT = "The capital of France is"

enc = tokenizer(PROMPT, return_tensors="pt", padding=False)
inputs = {k: v.to(device) for k, v in enc.items()}
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

print(f"Prompt: '{PROMPT}'")
print(f"Tokens: {tokens}")

# Predict next token (greedy)
with torch.no_grad():
    logits = model(**inputs)
    next_token_id = logits[0, -1].argmax().item()
    next_token = tokenizer.decode([next_token_id])
print(f"Predicted next token: '{next_token}'")
print(f"Running IG with {N_STEPS} integration steps...")

method = IntegratedGradients(config={
    "return_layer_wise": True,
    "n_steps": N_STEPS,
})
run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=MaxLogitTarget(),
    method=method,
    task_type="generation",
    seed=42,
)
result = run.execute()
raw       = result["raw"]
canonical = result["canonical"]
resource  = result["resource_usage"]

print(f"\nIG complete")
print(f"  Target scalar: {raw.target_scalar_value:.4f}")
print(f"  Duration: {resource['duration_sec']:.3f}s")
print(f"  Peak GPU VRAM (explanation pass): {resource['peak_gpu_vram_gb']:.3f} GB")

# Token-level attribution from canonical output
token_attr = canonical.values
if token_attr.dim() == 2:
    token_attr = token_attr[0]
print(f"\nToken-level attribution (explaining '{next_token}'):")
for tok, score in zip(tokens, token_attr.tolist()):
    bar = "█" * int(abs(score) * 20 / (token_attr.abs().max().item() + 1e-8))
    print(f"  {tok:>20s}  {score:>8.4f}  {bar}")

# Layer-wise neuron scores
neuron_scores = raw.get_neuron_scores(aggregate='mean')
print(f"\nLayer-wise neuron scores: {len(neuron_scores)} layers")
top5 = sorted(neuron_scores.items(), key=lambda x: x[1].mean().item(), reverse=True)[:5]
print("Top 5 most important layers:")
for name, scores in top5:
    print(f"  {name:<55} mean={scores.mean().item():.6f}  shape={tuple(scores.shape)}")

# Prunable layers only (Linear, Embedding)
prunable_scores = raw.get_prunable_neuron_scores(aggregate='mean')
print(f"\nPrunable layers only: {len(prunable_scores)} layers")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 6: Multi-Sample Aggregation via CalibrationRunner
# ═══════════════════════════════════════════════════════════════════════════

# Run IG over N_SAMPLES sentences and aggregate per-neuron importance.
# CalibrationRunner handles the loop, aggregation, and shape normalization.
#
# neuron_aggregate="mean": abs().mean(dim=(batch,seq)) within each sample
#   — length-independent: correct for variable-length text.
# reduce="mean": straight mean across all samples.
# signed=False: abs() before reducing — magnitude, not direction.
# n_steps in method_config: passed to IntegratedGradients per sample.

from datasets import load_dataset
import random
from interpsuite import CalibrationRunner

raw_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
texts = [
    r["text"].strip() for r in raw_dataset
    if r["text"].strip() and not r["text"].strip().startswith("=")
]
random.seed(SHUFFLE_SEED)
random.shuffle(texts)
print(f"WikiText-2: {len(texts)} usable sentences, using first {N_SAMPLES}")
print(f"  Note: {N_SAMPLES} samples × {N_STEPS} steps = {N_SAMPLES * N_STEPS} forward+backward passes")

def text_batches(texts, tokenizer, max_length, n_samples, device):
    for text in texts[:n_samples]:
        enc = tokenizer(
            text, return_tensors="pt", padding=False,
            truncation=True, max_length=max_length,
        )
        if enc["input_ids"].shape[1] < 2:
            continue
        yield {k: v.to(device) for k, v in enc.items()}

runner = CalibrationRunner(
    method_name="IntegratedGradients",
    target_spec=MaxLogitTarget(),
    task_type="generation",
    reduce="mean",
    signed=False,
    shape_mode="neuron_1d",
    neuron_aggregate="mean",
    method_config={
        "return_layer_wise": True,
        "n_steps": N_STEPS,
    },
)

print(f"Running IG over {N_SAMPLES} samples ({N_STEPS} steps each)...")
calib_result = runner.run(
    model=model,
    batches=text_batches(texts, tokenizer, MAX_LENGTH, N_SAMPLES, device),
    layer_kind=None,  # all layers
)

importance_all = calib_result.neuron_importance
print(f"Processed: {calib_result.n_samples_seen} samples")
print(f"Total layers: {len(importance_all)}")

print("\nTop 10 most important layers (mean neuron score):")
top10 = sorted(importance_all.items(), key=lambda x: x[1].mean().item(), reverse=True)[:10]
for name, scores in top10:
    print(f"  {name:<55} mean={scores.mean().item():.6f}  shape={tuple(scores.shape)}")

print("\nBottom 10 least important layers (prune these first):")
bottom10 = sorted(importance_all.items(), key=lambda x: x[1].mean().item())[:10]
for name, scores in bottom10:
    print(f"  {name:<55} mean={scores.mean().item():.6f}  shape={tuple(scores.shape)}")

# Global neuron ranking
all_flat = torch.cat([v.flatten() for v in importance_all.values()])
threshold_30 = torch.quantile(all_flat, 0.30)
print(f"\nGlobal neuron stats:")
print(f"  Total neurons: {all_flat.numel():,}")
print(f"  Bottom 30% threshold: {threshold_30:.6f}")
print(f"  Prune candidates: {(all_flat < threshold_30).sum().item():,}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 7: Multi-Token Sequential Attribution (GenerationConfig)
# ═══════════════════════════════════════════════════════════════════════════

# ExplanationRun with GenerationConfig runs a greedy generation loop:
#   - At each step, generates the next token (argmax)
#   - Runs IG (n_steps interpolations) explaining that token's prediction
#   - Collects layer-wise relevance for the full growing context
# Result: attribution matrix [n_input, n_generated] + per-step layer-wise data.
#
# Sequential IG is expensive: n_steps × n_generated forward+backward passes.
# Use small N_STEPS_SEQ (2-3) and N_STEPS (20-30) for sequential runs.

from interpsuite.core.generation import GenerationConfig

PROMPT_SEQ = "The Eiffel Tower is located in"
enc_seq = tokenizer(PROMPT_SEQ, return_tensors="pt", padding=False)
inputs_seq = {k: v.to(device) for k, v in enc_seq.items()}
tokens_seq = tokenizer.convert_ids_to_tokens(inputs_seq["input_ids"][0])

print(f"Prompt: '{PROMPT_SEQ}'")
print(f"Tokens: {tokens_seq}")
print(f"Generating {N_STEPS_SEQ} tokens with IG ({N_STEPS} steps) at each step...")
print(f"Total passes: {N_STEPS_SEQ} × {N_STEPS} = {N_STEPS_SEQ * N_STEPS}")

gen_config = GenerationConfig(max_new_tokens=N_STEPS_SEQ)

method_seq = IntegratedGradients(config={
    "return_layer_wise": True,
    "n_steps": N_STEPS,
})

run_seq = ExplanationRun(
    model=model,
    inputs=inputs_seq,
    target_spec=MaxLogitTarget(),
    method=method_seq,
    task_type="generation",
    seed=42,
    tokenizer=tokenizer,
    generation_config=gen_config,
)
result_seq = run_seq.execute()
raw_seq       = result_seq["raw"]
canonical_seq = result_seq["canonical"]
resource_seq  = result_seq["resource_usage"]

# Attribution matrix: [n_input, n_generated]
attr_matrix = canonical_seq.values
n_input, n_generated = attr_matrix.shape

print(f"\nSequential IG complete")
print(f"  Attribution matrix: {attr_matrix.shape}  [n_input={n_input}, n_generated={n_generated}]")
print(f"  Generated text: '{raw_seq.metadata['generated_text']}'")
print(f"  Duration: {resource_seq['duration_sec']:.3f}s")

# Per-step analysis
step_metadata = raw_seq.metadata.get("step_metadata", [])
print(f"\nPer-step attribution analysis:")
for step_idx in range(n_generated):
    col = attr_matrix[:, step_idx]
    gen_tok = step_metadata[step_idx]["token_text"] if step_idx < len(step_metadata) else f"step{step_idx}"
    top_idx = col.abs().argmax().item()
    top_tok = tokens_seq[top_idx] if top_idx < len(tokens_seq) else f"[{top_idx}]"
    print(f"  Step {step_idx} → '{gen_tok}':  "
          f"most influential input token = '{top_tok}' ({col[top_idx].item():.4f})")

# Layer-wise data at step 0
try:
    lw_step0 = raw_seq.get_layer_wise_input_only(step_idx=0)
    print(f"\nLayer-wise (input tokens only, step 0): {len(lw_step0)} layers")
    first_layer = list(lw_step0.keys())[0]
    print(f"  Example — '{first_layer}': shape={tuple(lw_step0[first_layer].shape)}")
except Exception as e:
    print(f"\nLayer-wise step data: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 8: ImportanceScorer — Unified Interface
# ═══════════════════════════════════════════════════════════════════════════

# ImportanceScorer wraps the raw AutoModelForCausalLM directly.
# Reuse model.qwen (already loaded in Cell 4) — no second model load needed.
# save_path optionally saves the importance dict as a .pt file.

from interpsuite import ImportanceScorer

# Reuse the underlying HF model from the wrapper loaded in Cell 4.
raw_model = model.qwen.eval()

scorer = ImportanceScorer(
    model=raw_model,
    method="IntegratedGradients",
    dataset="wikitext-2",
    tokenizer=tokenizer,
    n_samples=N_SAMPLES,
    task_type="generation",
    layer_filter="prunable",      # Linear + Embedding only
    n_steps=N_STEPS,              # integration steps
    neuron_aggregate="mean",      # mean over (batch, seq) per sample
    sample_reduce="mean",         # mean across samples
    # save_path="/content/ig_qwen35_4b_importance.pt",  # uncomment to save
)
importance = scorer.run()

print(f"ImportanceScorer: {len(importance)} prunable layers")
print(f"  Format: Dict[layer_name, Tensor[neurons]]")
print(f"\nTop 5 prunable layers:")
top5 = sorted(importance.items(), key=lambda x: x[1].mean().item(), reverse=True)[:5]
for name, scores in top5:
    print(f"  {name:<55} mean={scores.mean().item():.6f}  neurons={scores.numel()}")

# Different aggregation strategies
print("\nAggregation options (same model, same data):")
for agg in ["mean", "sum", "max"]:
    scorer_agg = ImportanceScorer(
        model=raw_model, method="IntegratedGradients", dataset="wikitext-2",
        tokenizer=tokenizer, n_samples=5, task_type="generation",
        layer_filter="prunable", n_steps=20, neuron_aggregate=agg,
    )
    imp_agg = scorer_agg.run()
    first = list(imp_agg.values())[0]
    print(f"  neuron_aggregate='{agg}': first layer shape={tuple(first.shape)}, mean={first.mean().item():.6f}")

# Different sample_reduce strategies
print("\nSample reduce options:")
for reduce in ["mean", "median"]:
    scorer_red = ImportanceScorer(
        model=raw_model, method="IntegratedGradients", dataset="wikitext-2",
        tokenizer=tokenizer, n_samples=5, task_type="generation",
        layer_filter="prunable", n_steps=20, sample_reduce=reduce,
    )
    imp_red = scorer_red.run()
    first = list(imp_red.values())[0]
    print(f"  sample_reduce='{reduce}': first layer mean={first.mean().item():.6f}")
