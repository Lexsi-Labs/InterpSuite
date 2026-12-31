"""
Dataset-level neuron importance extraction for neuron-level pruning.

Runs LRP over the full SST-2 validation set and aggregates per-neuron
importance scores for pruning-relevant layers only (Linear, Conv2d, Embedding).

Uses raw.get_prunable_neuron_scores() which:
  - Calls get_neuron_scores() to reduce each layer to 1D [neurons]
  - Filters to weight-bearing layers only (Linear, Conv2d, etc.)
  - Excludes non-parametric layers (ReLU, LayerNorm, Dropout, etc.)

Output: neuron_importance.pt — dict of {layer_name: Tensor[neurons]}

Usage:
    python examples/pruning/21_dataset_neuron_importance.py
"""

import torch
import torch.nn as nn
from collections import OrderedDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset

from interpsuite import ExplanationRun, LRPMethod, LogitTarget


# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME  = "textattack/bert-base-uncased-SST-2"
OUTPUT_FILE = "neuron_importance.pt"
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"


# ── Model ─────────────────────────────────────────────────────────────────────

class BERTWrapper(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.bert = AutoModelForSequenceClassification.from_pretrained(model_name)

    def forward(self, input_ids=None, attention_mask=None,
                token_type_ids=None, inputs_embeds=None, **kwargs):
        return self.bert(
            input_ids=input_ids if inputs_embeds is None else None,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        ).logits

    def get_input_embeddings(self):
        return self.bert.bert.embeddings.word_embeddings


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = BERTWrapper(MODEL_NAME).to(DEVICE).eval()
print(f"Model: {MODEL_NAME}")


# ── Dataset ───────────────────────────────────────────────────────────────────

dataset = load_dataset("sst2", split="validation")
print(f"Dataset: SST-2 validation, {len(dataset)} samples")


# ── LRP (reused across all samples) ──────────────────────────────────────────

lrp = LRPMethod(config={"return_layer_wise": True})


# ── Aggregate prunable neuron importance over full dataset ────────────────────

accumulated: dict = OrderedDict()
n_processed = 0
n_skipped = 0

for sample in dataset:
    inputs = tokenizer(
        sample["sentence"],
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        pred_class = int(model(**inputs).argmax(dim=-1).item())

    try:
        run = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=LogitTarget(class_idx=pred_class),
            method=lrp,
            task_type="text-classification",
            seed=0,
        )
        raw = run.execute()["raw"]

        # get_output_neuron_scores: correct output-channel scores for all methods/models.
        # For LRP/IG: same as get_prunable_neuron_scores (they store outputs directly).
        # For DLB: uses node_idx - 1 shift (all_wt is reverse order, confirmed for
        #          VGG19, ResNet50, and BERT — 19/19, 47/54, 73/74 layers match).
        prunable_scores = raw.get_output_neuron_scores(aggregate="sum", model=model)

    except Exception as e:
        n_skipped += 1
        continue

    if not prunable_scores:
        n_skipped += 1
        continue

    for layer_name, scores in prunable_scores.items():
        t = scores.detach().cpu().float()
        if layer_name not in accumulated:
            accumulated[layer_name] = t.clone()
        else:
            accumulated[layer_name] += t

    n_processed += 1
    if n_processed % 50 == 0:
        print(f"  {n_processed}/{len(dataset)} samples processed")


if n_processed == 0:
    raise RuntimeError("No samples were processed successfully.")

# Mean across samples
importance = {
    name: scores / n_processed
    for name, scores in accumulated.items()
}


# ── Save ──────────────────────────────────────────────────────────────────────

torch.save(importance, OUTPUT_FILE)

print(f"\nSaved to: {OUTPUT_FILE}")
print(f"  Samples processed: {n_processed}/{len(dataset)}")
if n_skipped:
    print(f"  Samples skipped (errors): {n_skipped}")
print(f"  Prunable layers: {len(importance)}")
print(f"\nLayer shapes (prunable only):")
for name, scores in list(importance.items())[:5]:
    print(f"  {name}: {tuple(scores.shape)}")
print(f"\nLoad with: importance = torch.load('{OUTPUT_FILE}')")
