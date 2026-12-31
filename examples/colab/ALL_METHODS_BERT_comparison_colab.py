# -*- coding: utf-8 -*-
"""InterpSuite — LRP / IG / DLBacktrace on the same task (BERT SST-2)

Single notebook: all three attribution methods on identical inputs, with
layer-wise relevance, neuron importance scoring, evaluation metrics,
method agreement, and artifact storage.
"""

"""## 1. Installation"""

USERNAME = "Lexsi-Labs"
REPO = "interpsuite"
BRANCH = "main"

# Uncomment in Colab:
# REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
# !pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}

"""## 2. Imports"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import LogitTarget
from interpsuite.core.methods.gradient import IntegratedGradients
from interpsuite.core.methods.relevance import LRPMethod, DLBacktraceMethod
from interpsuite import ImportanceScorer
from interpsuite.evaluation.faithfulness import FaithfulnessMetrics
from interpsuite.evaluation.sanity import SanityMetrics
from interpsuite.evaluation.stability import StabilityMetrics
from interpsuite.evaluation.agreement import compare_canonical_attributions
from interpsuite.storage.artifact_manager import ArtifactManager, SaveOptions
from interpsuite.storage.manifest import RunManifest

"""## 3. Model + inputs"""

MODEL_NAME = "textattack/bert-base-uncased-SST-2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
_base = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# Wrapper required by both LXT (LRP) and IG:
#   - self.bert → LXT finds BertModel here for AttnLRP
#   - get_input_embeddings() → IG uses this for zero-embedding baseline
class BERTWrapper(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.bert = base

    def forward(self, input_ids=None, attention_mask=None,
                token_type_ids=None, inputs_embeds=None, **kw):
        return self.bert(
            input_ids=input_ids if inputs_embeds is None else None,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        ).logits

    def get_input_embeddings(self):
        return self.bert.bert.embeddings.word_embeddings

model = BERTWrapper(_base).to(DEVICE).eval()

SENTENCE = "I absolutely love this movie and recommend it to everyone."
inputs = tokenizer(SENTENCE, return_tensors="pt", padding=True, truncation=True)
inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

with torch.no_grad():
    logits = model(**inputs)
pred_class = logits.argmax(-1).item()
label = "POSITIVE" if pred_class == 1 else "NEGATIVE"
print(f"Input     : {SENTENCE}")
print(f"Prediction: {label} (class {pred_class}, logit={logits[0, pred_class]:.3f})")

target = LogitTarget(class_idx=pred_class)


def show_tokens(label, canonical, tokens):
    scores = canonical.to_numpy()
    print(f"\n  Token relevance ({label}):")
    for tok, s in zip(tokens, scores):
        bar = "█" * max(1, int(abs(s) * 10)) if abs(s) > 0.01 else "·"
        print(f"    {tok:<15} {'+' if s>=0 else '-'}{abs(s):.4f}  {bar}")


"""## 4. LRP"""

print("\n" + "="*70)
print("METHOD 1 — LRP (Layer-wise Relevance Propagation via LXT)")
print("="*70)

lrp_method = LRPMethod(config={"return_layer_wise": True})
lrp_result = ExplanationRun(
    model=model, inputs=inputs, target_spec=target,
    method=lrp_method, task_type="text-classification", seed=42,
).execute()
lrp_raw, lrp_can = lrp_result["raw"], lrp_result["canonical"]

print(f"Target scalar : {lrp_raw.target_scalar_value:.4f}")
print(f"Layers tracked: {lrp_raw.metadata.get('num_layers', 'n/a')}")
show_tokens("LRP", lrp_can, tokens)

lrp_neuron = lrp_raw.get_prunable_neuron_scores(aggregate="sum")
top5 = sorted(lrp_neuron.items(), key=lambda x: x[1].abs().sum(), reverse=True)[:5]
print(f"\n  Top 5 prunable layers by importance (LRP):")
for name, sc in top5:
    print(f"    {name:<55} n={len(sc)}, Σ={sc.abs().sum():.2f}")


"""## 5. Integrated Gradients"""

print("\n" + "="*70)
print("METHOD 2 — Integrated Gradients")
print("="*70)

ig_method = IntegratedGradients(config={"n_steps": 50, "return_layer_wise": True})
ig_result = ExplanationRun(
    model=model, inputs=inputs, target_spec=target,
    method=ig_method, task_type="text-classification", seed=42,
).execute()
ig_raw, ig_can = ig_result["raw"], ig_result["canonical"]

print(f"Target scalar : {ig_raw.target_scalar_value:.4f}")
print(f"Layers tracked: {ig_raw.metadata.get('num_layers', 'n/a')}")
show_tokens("IG", ig_can, tokens)

ig_neuron = ig_raw.get_prunable_neuron_scores(aggregate="sum")
top5_ig = sorted(ig_neuron.items(), key=lambda x: x[1].abs().sum(), reverse=True)[:5]
print(f"\n  Top 5 prunable layers by importance (IG):")
for name, sc in top5_ig:
    print(f"    {name:<55} n={len(sc)}, Σ={sc.abs().sum():.2f}")


"""## 6. DLBacktrace"""

print("\n" + "="*70)
print("METHOD 3 — DLBacktrace")
print("="*70)

dlb_method = DLBacktraceMethod(config={
    "dl_task": "text-classification",
    "return_layer_wise": True,
})
dlb_result = ExplanationRun(
    model=model, inputs=inputs, target_spec=target,
    method=dlb_method, task_type="text-classification", seed=42,
).execute()
dlb_raw, dlb_can = dlb_result["raw"], dlb_result["canonical"]

print(f"Layers tracked: {dlb_raw.metadata.get('num_layers', 'n/a')}")
show_tokens("DLB", dlb_can, tokens)

dlb_neuron = dlb_raw.get_output_neuron_scores(aggregate="sum", model=model)
top5_dlb = sorted(dlb_neuron.items(), key=lambda x: x[1].abs().sum(), reverse=True)[:5]
print(f"\n  Top 5 layers by importance (DLB):")
for name, sc in top5_dlb:
    print(f"    {name:<55} n={len(sc)}, Σ={sc.abs().sum():.2f}")


"""## 7. Side-by-side comparison"""

print("\n" + "="*70)
print("SIDE-BY-SIDE: LRP vs IG vs DLB")
print("="*70)
lrp_s = lrp_can.to_numpy()
ig_s  = ig_can.to_numpy()
dlb_s = dlb_can.to_numpy()
print(f"\n  {'Token':<15} {'LRP':>10} {'IG':>10} {'DLB':>10}")
print("  " + "-"*47)
for tok, l, i, d in zip(tokens, lrp_s, ig_s, dlb_s):
    print(f"  {tok:<15} {l:>10.4f} {i:>10.4f} {d:>10.4f}")


"""## 8. Method agreement (Spearman / Jaccard)"""

print("\n" + "="*70)
print("METHOD AGREEMENT")
print("="*70)

pairs = [("LRP", lrp_can, "IG", ig_can),
         ("LRP", lrp_can, "DLB", dlb_can),
         ("IG",  ig_can,  "DLB", dlb_can)]
for na, ca, nb, cb in pairs:
    ag = compare_canonical_attributions(ca, cb, top_k_percent=0.2)
    print(f"\n  {na} vs {nb}:")
    print(f"    Spearman  : {ag['spearman']:.4f}")
    print(f"    Top-20% Jaccard: {ag['top_k_jaccard']:.4f}")


"""## 9. Neuron importance scoring"""

print("\n" + "="*70)
print("NEURON IMPORTANCE — LRP on SST-2 (32 samples)")
print("="*70)

scorer = ImportanceScorer(
    model=model,
    method="LRP",
    dataset="sst2",
    tokenizer=tokenizer,
    n_samples=32,
    task_type="text-classification",
    layer_filter="prunable",
    normalize_per_sample=True,
    neuron_aggregate="mean",
    sample_reduce="mean",
)
importance = scorer.run()
top_layers = sorted(importance.items(), key=lambda x: x[1].abs().sum(), reverse=True)[:5]
print(f"\n  Layers scored: {len(importance)}")
print("  Top 5 layers:")
for name, sc in top_layers:
    print(f"    {name:<55} max={sc.max():.4f}, Σ={sc.abs().sum():.2f}")


"""## 10. Evaluation metrics"""

print("\n" + "="*70)
print("EVALUATION METRICS")
print("="*70)

print("\n  -- Numeric validity --")
for name, can in [("LRP", lrp_can), ("IG", ig_can), ("DLB", dlb_can)]:
    v = SanityMetrics.check_numeric_validity(can.values, name=name)
    print(f"  {name}: valid={v['all_valid']}, min={v['min']:.4f}, max={v['max']:.4f}, std={v['std']:.4f}")

print("\n  -- Sensitivity --")
for name, can in [("LRP", lrp_can), ("IG", ig_can), ("DLB", dlb_can)]:
    s = SanityMetrics.check_sensitivity(can.values)
    print(f"  {name}: passed={s['passed']}, non-zero={s['non_zero_ratio']:.3f}")

print("\n  -- Stability: LRP vs IG --")
stab = StabilityMetrics.compare_runs(lrp_can, ig_can, top_k_percent=0.2)
print(f"  Pearson  : {stab['pearson_correlation']:.4f}")
print(f"  Spearman : {stab['spearman_rank_correlation']:.4f}")
print(f"  Jaccard  : {stab['top_k_jaccard_overlap']:.4f}")

print("\n  -- Deletion curve (LRP) --")
del_result = FaithfulnessMetrics.deletion_curve(
    model=model, inputs=inputs, relevance=lrp_can.values,
    steps=5, tokenizer=tokenizer, seed=42,
)
print(f"  AUC (↓ better): {del_result['auc']:.4f}")
print(f"  Comprehensiveness (top-k, ↑ better): {del_result['comprehensiveness_topk']:.4f}")
print(f"  {del_result['interpretation']}")


"""## 11. Artifact storage"""

print("\n" + "="*70)
print("ARTIFACT STORAGE")
print("="*70)

mgr = ArtifactManager("./all_methods_outputs")
for method_name, result in [("lrp", lrp_result), ("ig", ig_result), ("dlb", dlb_result)]:
    run_id = f"bert-sst2-{method_name}"
    manifest = RunManifest(
        run_id=run_id,
        task_type="text-classification",
        model_name=MODEL_NAME,
        method_config={"method": method_name},
        metrics={},
    )
    mgr.save_run(manifest, result["raw"], result["canonical"],
                 resource_usage=result.get("resource_usage"),
                 save_options=SaveOptions())
    print(f"  Saved: {run_id}")

loaded = mgr.load_output("bert-sst2-lrp", output_type="canonical")
match = torch.allclose(torch.tensor(loaded.to_numpy()), lrp_can.values.cpu())
print(f"\n  Load-back LRP: {loaded.__class__.__name__}, values match={match}")


"""## 12. Summary"""

print("\n" + "="*70)
print("ALL METHODS VERIFIED")
print("="*70)
print(f"  LRP         — {len(lrp_neuron)} prunable layers scored")
print(f"  IG          — {len(ig_neuron)} prunable layers scored")
print(f"  DLBacktrace — {len(dlb_neuron)} layers scored")
print(f"  Agreement   — LRP/IG Spearman: "
      f"{compare_canonical_attributions(lrp_can, ig_can)['spearman']:.3f}")
print(f"  ImportanceScorer (LRP, SST-2, 32 samples): {len(importance)} layers")
print(f"  Deletion AUC (LRP): {del_result['auc']:.4f}")
print(f"  Artifacts saved  → ./all_methods_outputs/")
