# -*- coding: utf-8 -*-
"""InterpSuite DLBacktrace — Text Classification with BERT

DLBacktrace is a computation-graph tracing method that explains model predictions
by backtracing through the forward computation. This notebook demonstrates:
- Running DLBacktrace on BERT for text classification
- Extracting token-level attributions
- Visualizing the computation graph
- Measuring neuron importance for pruning
- Evaluating explanation quality (sanity, faithfulness, stability)
"""

"""## 1. Installation"""

USERNAME = "Lexsi-Labs"
REPO = "interpsuite"
BRANCH = "main"

REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}

"""## 2. Imports"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from interpsuite.core.target import LogitTarget
from interpsuite.core.methods.relevance import DLBacktraceMethod
from interpsuite.core.run import ExplanationRun
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results

"""## 3. Setup"""

MODEL_NAME = "textattack/bert-base-uncased-SST-2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class BERTForDLBacktrace(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.bert = AutoModelForSequenceClassification.from_pretrained(model_name)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        return self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        ).logits

model = BERTForDLBacktrace(MODEL_NAME).to("cuda").eval()

sentence = "I absolutely hate this movie and like nothing about it!"
inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True)
inputs = {k: v.to("cuda") for k, v in inputs.items()}

target_spec = LogitTarget(class_idx=1)
method = DLBacktraceMethod(config={"dl_task": "text-classification"})

"""## 4. Run Attribution"""

print("\n" + "="*70)
print("DLBACKTRACE TEXT CLASSIFICATION")
print("="*70)

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method,
    task_type="text-classification",
    seed=42
)

result = run.execute()
raw = result["raw"]
canonical = result["canonical"]

"""## 5. Token-Level Attributions"""

print("\n" + "="*70)
print("TOKEN-LEVEL ATTRIBUTIONS")
print("="*70)

relevance = raw.values["input_ids"][0]
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

for tok, r in zip(tokens, relevance):
    print(f"{tok:>12} : {float(r):.4f}")

print(f"\nCanonical Output: {canonical.feature_space}")
print(f"Provenance: {canonical.provenance}")
print(f"Resource Usage: {result['resource_usage']}")

"""## 6. DLBacktrace Visualization & Relevance Info"""

print("\n" + "="*70)
print("COMPUTATION GRAPH & RELEVANCE INFO")
print("="*70)

print("\n>>> Detailed relevance information for all layers:")
print("-" * 70)
raw.print_all_relevance_info()

print("\n>>> Generating computation graph visualization...")
raw.visualize_dlbacktrace(output_path="interpsuite_text_classification")
print("Graph visualization saved")

"""## 7. Layer-Wise Analysis & Neuron Importance"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS & NEURON IMPORTANCE")
print("="*70)

method_layerwise = DLBacktraceMethod(config={
    "dl_task": "text-classification",
    "return_layer_wise": True,
})
run_layerwise = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method_layerwise,
    task_type="text-classification",
    seed=42,
)
raw_layerwise = run_layerwise.execute()["raw"]

output_scores = raw_layerwise.get_output_neuron_scores(model=model)
print(f"\nget_output_neuron_scores(): {len(output_scores)} prunable layers")
print(f"  (Linear, Embedding — output-channel scores)")

if output_scores:
    for name, scores in list(output_scores.items())[:3]:
        print(f"  {name}: {tuple(scores.shape)}, sum={scores.sum().item():.4f}")

if output_scores:
    top_5 = sorted(output_scores.items(), key=lambda x: x[1].sum().item(), reverse=True)[:5]
    print(f"\nTop 5 most important layers:")
    for name, scores in top_5:
        print(f"  {name}: total={scores.sum().item():.4f}, out_neurons={scores.numel()}")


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
        "deletion_curve": True,
        "insertion_curve": True,
        "loo_correlation": True,
        "deletion_steps": 10,
        "insertion_steps": 10,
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
        method=DLBacktraceMethod(config={"dl_task": "text-classification", "debug": False}),
        task_type="text-classification",
        seed=None,
    )
    return temp_run.execute()["canonical"]

print("\n>>> Running comprehensive evaluation...")
print("Metrics: Sanity checks, Faithfulness (deletion/insertion curves, LOO), Stability")
print("LOO masks individual tokens; deletion/insertion test token importance\n")

metrics = run_comprehensive_evaluation(
    result=result,
    model=model,
    inputs=inputs,
    task_type="text-classification",
    config=eval_config,
    tokenizer=tokenizer,
    method_fn=method_fn
)

display_evaluation_results(metrics, "text-classification")

