#!/usr/bin/env python3
"""
InterpSuite Example: BERT sentiment with the full query layer.

Companion to quickstart/01_text_classification_bert.py — same model, but demonstrates
the new InterpQuery / MultiMethodBundle / CalibrationRunner / ModelSummary API.

Shows:
  1. Multi-method attribution (LRP + IG) with layer kind + pattern filters.
  2. Four different shape modes on the same run (position_1d, neuron_1d,
     position_neuron_2d, scalar).
  3. Cross-method agreement and disagreement zones.
  4. Rank-based consensus over layers.
  5. Dataset-level calibration with ModelSummary and fingerprint.

Run:
    python examples/analysis/09_bert_query_showcase.py
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from interpsuite import (
    LogitTarget,
    InterpQuery,
    consensus,
    CalibrationRunner,
    build_summary,
    reduce_layer_tensor,
    DataAdapter,
)


def load_bert(device: str):
    name = "textattack/bert-base-uncased-SST-2"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    model.eval().to(device)
    return model, tokenizer, name


def tokenize(tokenizer, text: str, device: str, max_len: int = 32):
    return {
        k: v.to(device)
        for k, v in tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_len,
        ).items()
    }


def predict(model, inputs):
    with torch.no_grad():
        logits = model(**inputs).logits
    pred = logits.argmax(dim=-1).item()
    prob = torch.softmax(logits, dim=-1)[0, pred].item()
    return pred, prob


# -----------------------------------------------------------------------------
# 1 & 2: multi-method + multiple shape modes on the same input
# -----------------------------------------------------------------------------

def demo_multi_method_and_shapes(model, tokenizer, device: str):
    print("=" * 72)
    print("1-2. Multi-method + multi-shape on one sentence")
    print("=" * 72)

    sentence = "I absolutely love this movie and recommend it to everyone."
    inputs = tokenize(tokenizer, sentence, device, max_len=16)
    pred, prob = predict(model, inputs)
    print(f"\n  Input:   {sentence!r}")
    print(f"  Pred:    class {pred} (confidence {prob:.3f})")

    # Token labels for heatmap output
    tokens = DataAdapter.get_tokens(inputs["input_ids"], tokenizer)

    # --- (a) position_1d: per-token relevance (token heatmap)
    # Pattern selects Linear modules inside attention output; kind filter is
    # name-based (Attention/MLP/Linear/etc.) and would conflict with the
    # attention-output pattern here, so we rely on the pattern alone.
    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["ig"])
         .target(LogitTarget(class_idx=pred))
         .task("text-classification", tokenizer=tokenizer)
         .layers(pattern=r".*\.attention\.output\.dense$")
         .shape("position_1d", signed=True))
    bundle = q.run(seed=42)
    print(f"\n  (a) shape('position_1d') for attention output layers:")
    scores = bundle.neuron_scores_per_method[0]
    if scores:
        first_layer = next(iter(scores))
        seq_scores = scores[first_layer]
        norm = seq_scores.abs().max().clamp_min(1e-12)
        rel = seq_scores / norm
        print(f"      {first_layer}  (shape={tuple(seq_scores.shape)})")
        for tok, r in zip(tokens, rel.tolist()):
            bar = "█" * int(round(abs(r) * 10)) + "░" * (10 - int(round(abs(r) * 10)))
            sign = "+" if r >= 0 else "-"
            print(f"        {tok!r:18s} {sign}{abs(r):.3f} {bar}")

    # --- (b) neuron_1d: per-neuron importance for filter/neuron ranking
    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["ig"])
         .target(LogitTarget(class_idx=pred))
         .task("text-classification", tokenizer=tokenizer)
         .layers(kind="linear")
         .shape("neuron_1d", signed=False)
         .neurons(topk=5, by="absolute"))
    bundle = q.run(seed=42)
    print(f"\n  (b) shape('neuron_1d').neurons(topk=5) — top-5 neurons per layer:")
    scores = bundle.neuron_scores_per_method[0]
    for name, t in list(scores.items())[:3]:
        active = t.nonzero().flatten().tolist()
        vals = [f"{t[i].item():.3f}" for i in active]
        print(f"      {name}: shape={tuple(t.shape)}, top5_idx={active}, vals={vals}")

    # --- (c) position_neuron_2d: per-token per-neuron (probing-style)
    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["ig"])
         .target(LogitTarget(class_idx=pred))
         .task("text-classification", tokenizer=tokenizer)
         .layers(explicit=["bert.encoder.layer.5.attention.output.dense"])
         .shape("position_neuron_2d", signed=True))
    bundle = q.run(seed=42)
    print(f"\n  (c) shape('position_neuron_2d') on layer 5 attn output:")
    for name, t in bundle.neuron_scores_per_method[0].items():
        print(f"      {name}: shape={tuple(t.shape)}  "
              f"(= {t.shape[0]} tokens × {t.shape[1]} hidden)")

    # --- (d) scalar: one number per layer (conservation audit)
    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["ig"])
         .target(LogitTarget(class_idx=pred))
         .task("text-classification", tokenizer=tokenizer)
         .layers(kind="mlp")
         .shape("scalar", signed=False))
    bundle = q.run(seed=42)
    print(f"\n  (d) shape('scalar') on MLP layers — one number per layer:")
    scalars = [(n, t.item()) for n, t in bundle.neuron_scores_per_method[0].items()]
    scalars.sort(key=lambda kv: kv[1], reverse=True)
    for name, val in scalars[:5]:
        print(f"      {val:8.3f}  {name}")


# -----------------------------------------------------------------------------
# 3 & 4: multi-method agreement + consensus
# -----------------------------------------------------------------------------

def demo_agreement_and_consensus(model, tokenizer, device: str):
    print()
    print("=" * 72)
    print("3-4. Multi-method agreement + consensus (LRP + IG)")
    print("=" * 72)

    sentence = "This film was surprisingly dull and predictable."
    inputs = tokenize(tokenizer, sentence, device, max_len=16)
    pred, prob = predict(model, inputs)
    print(f"\n  Input: {sentence!r}  →  class {pred} (conf {prob:.3f})")

    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["lrp", "ig"])
         .target(LogitTarget(class_idx=pred))
         .task("text-classification", tokenizer=tokenizer)
         .layers(kind="mlp")
         .shape("neuron_1d", signed=False)
         .scale("minmax", mode="per_layer"))
    bundle = q.run(seed=42)
    print(f"\n  Bundle: {bundle}")

    print("\n  Per-layer agreement (Spearman rank correlation):")
    agree = bundle.agreement(metric="spearman", per="layer")
    print("   ", agree.round(3).to_string().replace("\n", "\n    "))

    print("\n  Per-neuron agreement (average Spearman across layers):")
    agree_n = bundle.agreement(metric="spearman", per="neuron")
    print("   ", agree_n.round(3).to_string().replace("\n", "\n    "))

    dz = bundle.disagreement_zones(threshold=0.3)
    if dz:
        print(f"\n  Layers with low cross-method agreement (<0.3):")
        for name in dz[:5]:
            print(f"      {name}")
    else:
        print("\n  No disagreement zones — methods broadly agree across MLP layers.")

    print("\n  Borda-count consensus over MLP neurons:")
    cons = consensus(bundle, strategy="borda")
    for name, vec in list(cons.items())[:2]:
        top5 = torch.topk(vec, 5)
        print(f"      {name}: top-5 consensus neurons = {top5.indices.tolist()} "
              f"(borda points {top5.values.round(decimals=1).tolist()})")


# -----------------------------------------------------------------------------
# 5: calibration + ModelSummary + fingerprint
# -----------------------------------------------------------------------------

def demo_calibration_and_fingerprint(model, tokenizer, device: str):
    print()
    print("=" * 72)
    print("5. Dataset-level calibration + ModelSummary fingerprint")
    print("=" * 72)

    sentences = [
        "I absolutely loved this movie.",
        "This film was boring and slow.",
        "A truly masterful piece of cinema.",
        "Completely forgettable and dull.",
        "One of the best films of the year.",
        "Terrible plot, weak acting, avoid.",
        "An emotional and powerful experience.",
        "I wasted two hours of my life.",
    ]
    print(f"\n  Calibration set: {len(sentences)} sentences")

    # Materialize batches (one sentence per batch, fixed length)
    batches = [tokenize(tokenizer, s, device, max_len=16) for s in sentences]

    runner = CalibrationRunner(
        method_name="IntegratedGradients",
        target_spec=LogitTarget(class_idx=1),  # positive class
        task_type="text-classification",
        reduce="mean",
        shape_mode="neuron_1d",
        signed=True,
    )
    result = runner.run(
        model=model,
        batches=iter(batches),
        layer_kind="linear",
        max_batches=len(batches),
        tokenizer=tokenizer,
    )
    print(f"  {result}")

    summary = build_summary(result, model_name="bert-SST2-linear", n_depth_buckets=3)
    print(f"\n  Summary: {summary}")
    print(f"\n  Top-5 layers by aggregated attribution (to positive class):")
    for name, score in summary.top_k_layers(k=5):
        print(f"      {score:10.3f}  {name}")

    print(f"\n  Fingerprint (24-D, L1-normalized kind × depth_bucket):")
    fp_series = summary.fingerprint_series()
    nonzero = fp_series[fp_series.abs() > 1e-4]
    for label, val in nonzero.items():
        print(f"      {label:32s}  {val:.3f}")
    print(f"\n  (Fingerprint is architecture-agnostic: same 24-D shape as "
          f"the sweep would produce\n   for any other model, so BERT vs Llama vs VGG "
          f"can be compared directly.)")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("InterpSuite BERT Query-Layer Showcase")
    print(f"(device: {device})\n")

    model, tokenizer, name = load_bert(device)
    print(f"Model: {name}\n")

    demo_multi_method_and_shapes(model, tokenizer, device)
    demo_agreement_and_consensus(model, tokenizer, device)
    demo_calibration_and_fingerprint(model, tokenizer, device)

    print()
    print("=" * 72)
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
