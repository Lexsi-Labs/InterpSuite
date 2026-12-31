#!/usr/bin/env python3
"""
InterpSuite Example: Multi-model attribution sweep.

Runs LRP (or IG) on 2+ models across the same 20–50 samples, produces a
compact per-model ModelSummary (per-layer importance, per-kind breakdown,
sparsity, and a fixed-size fingerprint vector), and compares models by
cosine similarity of their fingerprints.

The fingerprint is architecture-agnostic: BERT (12 layers), Llama (32
layers), and VGG (13 blocks) all produce vectors of the SAME length, so
you can compare models with different depths directly.

Run:
    python examples/scale/08_multi_model_sweep.py
"""
import os
import sys


import torch
import torch.nn as nn

from interpsuite import (
    LogitTarget,
    ModelSweep,
    compare_summaries,
    summaries_to_dataframe,
    fingerprint_matrix,
)


# ----------------------------------------------------------------------
# Two small text classifiers with different architectures
# ----------------------------------------------------------------------

class MLPClassifier(nn.Module):
    """Deep MLP over mean-pooled embeddings."""
    def __init__(self, vocab=128, d=32, hidden=64, n_classes=3, depth=3):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(d if i == 0 else hidden, hidden), nn.GELU())
            for i in range(depth)
        ])
        self.cls = nn.Linear(hidden, n_classes)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **kw):
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
        x = inputs_embeds
        for block in self.blocks:
            x = block(x)
        logits = self.cls(x.mean(dim=1))
        return type("Out", (), {"logits": logits})()


class BottleneckClassifier(nn.Module):
    """Expand-contract pattern — different per-layer importance profile."""
    def __init__(self, vocab=128, d=32, n_classes=3):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.up1 = nn.Linear(d, 128)
        self.act1 = nn.GELU()
        self.up2 = nn.Linear(128, 256)
        self.act2 = nn.GELU()
        self.down1 = nn.Linear(256, 64)
        self.act3 = nn.GELU()
        self.cls = nn.Linear(64, n_classes)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **kw):
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
        x = self.act1(self.up1(inputs_embeds))
        x = self.act2(self.up2(x))
        x = self.act3(self.down1(x))
        logits = self.cls(x.mean(dim=1))
        return type("Out", (), {"logits": logits})()


def make_sample_batches(n_samples: int, seq_len: int = 16, vocab: int = 128):
    """Generate n_samples synthetic batches (one sample per batch)."""
    torch.manual_seed(0)
    batches = []
    for _ in range(n_samples):
        ids = torch.randint(0, vocab, (1, seq_len))
        mask = torch.ones(1, seq_len, dtype=torch.long)
        batches.append({"input_ids": ids, "attention_mask": mask})
    return batches


def main():
    print("=" * 72)
    print("Multi-Model Attribution Sweep")
    print("=" * 72)

    torch.manual_seed(42)
    models = {
        "mlp_depth3":  MLPClassifier(depth=3).eval(),
        "mlp_depth6":  MLPClassifier(depth=6).eval(),
        "bottleneck":  BottleneckClassifier().eval(),
    }
    print(f"\nModels: {list(models.keys())}")
    for name, m in models.items():
        n_params = sum(p.numel() for p in m.parameters())
        print(f"  {name:14s} params={n_params:,}")

    n_samples = 20
    print(f"\nGenerating {n_samples} sample batches (synthetic text)...")
    batches = make_sample_batches(n_samples=n_samples)

    print(f"\nRunning ModelSweep with IntegratedGradients...")
    sweep = ModelSweep(
        models=models,
        method_name="IntegratedGradients",
        target_spec=LogitTarget(class_idx=0),
        task_type="text-classification",
        n_samples=n_samples,
        reduce="mean",
        shape_mode="neuron_1d",      # reduced for fingerprinting
        signed=True,
    )
    summaries = sweep.run(
        batches,
        layer_kind="linear",          # focus on Linear layers
        n_depth_buckets=3,
    )

    print("\n" + "=" * 72)
    print("Per-model summary")
    print("=" * 72)
    for name, s in summaries.items():
        print(f"\n{s}")
        print(f"  top-3 layers by importance:")
        for layer, score in s.top_k_layers(k=3):
            print(f"    {layer:50s} {score:.4g}")
        print(f"  per-kind importance: {s.per_layer_kind}")

    print("\n" + "=" * 72)
    print("Cross-model fingerprint comparison")
    print("=" * 72)
    print("\nFingerprint matrix (L1-normalized kind × depth_bucket):")
    fp_df = fingerprint_matrix(summaries)
    print(fp_df.round(3).to_string())

    print("\nPairwise cosine similarity:")
    sim = compare_summaries(summaries, metric="cosine")
    print(sim.round(3).to_string())

    print("\n" + "=" * 72)
    print("Per-layer DataFrame (flat)")
    print("=" * 72)
    long_df = summaries_to_dataframe(summaries)
    print(long_df.head(10).to_string(index=False))
    print(f"\n(full: {len(long_df)} (model, layer) rows)")

    print("\n" + "=" * 72)
    print("Done. Fingerprint vectors are architecture-agnostic —")
    print("save them, cluster them, use them as routing features, etc.")
    print("=" * 72)


if __name__ == "__main__":
    main()