#!/usr/bin/env python3
"""
InterpSuite Example: VGG16 with the full query layer (vision/CNN side).

Companion to quickstart/02_image_classification_vgg.py — same VGG16 model, but
demonstrates the new InterpQuery / MultiMethodBundle / CalibrationRunner /
ModelSweep API adapted to CNNs.

Shows:
  1. Multi-shape attribution on one image (spatial_2d, channel_spatial_2d,
     neuron_1d for filter pruning, scalar per layer).
  2. Channel importance ranking across conv blocks.
  3. Dataset-level calibration over 10 CIFAR images → ModelSummary
     fingerprint comparable to any other model (BERT / Llama / ResNet).
  4. Two-model sweep (VGG vs a tiny CNN) showing the 24-D fingerprint works
     across architectures of very different depth.

Run:
    python examples/analysis/10_vgg_query_showcase.py
"""


import os

import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.datasets import CIFAR10

from interpsuite import (
    LogitTarget,
    InterpQuery,
    CalibrationRunner,
    build_summary,
    ModelSweep,
    compare_summaries,
    fingerprint_matrix,
)


class VGGWrapper(nn.Module):
    """Wrap VGG so forward accepts pixel_values kwarg (InterpSuite contract)."""
    def __init__(self, vgg):
        super().__init__()
        self.vgg = vgg
    def forward(self, pixel_values=None, **kwargs):
        return type("Out", (), {"logits": self.vgg(pixel_values)})()


class TinyCNN(nn.Module):
    """Small comparison CNN for the two-model sweep."""
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        )
        self.cls = nn.Linear(64, n_classes)
    def forward(self, pixel_values=None, **kwargs):
        x = self.features(pixel_values)
        return type("Out", (), {"logits": self.cls(x.flatten(1))})()


def load_vgg_and_data(device, n_images):
    weights = models.VGG16_Weights.IMAGENET1K_V1
    vgg = models.vgg16(weights=weights).eval().to(device)
    model = VGGWrapper(vgg)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    data_root = os.path.join(os.path.dirname(__file__), "..", "..", "data")
    dataset = CIFAR10(root=data_root, train=False, download=True, transform=transform)
    subset = torch.utils.data.Subset(dataset, list(range(n_images)))
    return model, subset


def make_batches(subset, batch_size, device):
    loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False)
    return [{"pixel_values": imgs.to(device)} for imgs, _ in loader]


# -----------------------------------------------------------------------------
# 1. Multi-shape attribution on one image
# -----------------------------------------------------------------------------

def demo_multi_shape_on_image(model, subset, device):
    print("=" * 72)
    print("1. Multi-shape attribution on one CIFAR image (VGG16)")
    print("=" * 72)

    img, label = subset[0]
    inputs = {"pixel_values": img.unsqueeze(0).to(device)}
    with torch.no_grad():
        pred = model(**inputs).logits.argmax(dim=-1).item()
    print(f"\n  Predicted ImageNet class: {pred}")

    # --- (a) spatial_2d: [C, H, W] saliency map per conv layer
    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["ig"])
         .target(LogitTarget(class_idx=pred))
         .task("image-classification")
         .layers(kind="conv", pattern=r"vgg\.features\.(0|5|10|17|24)$")
         .shape("spatial_2d", signed=True))
    bundle = q.run(seed=42)
    print(f"\n  (a) shape('spatial_2d') on 5 Conv layers:")
    for name, t in bundle.neuron_scores_per_method[0].items():
        print(f"      {name}: shape={tuple(t.shape)}  (channels × H × W)")

    # --- (b) neuron_1d: [channels] per conv layer (filter importance)
    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["ig"])
         .target(LogitTarget(class_idx=pred))
         .task("image-classification")
         .layers(kind="conv", pattern=r"vgg\.features\.(0|5|10|17|24)$")
         .shape("neuron_1d", signed=False))
    bundle = q.run(seed=42)
    print(f"\n  (b) shape('neuron_1d') — one score per filter channel:")
    for name, t in bundle.neuron_scores_per_method[0].items():
        top3 = torch.topk(t, 3)
        print(f"      {name}: shape={tuple(t.shape)}, top-3 channels={top3.indices.tolist()} "
              f"(scores {top3.values.round(decimals=3).tolist()})")

    # --- (c) channel_spatial_2d: [C, H*W] for matrix-level analysis
    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["ig"])
         .target(LogitTarget(class_idx=pred))
         .task("image-classification")
         .layers(explicit=["vgg.features.24"])
         .shape("channel_spatial_2d", signed=False))
    bundle = q.run(seed=42)
    print(f"\n  (c) shape('channel_spatial_2d') on one late Conv:")
    for name, t in bundle.neuron_scores_per_method[0].items():
        print(f"      {name}: shape={tuple(t.shape)}  "
              f"(= {t.shape[0]} channels × {t.shape[1]} spatial cells)")

    # --- (d) scalar: one number per layer
    q = (InterpQuery(model=model, inputs=inputs)
         .methods(["ig"])
         .target(LogitTarget(class_idx=pred))
         .task("image-classification")
         .layers(kind="conv")
         .shape("scalar", signed=False))
    bundle = q.run(seed=42)
    print(f"\n  (d) shape('scalar') — energy per Conv layer (top 5 by magnitude):")
    scalars = sorted(
        ((n, t.item()) for n, t in bundle.neuron_scores_per_method[0].items()),
        key=lambda kv: kv[1], reverse=True
    )
    for name, val in scalars[:5]:
        print(f"      {val:10.2f}  {name}")


# -----------------------------------------------------------------------------
# 2. Dataset-level calibration → ModelSummary fingerprint
# -----------------------------------------------------------------------------

def demo_calibration(model, subset, device, n_images):
    print()
    print("=" * 72)
    print(f"2. CalibrationRunner over {n_images} CIFAR images")
    print("=" * 72)

    batches = make_batches(subset, batch_size=4, device=device)
    runner = CalibrationRunner(
        method_name="IntegratedGradients",
        target_spec=LogitTarget(class_idx=0),
        task_type="image-classification",
        reduce="mean",
        shape_mode="neuron_1d",
        signed=False,
    )
    result = runner.run(
        model=model,
        batches=iter(batches),
        layer_kind="conv",
        max_batches=len(batches),
    )
    print(f"\n  {result}")

    summary = build_summary(result, model_name="vgg16-imagenet", n_depth_buckets=3)
    print(f"  {summary}\n")
    print(f"  Top-5 Conv layers by aggregated channel attribution:")
    for name, score in summary.top_k_layers(k=5):
        print(f"      {score:10.2f}  {name}")

    print(f"\n  Per-kind importance:")
    for kind, score in summary.per_layer_kind.items():
        print(f"      {kind:18s}  {score:.2f}")

    print(f"\n  Fingerprint dims with non-trivial mass:")
    fp = summary.fingerprint_series()
    for label, val in fp[fp.abs() > 1e-3].items():
        print(f"      {label:32s}  {val:.3f}")
    return summary


# -----------------------------------------------------------------------------
# 3. Two-model sweep: VGG16 vs TinyCNN on the same images
# -----------------------------------------------------------------------------

def demo_two_model_sweep(vgg_model, tiny_cnn, subset, device):
    print()
    print("=" * 72)
    print("3. ModelSweep: VGG16 (13 conv blocks, 138M params) vs TinyCNN (3 conv, 24k)")
    print("=" * 72)

    batches = make_batches(subset, batch_size=2, device=device)
    sweep = ModelSweep(
        models={"vgg16": vgg_model, "tinycnn": tiny_cnn.to(device).eval()},
        method_name="IntegratedGradients",
        target_spec=LogitTarget(class_idx=0),
        task_type="image-classification",
        n_samples=len(batches),
        reduce="mean",
        shape_mode="neuron_1d",
        signed=False,
    )
    summaries = sweep.run(
        batches,
        layer_kind="conv",
        n_depth_buckets=3,
    )
    print()
    for name, s in summaries.items():
        print(f"  {s}")

    print(f"\n  Cross-model fingerprint matrix (24-D each, despite depth "
          f"difference):")
    fp_df = fingerprint_matrix(summaries)
    nonzero_cols = (fp_df.abs().sum(axis=0) > 1e-4)
    print("   ", fp_df.loc[:, nonzero_cols].round(3).to_string().replace("\n", "\n    "))

    print(f"\n  Pairwise cosine similarity:")
    sim = compare_summaries(summaries, metric="cosine")
    print("   ", sim.round(3).to_string().replace("\n", "\n    "))
    print("\n  (Shapes are identical → models of different depth are directly "
          "comparable.)")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_images = 8

    print("InterpSuite VGG16 Query-Layer Showcase")
    print(f"(device: {device})\n")

    print("Loading VGG16 (ImageNet weights) + CIFAR10 subset...")
    vgg_model, subset = load_vgg_and_data(device, n_images)

    demo_multi_shape_on_image(vgg_model, subset, device)
    demo_calibration(vgg_model, subset, device, n_images)

    print("\nBuilding TinyCNN for sweep comparison...")
    tiny_cnn = TinyCNN(n_classes=1000)  # match VGG output space shape
    demo_two_model_sweep(vgg_model, tiny_cnn, subset, device)

    print()
    print("=" * 72)
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
