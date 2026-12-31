#!/usr/bin/env python3
"""
InterpSuite Example: Interpretability-aware pruning (VGG16 on CIFAR-10).

Replicates the workflow from Malik, Seth et al. 2025,
"Interpretability-Aware Pruning for Efficient Medical Image Analysis"
(arXiv:2507.08330): use attribution scores to identify important
filters/neurons, prune the rest, and measure accuracy impact.

Pipeline:
    1. Load VGG16 (ImageNet-pretrained).
    2. Run CalibrationRunner over N CIFAR images to get per-filter importance.
    3. Scale scores per layer with minmax.
    4. Keep top-K% of filters per Conv layer; zero out the rest.
    5. Measure top-1 accuracy before and after pruning on a held-out split.

Nothing in this example reimplements attribution math — it only composes
InterpSuite's public API: CalibrationRunner, scale(), topk(), LogitTarget.
"""
import os
import sys


import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.datasets import CIFAR10

from interpsuite import (
    LogitTarget,
    CalibrationRunner,
    scale,
    topk,
)


class VGGWrapper(nn.Module):
    """Wrap VGG so forward accepts pixel_values kwarg (InterpSuite contract)."""

    def __init__(self, vgg):
        super().__init__()
        self.vgg = vgg

    def forward(self, pixel_values=None, **kwargs):
        logits = self.vgg(pixel_values)
        return type("Out", (), {"logits": logits})()


def load_model_and_data(device: str, n_calibration: int = 32, n_eval: int = 256):
    weights = models.VGG16_Weights.IMAGENET1K_V1
    model = models.vgg16(weights=weights)
    model.eval().to(device)
    model = VGGWrapper(model)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    data_root = os.path.join(os.getcwd(), "data") # Modified: Use os.getcwd() instead of __file__
    dataset = CIFAR10(root=data_root, train=False, download=True, transform=transform)

    calib_indices = list(range(n_calibration))
    eval_indices = list(range(n_calibration, n_calibration + n_eval))
    calib = torch.utils.data.Subset(dataset, calib_indices)
    evalset = torch.utils.data.Subset(dataset, eval_indices)
    return model, calib, evalset


def batches_from_subset(subset, batch_size: int, device: str):
    """Yield {'pixel_values': tensor} batches — matches DataAdapter.batch_prepare_images contract."""
    loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False)
    for imgs, _ in loader:
        yield {"pixel_values": imgs.to(device)}


def predictions_snapshot(model: nn.Module, dataset, device: str, batch_size: int = 32):
    """Collect class predictions across the eval set; returns a 1-D LongTensor."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_preds = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            logits = model(pixel_values=imgs).logits
            all_preds.append(logits.argmax(dim=-1).cpu())
    return torch.cat(all_preds, dim=0) if all_preds else torch.empty(0, dtype=torch.long)


def build_prune_masks(
    neuron_importance: dict,
    keep_fraction: float,
) -> dict:
    """Per-layer top-K masks. Returns Dict[layer_name, 1-D BoolTensor]."""
    masks = {}
    for name, scores in neuron_importance.items():
        n = scores.numel()
        k = max(1, int(round(keep_fraction * n)))
        _, idx = torch.topk(scores.abs(), k, largest=True)
        mask = torch.zeros(n, dtype=torch.bool)
        mask[idx] = True
        masks[name] = mask
    return masks


def apply_filter_masks_to_conv(model: nn.Module, masks: dict) -> int:
    """
    Zero out Conv2d output channels whose importance is not in the top-K.

    The masks dict is keyed by the module path that InterpSuite saw
    (e.g. 'vgg.features.0'). We walk named_modules on the wrapped model,
    match names, and zero out the corresponding `weight[channel_idx]` and
    `bias[channel_idx]` in-place.

    Returns the number of Conv2d layers actually pruned.
    """
    pruned = 0

    for name, module in model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        if name not in masks:
            continue
        mask = masks[name].to(module.weight.device)
        n_out = module.weight.shape[0]
        if mask.numel() != n_out:
            # Shape mismatch (should not happen for Conv2d output channels)
            print(f"  Warning: Shape mismatch for {name}: mask={mask.numel()}, weight={n_out}")
            continue
        kill = ~mask
        with torch.no_grad():
            module.weight[kill] = 0.0
            if module.bias is not None:
                module.bias[kill] = 0.0
        pruned += 1
    return pruned


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 72)
    print("Interpretability-Aware Pruning (VGG16 + CIFAR-10 calibration)")
    print("=" * 72)

    n_calibration = 32
    n_eval = 128
    batch_size = 8
    keep_fraction = 0.70 # keep top-70% of filters per Conv layer

    print(f"\nDevice: {device}")
    print(f"Calibration images: {n_calibration}, eval images: {n_eval}")
    print(f"Prune strategy: keep top {int(keep_fraction*100)}% of Conv filters per layer\n")

    model, calib_set, eval_set = load_model_and_data(device, n_calibration, n_eval)

    # Baseline prediction snapshot
    print("Capturing baseline predictions...")
    baseline_preds = predictions_snapshot(model, eval_set, device, batch_size)

    # -------- Calibration: run LRP over calibration set, collect neuron scores
    print("\nRunning CalibrationRunner with LRP over calibration set...")
    # CRITICAL: We must target each image's actual predicted class, not a fixed class.
    # Otherwise we compute attribution for the wrong class and prune important filters.
    #
    # Strategy: Run calibration per-image with the model's argmax prediction as target.
    print("  Computing per-image targets (argmax predictions)...")

    # First pass: get predictions for calibration set
    calib_loader = torch.utils.data.DataLoader(calib_set, batch_size=batch_size, shuffle=False)
    calib_targets = []
    with torch.no_grad():
        for imgs, _ in calib_loader:
            imgs = imgs.to(device)
            logits = model(pixel_values=imgs).logits
            calib_targets.extend(logits.argmax(dim=-1).cpu().tolist())

    print(f"  Calibration targets: {calib_targets[:10]}... (first 10)")

    # Second pass: run calibration with correct per-image targets
    # We'll accumulate results manually since CalibrationRunner needs per-batch targets
    from interpsuite import ExplanationRun, LRPMethod

    lrp_method = LRPMethod(config={"return_layer_wise": True})

    accumulated = {}
    n_seen = 0

    calib_loader = torch.utils.data.DataLoader(calib_set, batch_size=1, shuffle=False)  # batch_size=1 for per-image targets
    for idx, (imgs, _) in enumerate(calib_loader):
        if idx >= n_calibration:
            break

        imgs = imgs.to(device)
        target_class = calib_targets[idx]

        run = ExplanationRun(
            model=model,
            inputs={"pixel_values": imgs},
            target_spec=LogitTarget(class_idx=target_class),
            method=lrp_method,
            task_type="image-classification",
        )
        result_single = run.execute()
        raw = result_single["raw"]

        # For LRP, raw.values contains the full relevance tensor
        # We need to access metadata to get layer-wise relevance
        if hasattr(raw, 'metadata') and 'layer_wise_relevance' in raw.metadata:
            layer_scores = raw.metadata['layer_wise_relevance']
        elif hasattr(raw, 'layer_wise_relevance') and raw.layer_wise_relevance:
            layer_scores = raw.layer_wise_relevance
        else:
            # get_neuron_scores() is not suitable for filter pruning
            # We need the raw layer-wise relevance with full spatial dimensions
            print(f"  Error: Cannot get layer-wise relevance from LRP output")
            print(f"  Available attributes: {dir(raw)}")
            raise ValueError("LRP must be configured with return_layer_wise=True")

        # Accumulate scores
        for layer, tensor in layer_scores.items():
            # Only keep Conv2d layers
            if "features" not in layer:  # VGG Conv layers are in 'features'
                continue

            t = tensor.detach().cpu().float()
            t = torch.nan_to_num(t, nan=0.0)

            # Aggregate across spatial dimensions (H, W) and batch
            # Conv2d scores are [batch, channels, H, W] -> reduce to [channels]
            if t.ndim == 4:  # [batch, channels, H, W]
                t = t.sum(dim=(0, 2, 3))  # sum over batch, H, W -> [channels]
            elif t.ndim == 3:  # [batch, channels, spatial]
                t = t.sum(dim=(0, 2))
            elif t.ndim == 2:  # [batch, channels]
                t = t.sum(dim=0)
            elif t.ndim == 1:  # already [channels]
                pass  # already correct shape
            else:
                print(f"    Warning: unexpected shape for {layer}: {t.shape}")
                continue

            if layer not in accumulated:
                accumulated[layer] = t.clone()
            else:
                accumulated[layer] += t

        n_seen += 1

    # Average
    for layer in accumulated:
        accumulated[layer] /= n_seen

    # Wrap as CalibrationResult for compatibility
    from interpsuite.calibration.runner import CalibrationResult
    result = CalibrationResult(
        neuron_importance=accumulated,
        n_samples_seen=n_seen,
        method_name="LRP",
        reduce_mode="mean",
        per_layer_stats={},
        layer_type_map={},
    )

    print(f"  Calibration complete: {n_seen} images processed")
    print(f"  Layers scored: {len(result.neuron_importance)}")

    # Filter to only Conv2d layers for pruning
    # Check which layers in the model are actually Conv2d
    conv_layer_names = {name for name, m in model.named_modules() if isinstance(m, nn.Conv2d)}
    conv_scores = {k: v for k, v in result.neuron_importance.items() if k in conv_layer_names}
    print(f"  Conv2d layers for pruning: {len(conv_scores)}")

    # -------- Scale neuron scores per layer
    print("\nScaling per-layer with minmax...")
    scaled = scale(conv_scores, fn="minmax", mode="per_layer")

    # -------- Build masks
    print(f"Building prune masks (keep top {int(keep_fraction*100)}%)...")
    masks = build_prune_masks(scaled, keep_fraction=keep_fraction)
    for name, m in list(masks.items())[:5]:
        print(f"  {name}: keeping {m.sum().item()}/{m.numel()} filters")

    # -------- Apply pruning to Conv2d layers
    print("\nApplying pruning masks to Conv2d layers in-place...")
    n_pruned = apply_filter_masks_to_conv(model, masks)
    print(f"  Pruned {n_pruned} Conv2d layers.")

    # -------- Re-evaluate
    print("\nCapturing post-prune predictions...")
    post_preds = predictions_snapshot(model, eval_set, device, batch_size)
    agree = int((baseline_preds == post_preds).sum().item())
    total = baseline_preds.numel()
    pct = 100.0 * agree / max(total, 1)
    print(f"\n{'='*72}")
    print(f"Prediction agreement with baseline: {agree}/{total} ({pct:.2f}%)")
    print(f"{'='*72}")
    print(
        "\nA high agreement means the pruned filters carried low attribution,\n"
        "i.e. InterpSuite correctly identified the low-importance filters.\n"
    )
    print(f"Results interpretation:")
    print(f"  - Agreement: {pct:.1f}%")
    if pct >= 80:
        print(f"  - Status: Excellent - pruning preserved model behavior")
    elif pct >= 50:
        print(f"  - Status: Moderate - some important filters were pruned")
    else:
        print(f"  - Status: Poor - pruning was too aggressive or attribution is incorrect")
    print(f"\nPossible improvements:")
    print(f"  1. Increase calibration set size (currently {n_calibration} images)")
    print(f"  2. Reduce pruning ratio (currently keeping {int(keep_fraction*100)}%)")
    print(f"  3. Try different attribution method or aggregation strategy")


if __name__ == "__main__":
    main()