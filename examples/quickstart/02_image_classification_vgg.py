#!/usr/bin/env python3
"""
InterpSuite Example: Image classification (VGG) – pixel-level relevance.

Explains which image regions (pixels) contributed most to the predicted class.
Inspired by LRP-eXplains-Transformers (ViT example): pixel heatmaps, gradient*input.
"""
import os
import torch
from torchvision import models, transforms
from torchvision.datasets import CIFAR10
from PIL import Image
import numpy as np

from interpsuite import (
    LogitTarget,
    Saliency,
    ExplanationRun,
)

def get_vgg_and_transform(device="cpu"):
    """Load VGG16 with ImageNet weights and standard transform."""
    weights = models.VGG16_Weights.IMAGENET1K_V1
    model = models.vgg16(weights=weights)
    model.eval()
    model.to(device)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, transform, weights

def vgg_forward_with_kwargs(model, pixel_values):
    """VGG expects positional input; we use pixel_values for InterpSuite API."""
    return model(pixel_values)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("InterpSuite – Image classification (VGG16) – pixel relevance")
    print("=" * 60)

    print("\nLoading VGG16 (ImageNet)...")
    model, transform, weights = get_vgg_and_transform(device)
    # Wrap so forward accepts keyword args (InterpSuite expects inputs dict)
    class VGGWrapper(torch.nn.Module):
        def __init__(self, vgg):
            super().__init__()
            self.vgg = vgg
        def forward(self, pixel_values=None, **kwargs):
            out = self.vgg(pixel_values)
            return type("Out", (), {"logits": out})()
    model = VGGWrapper(model)

    print("Loading sample image (CIFAR-10)...")
    dataset = CIFAR10(root=os.path.join(os.path.dirname(__file__), "..", "..", "data"), train=False, download=True, transform=transform)
    img, _ = dataset[0]
    img = img.unsqueeze(0).to(device)
    inputs = {"pixel_values": img}

    with torch.no_grad():
        logits = model(**inputs)
    pred_class = logits.logits.argmax(dim=-1).item()
    prob = torch.softmax(logits.logits, dim=-1)[0, pred_class].item()
    # VGG is ImageNet (1000 classes); use its labels for display
    imagenet_names = weights.meta.get("categories", [])
    pred_label = imagenet_names[pred_class] if pred_class < len(imagenet_names) else f"class_{pred_class}"
    print(f"Prediction: {pred_label} (class {pred_class}), confidence: {prob:.4f}")

    print("\n--- Saliency (pixel-level relevance) ---")
    target = LogitTarget(class_idx=pred_class)
    method = Saliency(config={})
    run = ExplanationRun(
        model=model,
        inputs=inputs,
        target_spec=target,
        method=method,
        task_type="image-classification",
        seed=42,
    )
    result = run.execute()
    canonical = result["canonical"]
    # canonical.values: (H, W) spatial map
    rel_map = canonical.values.detach().cpu().numpy()
    print(f"Relevance map shape: {rel_map.shape}")
    print(f"Relevance range: [{rel_map.min():.4f}, {rel_map.max():.4f}]")
    # Simple summary: top-left vs bottom-right quadrant (illustrative)
    h, w = rel_map.shape
    q1 = rel_map[: h // 2, : w // 2].mean()
    q2 = rel_map[: h // 2, w // 2 :].mean()
    q3 = rel_map[h // 2 :, : w // 2].mean()
    q4 = rel_map[h // 2 :, w // 2 :].mean()
    print(f"Quadrant means (TL, TR, BL, BR): {q1:.4f}, {q2:.4f}, {q3:.4f}, {q4:.4f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "examples_out")
        os.makedirs(out_dir, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        # Denormalize for display
        mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
        img_disp = img.cpu().numpy()[0].transpose(1, 2, 0) * std[0].transpose(1, 2, 0) + mean[0].transpose(1, 2, 0)
        img_disp = np.clip(img_disp, 0, 1)
        axes[0].imshow(img_disp)
        axes[0].set_title("Input")
        axes[0].axis("off")
        im = axes[1].imshow(rel_map, cmap="hot")
        axes[1].set_title("Pixel relevance (Saliency)")
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1])
        plt.tight_layout()
        path = os.path.join(out_dir, "02_image_relevance.png")
        plt.savefig(path)
        plt.close()
        print(f"Saved heatmap to {path}")
    except Exception as e:
        print(f"(Matplotlib save skipped: {e})")

    print("\nDone. Pixel relevance can be visualized as heatmaps (e.g. like LXT ViT example).")

if __name__ == "__main__":
    main()
