# -*- coding: utf-8 -*-
"""InterpSuite LRP — Image Classification with VGG

LRP (Layer-wise Relevance Propagation) explains model predictions by
backpropagating relevance through the network layers. This notebook demonstrates:
- Running LRP on VGG for image classification (automatic backend selection)
- Extracting pixel-level attributions
- Measuring neuron importance
- Evaluating explanation quality (sanity, faithfulness, stability)
"""

"""## 1. Installation"""

USERNAME = "Lexsi-Labs"
REPO = "interpsuite"
BRANCH = "main"

REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}

"""## 2. Imports & Setup"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.models import vgg16, VGG16_Weights
from PIL import Image
import requests
from io import BytesIO
from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import LogitTarget
from interpsuite.core.methods.relevance import LRPMethod
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results

"""## 3. Load Model & Image"""

weights = VGG16_Weights.IMAGENET1K_V1
model = vgg16(weights=weights).to("cuda").eval()
class_names = weights.meta["categories"]

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

SAMPLE_IMAGES = {
    "golden_retriever": "https://images.unsplash.com/photo-1633722715463-d30f4f325e24?w=500",
    "tabby_cat": "https://images.unsplash.com/photo-1574158622682-e40e69881006?w=500",
    "airliner": "https://images.unsplash.com/photo-1436491865332-7a61a109cc05?w=500",
    "sports_car": "https://images.unsplash.com/photo-1583121274602-3e2820c69888?w=500",
    "coffee_mug": "https://images.unsplash.com/photo-1514228742587-6b1558fcca3d?w=500",
}

selected_image = "golden_retriever"
print(f"Loading image: {selected_image}")

try:
    response = requests.get(SAMPLE_IMAGES[selected_image])
    pil_image = Image.open(BytesIO(response.content)).convert('RGB')
except Exception as e:
    print(f"Error loading image: {e}, using fallback")
    pil_image = Image.new('RGB', (224, 224), color='blue')

image = transform(pil_image).unsqueeze(0).to("cuda")

with torch.no_grad():
    logits = model(image)
    pred_class = logits.argmax(dim=-1).item()
    pred_prob = torch.softmax(logits, dim=-1)[0, pred_class].item()

print(f"Predicted: {class_names[pred_class]} ({pred_prob:.4f})")

mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to("cuda")
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to("cuda")
low = ((torch.zeros_like(image) - mean) / std)
high = ((torch.ones_like(image) - mean) / std)

target_spec = LogitTarget(class_idx=pred_class)
method = LRPMethod(config={"return_layer_wise": True, "epsilon": 1e-6, "gamma": 0.25, "low": low, "high": high})

"""## 4. Run Attribution"""

print("\n" + "="*70)
print("LRP IMAGE CLASSIFICATION")
print("="*70)

run = ExplanationRun(
    model=model,
    inputs={"pixel_values": image},
    target_spec=target_spec,
    method=method,
    task_type="image-classification",
    seed=42
)

result = run.execute()
raw = result["raw"]
canonical = result["canonical"]

"""## 5. Attribution Visualization"""

print("\n" + "="*70)
print("PIXEL-LEVEL ATTRIBUTIONS")
print("="*70)

relevance = raw.values[0]
spatial_relevance = relevance.sum(dim=0)

print(f"Relevance shape: {relevance.shape}")
print(f"Spatial relevance range: [{spatial_relevance.min():.4f}, {spatial_relevance.max():.4f}]")
print(f"Backend: {raw.metadata.get('backend', 'N/A')}")
print(f"Conservation error: {raw.metadata.get('conservation_error', 'N/A'):.6f}")

def denormalize(img):
    img = img.cpu().clone()
    img = img * torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    img = img + torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    img = torch.clamp(img, 0, 1)
    return img.permute(1,2,0).numpy()

image_np = denormalize(image[0])
rel_norm = (spatial_relevance - spatial_relevance.min()) / (spatial_relevance.max() - spatial_relevance.min() + 1e-10)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(image_np)
axes[0].set_title("Original Image")
axes[0].axis("off")

im1 = axes[1].imshow(rel_norm.cpu().numpy(), cmap="hot", vmin=0, vmax=1)
axes[1].set_title("Normalized Relevance")
axes[1].axis("off")
plt.colorbar(im1, ax=axes[1])

im2 = axes[2].imshow(spatial_relevance.cpu().numpy(), cmap="hot")
axes[2].set_title("Raw Relevance")
axes[2].axis("off")
plt.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.show()

print(f"\nCanonical Output: {canonical.feature_space}")
print(f"Provenance: {canonical.provenance}")
print(f"Resource Usage: {result['resource_usage']}")

"""## 6. Layer-Wise Analysis & Neuron Importance"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS & NEURON IMPORTANCE")
print("="*70)

method_layerwise = LRPMethod(config={
    'return_layer_wise': True,
    'epsilon': 1e-6,
    'gamma': 0.25,
    'low': low,
    'high': high
})
run_layerwise = ExplanationRun(
    model=model,
    inputs={"pixel_values": image},
    target_spec=target_spec,
    method=method_layerwise,
    task_type="image-classification",
    seed=42
)
raw_layerwise = run_layerwise.execute()["raw"]

output_scores = raw_layerwise.get_output_neuron_scores(model=model)
print(f"\nget_output_neuron_scores(): {len(output_scores)} prunable layers")
print(f"  (Conv2d, Linear — output-channel scores)")

if output_scores:
    for name, scores in list(output_scores.items())[:3]:
        print(f"  {name}: {tuple(scores.shape)}, sum={scores.sum().item():.4f}")

if output_scores:
    top_5 = sorted(output_scores.items(), key=lambda x: x[1].sum().item(), reverse=True)[:5]
    print(f"\nTop 5 most important layers:")
    for name, scores in top_5:
        print(f"  {name}: total={scores.sum().item():.4f}, out_channels={scores.numel()}")

print("\n>>> Layer-wise information (contribution + raw relevance stats):")
raw_layerwise.print_layer_wise_info()

print("\n>>> Compact layer-wise view:")
raw_layerwise.print_layer_wise_info_compact()

print("\n>>> Comprehensive layer-wise summary:")
raw_layerwise.print_layer_wise_summary()

print("\n>>> Layer-wise neuron scores (aggregated):")
neuron_scores = raw_layerwise.get_neuron_scores()
print(f"Total layers with neuron scores: {len(neuron_scores)}")
for name in list(neuron_scores.keys())[:5]:
    scores = neuron_scores[name]
    print(f"  {name}: shape={tuple(scores.shape)}, sum={scores.sum().item():.4f}")

print("\n>>> Available layers:")
layers = raw_layerwise.list_layers()
print(f"Total layers tracked: {len(layers)}")
print(f"First 5: {layers[:5]}")

"""## 7. Additional Visualization"""

print("\n" + "="*70)
print("RELEVANCE HEATMAP")
print("="*70)

img_display = image[0].cpu()
mean_reshaped = mean.cpu().view(3, 1, 1)
std_reshaped = std.cpu().view(3, 1, 1)
img_display = img_display * std_reshaped + mean_reshaped
img_display = torch.clamp(img_display, 0, 1)

heatmap = spatial_relevance.cpu().numpy()
heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img_display.permute(1, 2, 0))
axes[0].set_title("Original Image")
axes[0].axis("off")

im = axes[1].imshow(heatmap, cmap="seismic", vmin=-abs(heatmap).max(), vmax=abs(heatmap).max())
axes[1].set_title("LRP Heatmap (Red=Positive, Blue=Negative)")
axes[1].axis("off")
plt.colorbar(im, ax=axes[1])

axes[2].imshow(img_display.permute(1, 2, 0))
axes[2].imshow(heatmap_norm, cmap="hot", alpha=0.5)
axes[2].set_title("Overlay")
axes[2].axis("off")

plt.tight_layout()
plt.show()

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
        "loo_batch_size": 4,
        "loo_patch_size": 14,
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
        method=method,
        task_type="image-classification",
        seed=None,
    )
    return temp_run.execute()["canonical"]

print("\n>>> Running comprehensive evaluation...")
print("Metrics: Sanity checks, Faithfulness (deletion/insertion curves, LOO), Stability")
print("LOO uses patch-level analysis (14×14); deletion/insertion test pixel importance\n")

metrics = run_comprehensive_evaluation(
    result=result,
    model=model,
    inputs={"pixel_values": image},
    task_type="image-classification",
    config=eval_config,
    tokenizer=None,
    method_fn=method_fn
)

display_evaluation_results(metrics, "image-classification")

print("\nLRP Summary:")
print(f"  - Method: {raw.method_name}")
print(f"  - Backend: {raw.metadata.get('backend', 'N/A')}")



