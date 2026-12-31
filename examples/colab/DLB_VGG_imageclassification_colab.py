# -*- coding: utf-8 -*-
"""InterpSuite DLBacktrace — Image Classification with VGG

DLBacktrace is a computation-graph tracing method that explains model predictions
by backtracing through the forward computation. This notebook demonstrates:
- Running DLBacktrace on VGG for image classification
- Extracting pixel-level attributions
- Visualizing the computation graph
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
from torchvision import datasets, transforms
from torchvision.models import vgg19, VGG19_Weights
from torch.utils.data import DataLoader
from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import LogitTarget
from interpsuite.core.methods.relevance import DLBacktraceMethod
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results

"""## 3. Load Model & Data"""

class_names = ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_dataset = datasets.STL10(root='./data', split='test', transform=transform, download=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

class VGG19_STL(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
        num_ftrs = self.model.classifier[6].in_features
        self.model.classifier[6] = nn.Linear(num_ftrs, 10)

    def forward(self, x):
        return self.model(x)

model = VGG19_STL().to("cuda").eval()
input_tensor, label = next(iter(test_loader))
input_tensor = input_tensor.to("cuda")

with torch.no_grad():
    logits = model(input_tensor)
    predicted_class = logits.argmax(dim=1).item()

print(f"\nActual: {class_names[label.item()]}")
print(f"Predicted: {class_names[predicted_class]}")

target_spec = LogitTarget(class_idx=predicted_class)
method = DLBacktraceMethod(config={"dl_task": "image-classification"})

"""## 4. Run Attribution"""

print("\n" + "="*70)
print("DLBACKTRACE IMAGE CLASSIFICATION")
print("="*70)

run = ExplanationRun(
    model=model,
    inputs={"pixel_values": input_tensor},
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

relevance = raw.values["pixel_values"][0].cpu().numpy()
rel_map = np.abs(relevance).sum(axis=0)

p_low, p_high = np.percentile(rel_map, [2, 98])
rel_clipped = np.clip(rel_map, p_low, p_high)
rel_norm = (rel_clipped - rel_clipped.min()) / (rel_clipped.max() - rel_clipped.min() + 1e-10)

def denormalize(img):
    img = img.cpu().clone()
    img = img * torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    img = img + torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    img = torch.clamp(img, 0, 1)
    return img.permute(1,2,0).numpy()

image_np = denormalize(input_tensor[0])

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(image_np)
axes[0].set_title("Original Image")
axes[0].axis("off")

im1 = axes[1].imshow(rel_norm, cmap="hot", vmin=0, vmax=1)
axes[1].set_title("Normalized Relevance")
axes[1].axis("off")
plt.colorbar(im1, ax=axes[1])

im2 = axes[2].imshow(rel_map, cmap="hot")
axes[2].set_title("Raw Relevance")
axes[2].axis("off")
plt.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.show()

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
raw.visualize_dlbacktrace(output_path="interpsuite_image_classification")
print("Graph visualization saved")

"""## 7. Layer-Wise Analysis & Neuron Importance"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS & NEURON IMPORTANCE")
print("="*70)

method_layerwise = DLBacktraceMethod(config={
    "dl_task": "image-classification",
    "return_layer_wise": True,
})
run_layerwise = ExplanationRun(
    model=model,
    inputs={"pixel_values": input_tensor},
    target_spec=target_spec,
    method=method_layerwise,
    task_type="image-classification",
    seed=42,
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
        method=DLBacktraceMethod(config={"dl_task": "image-classification", "debug": False}),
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
    inputs={"pixel_values": input_tensor},
    task_type="image-classification",
    config=eval_config,
    tokenizer=None,
    method_fn=method_fn
)

display_evaluation_results(metrics, "image-classification")

print("\nDLBacktrace Summary:")
print(f"  - Method: {raw.method_name}")

