# -*- coding: utf-8 -*-
"""InterpSuite Method Comparison: LRP vs IG vs DLB — Image Classification

This comprehensive notebook demonstrates all three InterpSuite methods on the same
image classification task, enabling direct comparison of:
- Explanation quality and interpretation
- Pixel-level attribution patterns and heatmaps
- Layer-wise analysis capabilities
- Computational performance and resource usage
- Evaluation metrics and consistency
- Conservation/faithfulness properties

Perfect for: Understanding method differences, choosing which method to use,
validating explanation quality across approaches.
"""

"""## 1. Installation"""

USERNAME = "Lexsi-Labs"
REPO = "interpsuite"
BRANCH = "main"

REPO_URL = f"git+https://github.com/{USERNAME}/{REPO}.git@{BRANCH}"
!pip install --extra-index-url https://download.pytorch.org/whl/cu126 {REPO_URL}
!pip install torchvision Pillow requests --quiet

"""## 2. Imports & Setup"""

import os
import copy
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from torchvision.models import vgg16, VGG16_Weights
from torchvision import transforms
from PIL import Image
import requests
from io import BytesIO
from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import LogitTarget
from interpsuite.core.methods.relevance import LRPMethod, DLBacktraceMethod
from interpsuite.core.methods.gradient import IntegratedGradients
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results
from interpsuite import (
    ArtifactManager, RunManifest, SaveOptions,
    MultiMethodBundle, compare_canonical_attributions,
)

warnings.filterwarnings("ignore")
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

"""## 3. Load Model & Image"""

MODEL_NAME = "VGG16 (ImageNet)"
print(f"Loading {MODEL_NAME}...")

# Wrapper so all three methods receive pixel_values as a keyword argument.
# IG needs this for its baseline interpolation path (calls with inputs_embeds-style kwarg).
# Properties expose features/avgpool/classifier so InterpSuite's LRP Zennit backend
# can detect VGG's CNN architecture without double-registering submodules.
class VGGWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.vgg = base_model

    @property
    def features(self):
        return self.vgg.features

    @property
    def avgpool(self):
        return self.vgg.avgpool

    @property
    def classifier(self):
        return self.vgg.classifier

    def forward(self, pixel_values=None, **kwargs):
        return self.vgg(pixel_values)

weights = VGG16_Weights.IMAGENET1K_V1
model = VGGWrapper(vgg16(weights=weights)).to("cuda").eval()
class_names = weights.meta["categories"]
print(f"{MODEL_NAME} loaded — {len(class_names)} ImageNet classes")

# ── Image loading ──────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

IMAGE_URL = "https://images.unsplash.com/photo-1633722715463-d30f4f325e24?w=500"
print(f"\nLoading sample image...")
try:
    response = requests.get(IMAGE_URL, timeout=10)
    pil_image = Image.open(BytesIO(response.content)).convert("RGB")
    print("Image loaded from URL")
except Exception as e:
    print(f"URL failed ({e}), using solid fallback")
    pil_image = Image.new("RGB", (224, 224), color=(218, 165, 32))

image = transform(pil_image).unsqueeze(0).to("cuda")
inputs = {"pixel_values": image}

# ── Prediction ────────────────────────────────────────────────────────────────
with torch.no_grad():
    logits = model(pixel_values=image)
    pred_class = logits.argmax(dim=-1).item()
    pred_prob = torch.softmax(logits, dim=-1)[0, pred_class].item()
    pred_logit = logits[0, pred_class].item()

print(f"\nPredicted: {class_names[pred_class]}")
print(f"  Confidence: {pred_prob:.4f}  |  Logit: {pred_logit:.4f}")

top5_probs, top5_ids = torch.topk(torch.softmax(logits, dim=-1)[0], 5)
print("\nTop 5 predictions:")
for i, (cls_id, prob) in enumerate(zip(top5_ids, top5_probs)):
    print(f"  {i+1}. {class_names[cls_id.item()]:<30} {prob.item():.4f}")

# ── Input image display ───────────────────────────────────────────────────────
def denormalize(tensor):
    img = tensor.cpu().clone()
    img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    return torch.clamp(img, 0, 1).permute(1, 2, 0).numpy()

image_np = denormalize(image[0])
plt.figure(figsize=(5, 5))
plt.imshow(image_np)
plt.title(f"Input: {class_names[pred_class]} ({pred_prob:.3f})")
plt.axis("off")
plt.tight_layout()
plt.show()

target_spec = LogitTarget(class_idx=pred_class)

# LRP ZBox bounds: normalized pixel-value range [0,1] → in standardised space.
# Required for the first-layer rule so that LRP conserves relevance at the pixels.
mean_t = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to("cuda")
std_t  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to("cuda")
lrp_low  = (torch.zeros_like(image) - mean_t) / std_t
lrp_high = (torch.ones_like(image)  - mean_t) / std_t

# Save pristine model state before any method runs
pristine_model_state = copy.deepcopy(model.state_dict())

"""## 4. Run Attribution - IG DLB & LRP"""

# ============================================================================
# 4.1 INTEGRATED GRADIENTS ATTRIBUTION
# ============================================================================
print("="*70)
print("4.1 INTEGRATED GRADIENTS ATTRIBUTION")
print("="*70)

method_ig = IntegratedGradients(config={"n_steps": 50, "return_layer_wise": True})
run_ig = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec, method=method_ig,
    task_type="image-classification", seed=42
)

print("Executing Integrated Gradients...")
results_ig = run_ig.execute()
raw_ig = results_ig["raw"]
canonical_ig = results_ig["canonical"]

print(f"IG completed")
print(f"  Method: {raw_ig.method_name}")
print(f"  Steps: {raw_ig.metadata.get('n_steps')}")
print(f"  Target scalar: {raw_ig.target_scalar_value:.4f}")
print(f"  Duration: {results_ig['resource_usage']['duration_sec']:.3f}s")

# ============================================================================
# 4.2 DLBACKTRACE ATTRIBUTION
# ============================================================================
print("\n" + "="*70)
print("4.2 DLBACKTRACE ATTRIBUTION")
print("="*70)

method_dlb = DLBacktraceMethod(config={"dl_task": "image-classification", "debug": False})
run_dlb = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec, method=method_dlb,
    task_type="image-classification", seed=42
)

print("Executing DLBacktrace...")
results_dlb = run_dlb.execute()
raw_dlb = results_dlb["raw"]
canonical_dlb = results_dlb["canonical"]

print(f"DLBacktrace completed")
print(f"  Method: {raw_dlb.method_name}")
print(f"  Duration: {results_dlb['resource_usage']['duration_sec']:.3f}s")

# ============================================================================
# 4.3 LRP ATTRIBUTION
# ============================================================================
print("\n" + "="*70)
print("4.3 LRP ATTRIBUTION")
print("="*70)

method_lrp = LRPMethod(config={
    "verbose": False,
    "return_layer_wise": True,
    "epsilon": 1e-6,
    "gamma": 0.25,
    "low": lrp_low,
    "high": lrp_high,
})
run_lrp = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec, method=method_lrp,
    task_type="image-classification", seed=42
)

print("Executing LRP...")
results_lrp = run_lrp.execute()
raw_lrp = results_lrp["raw"]
canonical_lrp = results_lrp["canonical"]

print(f"LRP completed")
print(f"  Method: {raw_lrp.method_name}")
print(f"  Backend: {raw_lrp.metadata.get('backend', 'N/A')}")
print(f"  Target scalar: {raw_lrp.target_scalar_value:.4f}")
_ce = raw_lrp.metadata.get('conservation_error', None)
print(f"  Conservation error: {_ce:.6f}" if _ce is not None else "  Conservation error: N/A")
print(f"  Duration: {results_lrp['resource_usage']['duration_sec']:.3f}s")

"""## 5. Spatial Attributions Comparison"""

print("\n" + "="*70)
print("SPATIAL ATTRIBUTIONS COMPARISON")
print("="*70)

# ── Extract spatial [H, W] maps from raw outputs ──────────────────────────────
# LRP: raw.values[0] → [C, H, W] signed relevance tensor
spatial_lrp = raw_lrp.values[0].detach().float().cpu().sum(dim=0).numpy()

# IG: raw.values[0] → [C, H, W] signed attribution tensor
spatial_ig = raw_ig.values[0].detach().float().cpu().sum(dim=0).numpy()

# DLB: raw.values is a dict keyed by input name → [1, C, H, W] tensor
# DLBacktrace relevances are non-negative by design; sum absolute channel values
spatial_dlb = np.abs(
    raw_dlb.values["pixel_values"][0].float().cpu().numpy()
).sum(axis=0)

print(f"\nSpatial map shapes: LRP={spatial_lrp.shape}, IG={spatial_ig.shape}, DLB={spatial_dlb.shape}")

# ── Statistics table ──────────────────────────────────────────────────────────
print(f"\nBasic statistics (spatial [H×W] map):")
print(f"{'Method':<12} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12} {'AbsSum':<12}")
print("-" * 72)
for method, smap in [("IG", spatial_ig), ("DLB", spatial_dlb), ("LRP", spatial_lrp)]:
    print(f"{method:<12} {smap.mean():<12.4f} {smap.std():<12.4f} "
          f"{smap.min():<12.4f} {smap.max():<12.4f} {np.abs(smap).sum():<12.4f}")

# ── Conservation check ────────────────────────────────────────────────────────
lrp_total_rel = raw_lrp.values[0].sum().item()
print(f"\nConservation check (LRP total relevance vs target logit):")
print(f"  Target logit: {raw_lrp.target_scalar_value:.4f}")
print(f"  Total relevance: {lrp_total_rel:.4f}")
print(f"  Conservation error: {abs(lrp_total_rel - raw_lrp.target_scalar_value):.6f}")
print(f"  IG target scalar: {raw_ig.target_scalar_value:.4f} (no conservation guarantee)")
print(f"  DLB: no conservation property")

"""## 6. Visualization & Side-by-Side Comparison"""

print("\n" + "="*70)
print("VISUALIZATION & COMPARISON")
print("="*70)

# ── 1. Heatmaps + overlays side-by-side ──────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(22, 11))

# Row 0: raw heatmaps
axes[0, 0].imshow(image_np)
axes[0, 0].set_title("Original Image", fontsize=12)
axes[0, 0].axis("off")

for col, (method, smap, cmap, label) in enumerate([
    ("IG",  spatial_ig,  "seismic", "signed"),
    ("DLB", spatial_dlb, "hot",     "magnitude"),
    ("LRP", spatial_lrp, "seismic", "signed"),
], start=1):
    vmax = np.abs(smap).max()
    vmin = -vmax if cmap == "seismic" else 0
    im = axes[0, col].imshow(smap, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[0, col].set_title(f"{method} Heatmap ({label})\n(Target: {pred_logit:.3f})", fontsize=11)
    axes[0, col].axis("off")
    plt.colorbar(im, ax=axes[0, col], fraction=0.046, pad=0.04)

# Row 1: overlays
axes[1, 0].imshow(image_np)
axes[1, 0].set_title("Original (reference)", fontsize=12)
axes[1, 0].axis("off")

for col, (method, smap, cmap) in enumerate([
    ("IG",  spatial_ig,  "hot"),
    ("DLB", spatial_dlb, "hot"),
    ("LRP", spatial_lrp, "hot"),
], start=1):
    norm = np.abs(smap)
    norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-8)
    axes[1, col].imshow(image_np)
    axes[1, col].imshow(norm, cmap=cmap, alpha=0.55)
    axes[1, col].set_title(f"{method} Overlay", fontsize=11)
    axes[1, col].axis("off")

plt.suptitle(f"Attribution Comparison — {class_names[pred_class]}", fontsize=14, y=1.01)
plt.tight_layout()
plt.show()
print("Heatmaps and overlays shown")

# ── 2. Correlation heatmap between methods ────────────────────────────────────
# Flatten and normalise to absolute importance for fair cross-method comparison
def abs_norm_flat(m):
    a = np.abs(m).flatten().astype(np.float64)
    return a / (a.max() + 1e-8)

flat_ig  = abs_norm_flat(spatial_ig)
flat_dlb = abs_norm_flat(spatial_dlb)
flat_lrp = abs_norm_flat(spatial_lrp)

corr_ig_dlb, _ = spearmanr(flat_ig, flat_dlb)
corr_ig_lrp, _ = spearmanr(flat_ig, flat_lrp)
corr_dlb_lrp, _ = spearmanr(flat_dlb, flat_lrp)
# alias used later
corr_lrp_ig  = corr_ig_lrp
corr_lrp_dlb = corr_dlb_lrp

correlation_matrix = np.array([
    [1.0,         corr_ig_dlb,  corr_ig_lrp],
    [corr_ig_dlb, 1.0,          corr_dlb_lrp],
    [corr_ig_lrp, corr_dlb_lrp, 1.0],
])

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    correlation_matrix,
    annot=True, fmt=".3f", cmap="coolwarm",
    center=0, vmin=-1, vmax=1,
    xticklabels=["IG", "DLB", "LRP"],
    yticklabels=["IG", "DLB", "LRP"],
    ax=ax, cbar_kws={"label": "Spearman ρ"},
)
ax.set_title("Pixel-Importance Correlation Between Methods")
plt.tight_layout()
plt.show()
print("Correlation heatmap shown")

print(f"\nSpearman rank correlation (absolute importance, flattened {spatial_lrp.size} pixels):")
print(f"  IG  vs LRP: {corr_ig_lrp:.3f}")
print(f"  IG  vs DLB: {corr_ig_dlb:.3f}")
print(f"  DLB vs LRP: {corr_dlb_lrp:.3f}")

# ── 3. Top spatial regions per method ────────────────────────────────────────
print("\n>>> Top 3 most important spatial regions per method (16×16 patches):")
PATCH = 16
H, W = spatial_lrp.shape

for method, smap in [("IG", spatial_ig), ("DLB", spatial_dlb), ("LRP", spatial_lrp)]:
    patch_scores = {}
    for r in range(0, H - PATCH + 1, PATCH):
        for c in range(0, W - PATCH + 1, PATCH):
            patch = np.abs(smap[r:r+PATCH, c:c+PATCH])
            patch_scores[(r, c)] = patch.sum()
    top3 = sorted(patch_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    print(f"\n{method}:")
    for i, ((r, c), score) in enumerate(top3, 1):
        print(f"  {i}. row={r:3d}-{r+PATCH}, col={c:3d}-{c+PATCH}  score={score:.4f}")

# ── 4. Quadrant analysis ──────────────────────────────────────────────────────
print("\n>>> Quadrant importance (% of total absolute attribution):")
mid_h, mid_w = H // 2, W // 2
quadrants = {
    "Top-Left":     (0,     mid_h, 0,     mid_w),
    "Top-Right":    (0,     mid_h, mid_w, W),
    "Bottom-Left":  (mid_h, H,     0,     mid_w),
    "Bottom-Right": (mid_h, H,     mid_w, W),
}

print(f"{'Quadrant':<15}", end="")
for m in ["IG", "DLB", "LRP"]:
    print(f"  {m:<8}", end="")
print()
print("-" * 42)

for qname, (r0, r1, c0, c1) in quadrants.items():
    print(f"{qname:<15}", end="")
    for smap in [spatial_ig, spatial_dlb, spatial_lrp]:
        total = np.abs(smap).sum() + 1e-8
        pct = 100 * np.abs(smap[r0:r1, c0:c1]).sum() / total
        print(f"  {pct:6.1f}%  ", end="")
    print()

"""## 7. Layer-Wise Analysis Comparison"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS COMPARISON")
print("="*70)

# Restore pristine model state before DLB layer-wise run
# (LRP may have modified hooks/state in Section 4)
model.load_state_dict(pristine_model_state)
model.eval()

print("\n>>> Top 5 most important layers per method:")

lrp_layer_scores = raw_lrp.get_layer_scores()
ig_layer_scores  = raw_ig.get_layer_scores()

top_lrp = sorted(lrp_layer_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
top_ig  = sorted(ig_layer_scores.items(),  key=lambda x: abs(x[1]), reverse=True)[:5]

print("\nLRP Top 5:")
for i, (name, score) in enumerate(top_lrp, 1):
    print(f"  {i}. {name}: {score:.6f}")

print("\nIG Top 5:")
for i, (name, score) in enumerate(top_ig, 1):
    print(f"  {i}. {name}: {score:.6f}")

# DLB layer-wise requires a separate run with return_layer_wise=True
method_dlb_layerwise = DLBacktraceMethod(config={
    "dl_task": "image-classification",
    "debug": False,
    "return_layer_wise": True,
})
run_dlb_layerwise = ExplanationRun(
    model=model, inputs=inputs, target_spec=target_spec,
    method=method_dlb_layerwise, task_type="image-classification", seed=42
)
raw_dlb_layerwise = run_dlb_layerwise.execute()["raw"]

dlb_output_scores = raw_dlb_layerwise.get_output_neuron_scores(model=model)
top_dlb = sorted(dlb_output_scores.items(), key=lambda x: x[1].sum().item(), reverse=True)[:5]
print("\nDLB Top 5 (output-channel scores):")
for i, (name, scores) in enumerate(top_dlb, 1):
    print(f"  {i}. {name}: {scores.sum().item():.6f}")

# DLB-specific: detailed relevance breakdown and computation graph
print("\n>>> DLB Detailed Relevance Info:")
print("-" * 70)
raw_dlb_layerwise.print_all_relevance_info()

print("\n>>> Saving DLB computation graph visualization...")
raw_dlb_layerwise.visualize_dlbacktrace(output_path="comparison_image_dlbacktrace")
print("Graph visualization saved to: comparison_image_dlbacktrace.png")

# Layer-wise data availability
print(f"\n>>> Layer-wise data availability:")
print(f"  LRP: {len(raw_lrp.get_neuron_scores())} tracked layers")
print(f"  IG:  {len(raw_ig.get_neuron_scores())} tracked layers")
print(f"  DLB: {len(dlb_output_scores)} prunable layers (Conv2d + Linear)")

print("\n>>> LRP Compact View:")
raw_lrp.print_layer_wise_info_compact()

print("\n>>> IG Compact View:")
raw_ig.print_layer_wise_info_compact()

"""## 8. Evaluation & Performance Comparison"""

print("\n" + "="*70)
print("EVALUATION & PERFORMANCE COMPARISON")
print("="*70)

resource_comparison = pd.DataFrame({
    "Metric": ["Duration (s)", "Peak CPU RAM (GB)", "Peak GPU VRAM (GB)"],
    "LRP": [
        results_lrp["resource_usage"]["duration_sec"],
        results_lrp["resource_usage"]["peak_cpu_ram_gb"],
        results_lrp["resource_usage"]["peak_gpu_vram_gb"],
    ],
    "IG": [
        results_ig["resource_usage"]["duration_sec"],
        results_ig["resource_usage"]["peak_cpu_ram_gb"],
        results_ig["resource_usage"]["peak_gpu_vram_gb"],
    ],
    "DLB": [
        results_dlb["resource_usage"]["duration_sec"],
        results_dlb["resource_usage"]["peak_cpu_ram_gb"],
        results_dlb["resource_usage"]["peak_gpu_vram_gb"],
    ],
})
print("\nResource Usage Comparison:")
print(resource_comparison.to_string(index=False))

eval_config = {
    "sanity_checks": {
        "numeric_validity": True,
        "sensitivity": True,
        "randomization": False,
    },
    "faithfulness": {
        "deletion_curve": False,
        "insertion_curve": False,
        "loo_correlation": True,
        "loo_batch_size": 4,
        "loo_patch_size": 14,
    },
    "stability": {
        "enabled": True,
        "num_seeds": 3,
        "base_seed": 42,
    },
}

print("\n" + "-"*70)
print("LRP Evaluation")
print("-"*70)

def method_fn_lrp(m, inp):
    return ExplanationRun(
        model=m, inputs=inp, target_spec=target_spec,
        method=LRPMethod(config={
            "verbose": False,
            "epsilon": 1e-6,
            "gamma": 0.25,
            "low": lrp_low,
            "high": lrp_high,
        }),
        task_type="image-classification", seed=None,
    ).execute()["canonical"]

metrics_lrp = run_comprehensive_evaluation(
    result=results_lrp, model=model,
    inputs=inputs, task_type="image-classification",
    config=eval_config, tokenizer=None, method_fn=method_fn_lrp,
)
display_evaluation_results(metrics_lrp, "image-classification")

print("\n" + "-"*70)
print("Integrated Gradients Evaluation")
print("-"*70)

def method_fn_ig(m, inp):
    return ExplanationRun(
        model=m, inputs=inp, target_spec=target_spec,
        method=IntegratedGradients(config={"n_steps": 50, "return_layer_wise": False}),
        task_type="image-classification", seed=None,
    ).execute()["canonical"]

metrics_ig = run_comprehensive_evaluation(
    result=results_ig, model=model,
    inputs=inputs, task_type="image-classification",
    config=eval_config, tokenizer=None, method_fn=method_fn_ig,
)
display_evaluation_results(metrics_ig, "image-classification")

print("\n" + "-"*70)
print("DLBacktrace Evaluation")
print("-"*70)

# Restore pristine state before DLB evaluation (LRP modified hooks in Section 4)
model.load_state_dict(pristine_model_state)
model.eval()

def method_fn_dlb(m, inp):
    return ExplanationRun(
        model=m, inputs=inp, target_spec=target_spec,
        method=DLBacktraceMethod(config={"dl_task": "image-classification", "debug": False}),
        task_type="image-classification", seed=None,
    ).execute()["canonical"]

metrics_dlb = run_comprehensive_evaluation(
    result=results_dlb, model=model,
    inputs=inputs, task_type="image-classification",
    config=eval_config, tokenizer=None, method_fn=method_fn_dlb,
)
display_evaluation_results(metrics_dlb, "image-classification")

"""## 9. Summary"""

print("\n" + "="*70)
print("METHOD COMPARISON SUMMARY")
print("="*70)

_lrp_cons = raw_lrp.metadata.get('conservation_error', None)
_lrp_cons_str = f"{_lrp_cons:.6f}" if _lrp_cons is not None else "N/A"

summary_df = pd.DataFrame({
    "Aspect": [
        "Speed",
        "Memory Usage",
        "Conservation Error",
        "Ranking Consistency",
    ],
    "LRP": [
        f"{results_lrp['resource_usage']['duration_sec']:.3f}s",
        f"{results_lrp['resource_usage']['peak_gpu_vram_gb']:.2f}GB",
        _lrp_cons_str,
        f"{corr_lrp_ig:.3f} (vs IG)",
    ],
    "IG": [
        f"{results_ig['resource_usage']['duration_sec']:.3f}s",
        f"{results_ig['resource_usage']['peak_gpu_vram_gb']:.2f}GB",
        "N/A",
        f"{corr_lrp_ig:.3f} (vs LRP)",
    ],
    "DLB": [
        f"{results_dlb['resource_usage']['duration_sec']:.3f}s",
        f"{results_dlb['resource_usage']['peak_gpu_vram_gb']:.2f}GB",
        "N/A",
        f"{corr_ig_dlb:.3f} (vs IG)",
    ],
})

print("\n" + summary_df.to_string())

print("\n" + "="*70)
print("INTERPRETATION GUIDE")
print("="*70)
print("""
LRP (Layer-wise Relevance Propagation):
  - Decomposes prediction into per-pixel contributions
  - Relevances are meant to add up to the target logit; check raw.metadata['conservation_gap']
  - ZBox rule ensures correct handling of the pixel input layer
  - Red pixels support the prediction; blue pixels suppress it

Integrated Gradients (IG):
  - Gradient-based attribution along baseline→input interpolation path
  - Baseline is the zero image (black); Completeness axiom holds
  - Positive attributions: increasing pixel value helps the prediction

DLBacktrace (DLB):
  - Traces the computation graph during forward pass; no gradients
  - Relevance values are non-negative magnitudes (not signed)
  - Needs an NVIDIA GPU machine with the CUDA toolkit; read
    https://interpsuite.lexsi.ai/methods/dlbacktrace/#requirements

CONSENSUS:
  - High spatial correlation → methods agree on which regions matter
  - Differences reveal method-specific sensitivities
  - Use LRP for signed relevance; IG for gradient sensitivity;
    DLB for relevance traced through the computation graph
""")

"""## 10. Bundle & Multi-Method Comparison"""

print("\n" + "="*70)
print("MULTI-METHOD BUNDLE & COMPARISON")
print("="*70)

bundle = MultiMethodBundle(
    raw_outputs=[raw_lrp, raw_ig, raw_dlb_layerwise],
    neuron_scores_per_method=[
        raw_lrp.get_neuron_scores(),
        raw_ig.get_neuron_scores(),
        raw_dlb_layerwise.get_neuron_scores(),
    ],
    method_names=["LRP", "IG", "DLB"],
)

print(f"\nMultiMethodBundle created with {len(bundle.method_names)} methods")
print(f"  Methods: {bundle.method_names}")
print(f"  Common layers: {len(bundle.common_layer_names)}")

print("\n>>> Comparing Canonical Attributions Between Methods")
print("-" * 70)

comparison_lrp_ig  = compare_canonical_attributions(canonical_lrp, canonical_ig)
comparison_lrp_dlb = compare_canonical_attributions(canonical_lrp, canonical_dlb)
comparison_ig_dlb  = compare_canonical_attributions(canonical_ig,  canonical_dlb)

print(f"\nLRP vs IG:  spearman={comparison_lrp_ig['spearman']:.3f},  pearson={comparison_lrp_ig['pearson']:.3f}")
print(f"LRP vs DLB: spearman={comparison_lrp_dlb['spearman']:.3f},  pearson={comparison_lrp_dlb['pearson']:.3f}")
print(f"IG  vs DLB: spearman={comparison_ig_dlb['spearman']:.3f},  pearson={comparison_ig_dlb['pearson']:.3f}")

"""## 11. Artifact Management with ArtifactManager"""

print("\n" + "="*70)
print("ARTIFACT MANAGEMENT & PERSISTENCE")
print("="*70)

from datetime import datetime

artifact_manager = ArtifactManager(base_path="./comparison_artifacts_image")

manifest = RunManifest(
    run_id=f"img_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    model_name=MODEL_NAME,
    task_type="image-classification",
    metrics={
        "methods": ["LRP", "IG", "DLB"],
        "predicted_class": class_names[pred_class],
        "predicted_logit": float(raw_lrp.target_scalar_value),
        "spatial_correlations": {
            "LRP_vs_IG":  float(corr_lrp_ig),
            "LRP_vs_DLB": float(corr_lrp_dlb),
            "IG_vs_DLB":  float(corr_ig_dlb),
        },
    },
)

save_options = SaveOptions(attribution_only=False, chunk_layer_wise=False)

artifact_manager.save_run(
    manifest,
    results_lrp["raw"],
    results_lrp["canonical"],
    resource_usage=results_lrp["resource_usage"],
    save_options=save_options,
)

print(f"\nResults saved")
print(f"  Run ID: {manifest.run_id}")
print(f"  Path:   {artifact_manager.base_path / manifest.run_id}")
print(f"  Exists: {artifact_manager.run_exists(manifest.run_id)}")

print("\n" + "="*70)
print("COMPREHENSIVE IMAGE CLASSIFICATION COMPARISON COMPLETE")
print("="*70)

print(f"\nInput: {class_names[pred_class]} (logit={pred_logit:.4f})")
print(f"Methods: LRP, IG, DLB")
print(f"Spatial correlation: LRP↔IG={corr_lrp_ig:.3f}, LRP↔DLB={corr_lrp_dlb:.3f}, IG↔DLB={corr_ig_dlb:.3f}")
print(f"\nArtifacts: {artifact_manager.base_path / manifest.run_id}")
