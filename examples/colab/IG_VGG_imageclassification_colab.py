# -*- coding: utf-8 -*-
"""InterpSuite Integrated Gradients — Image Classification with VGG

Integrated Gradients computes attributions by integrating gradients along
a straight-line path from a baseline to the input. This notebook demonstrates:
- Running Integrated Gradients on VGG for image classification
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
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image
import requests
from io import BytesIO
from interpsuite.core.run import ExplanationRun
from interpsuite.core.target import LogitTarget
from interpsuite.core.methods.gradient import IntegratedGradients
from interpsuite.evaluation.evaluator import run_comprehensive_evaluation, display_evaluation_results

"""## 3. Load Model & Image"""

print("\nLoading VGG16 model...")

# Wrap VGG to accept pixel_values keyword argument (needed for IntegratedGradients)
class VGGWrapper(torch.nn.Module):
    """Wrapper to make VGG compatible with pixel_values keyword argument."""
    def __init__(self, base_model):
        super().__init__()
        self.vgg = base_model
        # Copy attributes for compatibility
        if hasattr(base_model, 'features'):
            self.features = base_model.features
        if hasattr(base_model, 'avgpool'):
            self.avgpool = base_model.avgpool
        if hasattr(base_model, 'classifier'):
            self.classifier = base_model.classifier
    
    def forward(self, pixel_values=None, **kwargs):
        if pixel_values is None:
            raise ValueError("pixel_values is required")
        return self.vgg(pixel_values)

base_model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).to("cuda").eval()
model = VGGWrapper(base_model).to("cuda").eval()
print("Model loaded and wrapped")
print(f"  Model type: {type(model).__name__}")

# Load ImageNet class labels with error handling
try:
    LABELS_URL = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    labels_response = requests.get(LABELS_URL, timeout=10)
    labels_response.raise_for_status()
    labels = labels_response.json()
    print("ImageNet labels loaded")
except Exception as e:
    print(f"Failed to load ImageNet labels: {e}")
    print("Using fallback labels...")
    # Create basic fallback labels for common ImageNet classes
    labels = [f"class_{i}" for i in range(1000)]
    labels[207] = "golden_retriever"  # Common golden retriever class
    labels[208] = "labrador_retriever"
    labels[281] = "tabby_cat"
    labels[285] = "egyptian_cat"


# Load sample image with proper headers and better URLs
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

IMAGE_URLS = [
    # Direct URLs that should work better
    "https://images.unsplash.com/photo-1552053831-71594a27632d?w=512&h=512&fit=crop",
    "https://images.unsplash.com/photo-1583337130417-3346a1be7dee?w=512&h=512&fit=crop",
    # Alternative approach - use a simple test image that looks like a dog
    "https://picsum.photos/512/512?random=1"
]

image = None
for i, url in enumerate(IMAGE_URLS):
    try:
        print(f"Trying image URL {i+1}/{len(IMAGE_URLS)}...")
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        # Try to open as image
        image = Image.open(BytesIO(response.content)).convert('RGB')
        print(f"Image loaded successfully from URL {i+1}")
        break
    except Exception as e:
        print(f"Failed to load from URL {i+1}: {str(e)}")

if image is None:
    # Create a more realistic test image that resembles a golden retriever
    print("Creating golden retriever-like test image...")
    import numpy as np
    
    # Create a 224x224 image with golden retriever colors
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    
    # Golden/tan background
    base_color = np.array([218, 165, 32])  # Golden color
    arr[:, :] = base_color
    
    # Add texture variation to simulate fur
    for i in range(224):
        for j in range(224):
            # Add some random variation
            variation = np.random.randint(-15, 15, 3)
            arr[i, j] = np.clip(base_color + variation, 0, 255)
    
    # Add darker areas for depth (ears, shadows)
    # Ear areas
    arr[40:80, 70:100] = np.clip(arr[40:80, 70:100] * 0.7, 0, 255).astype(np.uint8)
    arr[40:80, 124:154] = np.clip(arr[40:80, 124:154] * 0.7, 0, 255).astype(np.uint8)
    
    # Face area (slightly lighter)
    arr[80:140, 90:134] = np.clip(arr[80:140, 90:134] * 1.1, 0, 255).astype(np.uint8)
    
    # Eyes (dark)
    arr[95:105, 100:110] = [40, 25, 15]
    arr[95:105, 114:124] = [40, 25, 15]
    
    # Nose (black)
    arr[115:125, 107:117] = [20, 15, 10]
    
    # Mouth area
    arr[125:135, 105:119] = [180, 140, 90]
    
    # Body (gradient from golden to slightly darker)
    for i in range(140, 224):
        factor = 1.0 - (i - 140) / 84 * 0.2  # Gradual darkening
        arr[i, :] = np.clip(arr[i, :] * factor, 0, 255).astype(np.uint8)
    
    image = Image.fromarray(arr)
    print("Golden retriever-like test image created")

# Display image
plt.figure(figsize=(6, 6))
plt.imshow(image)
plt.axis('off')
plt.title('Input Image')
plt.savefig('input_image.png', dpi=150, bbox_inches='tight')
plt.show()

# Preprocess
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

input_tensor = preprocess(image).unsqueeze(0).to("cuda")
inputs = {"pixel_values": input_tensor}

# Get prediction
with torch.no_grad():
    logits = model(pixel_values=input_tensor)
    pred_class = logits.argmax(dim=-1).item()
    pred_prob = torch.softmax(logits, dim=-1)[0, pred_class].item()
    pred_label = labels[pred_class]

print(f"\nPredicted class: {pred_class} ({pred_label})")
print(f"Confidence: {pred_prob:.4f}")

# Show top 5 predictions
top5_probs, top5_ids = torch.topk(torch.softmax(logits, dim=-1), 5)
print("\nTop 5 predictions:")
for i, (class_id, prob) in enumerate(zip(top5_ids[0], top5_probs[0])):
    print(f"  {i+1}. {labels[class_id.item()]} ({class_id.item()}) -> {prob.item():.4f}")

"""## 4. Run Attribution"""

print("\n" + "="*70)
print("INTEGRATED GRADIENTS IMAGE CLASSIFICATION")
print("="*70)

target_spec = LogitTarget(class_idx=pred_class)
method = IntegratedGradients(config={"n_steps": 50, "return_layer_wise": True})

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=target_spec,
    method=method,
    task_type="image-classification",
    seed=42
)

results = run.execute()
raw = results["raw"]
canonical = results["canonical"]

"""## 5. Attribution Visualization"""

print("\n" + "="*70)
print("PIXEL-LEVEL ATTRIBUTIONS")
print("="*70)

attribution = raw.values[0]
print(f"Attribution shape: {attribution.shape}")
print(f"Total attribution: {attribution.sum().item():.4f}")
print(f"Canonical Output: {canonical.feature_space}")
print(f"Provenance: {canonical.provenance}")
print(f"Resource Usage: {results['resource_usage']}")

# Aggregate attribution across channels
attribution_map = attribution.sum(dim=0).detach().cpu().numpy()  # (H, W)

# Normalize for visualization
attribution_map_norm = (attribution_map - attribution_map.min()) / (attribution_map.max() - attribution_map.min() + 1e-8)

# Create visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Original image
axes[0].imshow(image.resize((224, 224)))
axes[0].set_title('Original Image')
axes[0].axis('off')

# Heatmap
im = axes[1].imshow(attribution_map, cmap='hot')
axes[1].set_title('Integrated Gradients Heatmap')
axes[1].axis('off')
plt.colorbar(im, ax=axes[1])

# Overlay
axes[2].imshow(image.resize((224, 224)))
axes[2].imshow(attribution_map_norm, cmap='hot', alpha=0.5)
axes[2].set_title('Overlay')
axes[2].axis('off')

plt.tight_layout()
plt.savefig('vgg16_ig_visualization.png', dpi=150, bbox_inches='tight')
print("\nVisualization saved to: vgg16_ig_visualization.png")
plt.show()

"""## 6. Layer-Wise Analysis & Neuron Importance"""

print("\n" + "="*70)
print("LAYER-WISE ANALYSIS & NEURON IMPORTANCE")
print("="*70)

output_scores = raw.get_output_neuron_scores(model=model)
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
raw.print_layer_wise_info()

print("\n>>> Compact layer-wise view:")
raw.print_layer_wise_info_compact()

print("\n>>> Comprehensive layer-wise summary:")
raw.print_layer_wise_summary()

print("\n>>> Layer-wise neuron scores (aggregated):")
neuron_scores = raw.get_neuron_scores()
print(f"Total layers with neuron scores: {len(neuron_scores)}")
for name in list(neuron_scores.keys())[:5]:
    scores = neuron_scores[name]
    print(f"  {name}: shape={tuple(scores.shape)}, sum={scores.sum().item():.4f}")

print("\n>>> Available layers:")
layers = raw.list_layers()
print(f"Total layers tracked: {len(layers)}")
print(f"First 5: {layers[:5]}")


"""## 7. Evaluation"""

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
    result=results,
    model=model,
    inputs=inputs,
    task_type="image-classification",
    config=eval_config,
    tokenizer=None,
    method_fn=method_fn
)

display_evaluation_results(metrics, "image-classification")

print("\nIntegrated Gradients Summary:")
print(f"  - Method: {raw.method_name}")
print(f"  - Steps: {raw.metadata.get('n_steps', 'N/A')}")
