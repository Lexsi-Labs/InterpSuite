---
title: InterpSuite
hide:
  - navigation
  - toc
---

<div class="is-hero" markdown>

<img class="is-hero-mark is-hero-mark--light" src="assets/interpsuite-mark-light.png" alt="InterpSuite">
<img class="is-hero-mark is-hero-mark--dark" src="assets/interpsuite-mark-dark.png" alt="InterpSuite">

<h1 class="is-hero-title">Post-hoc interpretability for PyTorch, <em>behind one contract.</em></h1>

<p class="is-tagline">
Run <strong>LRP</strong>, <strong>Integrated Gradients</strong>, Lexsi Labs' <strong>DLBacktrace</strong>,
and five other attribution methods through one reproducible interface, with explicit targets,
comparable outputs, built-in evaluation, and dataset-scale neuron scoring.
</p>

<div class="is-hero-actions" markdown>
[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[Explore methods](methods/overview.md){ .md-button }
[View on GitHub](https://github.com/Lexsi-Labs/InterpSuite){ .md-button }
</div>

<p class="is-chips">
<span>v1.0.0</span>
<span>MIT License</span>
<span>Python 3.10–3.12</span>
<span>PyTorch 2.6</span>
</p>

</div>

## Why InterpSuite

Using LXT, Zennit, DLBacktrace, and gradient methods in the same study usually means writing custom glue code for target extraction, tensor alignment, seeding, and storage. InterpSuite replaces that glue with one run contract:

<div class="grid cards" markdown>

-   **Explicit targets**

    Every run declares the scalar it explains (a class logit, log-probability, contrastive margin, or refusal margin), validates it against the task, and records it.

-   **Comparable outputs**

    Native outputs stay intact in `RawOutput` while `CanonicalOutput` projects every method into one shared token or pixel space, logging the projection rule.

-   **Neurons, heads & pruning**

    Decompose relevance by layer, neuron, and attention head, aggregate importance across whole datasets with `ImportanceScorer`, or score attached SAE features.

-   **Evaluation & provenance**

    Run sanity, faithfulness, and stability checks alongside chunked storage and `RunManifest` records (seed, input hash, library versions, and GPU/CPU cost).

</div>

<figure markdown>
  ![InterpSuite run contract](assets/fig-run-contract.png)
  <figcaption>The InterpSuite run contract: every run validates an explicit target, tracks compute cost, and emits an immutable native <code>RawOutput</code> alongside an aligned <code>CanonicalOutput</code> shared by all downstream tools.</figcaption>
</figure>

## Example output

<figure markdown>
  ![Token scores from LRP, Integrated Gradients and DLBacktrace for the next token of Qwen3-0.6B](assets/example-tokens.png)
  <figcaption>LRP, Integrated Gradients and DLBacktrace on <code>Qwen/Qwen3-0.6B</code> (float32), prompt "The Eiffel Tower is located in the city of", next token "Paris". LRP and Integrated Gradients explain that token's logit; DLBacktrace explains the same greedy token and reproduced the model's logits. Each row is divided by its largest absolute score.</figcaption>
</figure>

<figure markdown>
  ![Pixel maps from LRP, Integrated Gradients and DLBacktrace for a VGG16 prediction](assets/example-image.png)
  <figcaption>LRP (given the input range of the normalised image), Integrated Gradients and DLBacktrace on torchvision VGG16, target: the predicted class ("palace"). Each map's colour scale is clipped at the 99th percentile; DLBacktrace's channels are summed. Photo (cropped): danielbuechele, <a href="https://creativecommons.org/licenses/by/2.0/">CC BY 2.0</a>.</figcaption>
</figure>

Both figures are drawn on one GPU by [`docs/assets/make_figures.py`](https://github.com/Lexsi-Labs/InterpSuite/blob/main/docs/assets/make_figures.py).

## Quick start

One `ExplanationRun` contract works across text classifiers, vision CNNs, and causal language models:

```python
from interpsuite import ExplanationRun, LogitTarget, LRPMethod
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model     = AutoModelForSequenceClassification.from_pretrained(
                "textattack/bert-base-uncased-SST-2").eval()
tokenizer = AutoTokenizer.from_pretrained("textattack/bert-base-uncased-SST-2")
inputs    = tokenizer("This movie is great!", return_tensors="pt",
                      padding=True, truncation=True)

with torch.no_grad():
    pred_class = model(**inputs).logits.argmax(dim=-1).item()

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),
    method=LRPMethod(config={"return_layer_wise": True}),
    task_type="text-classification",
    seed=42,
)

results   = run.execute()
raw       = results["raw"]            # method-native output (immutable)
canonical = results["canonical"]      # standardized per-feature scores
usage     = results["resource_usage"] # duration, RAM, peak GPU VRAM
```

To run another method on the same inputs, change only `method=`, for example to `IntegratedGradients()` or `KernelSHAP()`; the code that reads the results stays the same. `DLBacktraceMethod(config={"dl_task": "text-classification"})` also fits here, but it needs a GPU and its target is recorded, not optimized.

## Eight methods, one interface

| Method | Backend | Layer-wise | Best for |
|---|---|:---:|---|
| **[LRP](methods/lrp.md)** | LXT (transformers) / Zennit (CNNs) | Yes | Signed relevance, layer- and neuron-level analysis |
| **[Integrated Gradients](methods/integrated-gradients.md)** | Pure PyTorch autograd | Yes | Architecture-agnostic path-integral attribution |
| **[DLBacktrace](methods/dlbacktrace.md)** | Lexsi Labs FX graph tracing (GPU) | Yes | Graph-aware relevance and output-channel pruning scores |
| **[Saliency](methods/saliency-gradient-input.md)** | Pure PyTorch autograd | No | Fast vanilla-gradient baseline |
| **[Gradient×Input](methods/saliency-gradient-input.md)** | Pure PyTorch autograd | No | Fast input-scaled gradient baseline |
| **[KernelSHAP](methods/kernel-shap.md)** | Forward passes only | No | Gradient-free Shapley values (independent reference) |
| **[Attention Weights](methods/attention-value-zeroing.md)** | Attention capture | No | Where the model attends during classification or generation |
| **[Value Zeroing](methods/attention-value-zeroing.md)** | Token occlusion | No | Leave-one-out effect of removing each token |

See [Supported Models](supported-models.md) for per-architecture coverage (including 2026 models on `transformers 5`) and [Methods Overview](methods/overview.md) for trade-offs.

## Cite

```bibtex
@software{interpsuite2026,
  title        = {{InterpSuite}: A Unified, Reproducible Framework for Post-hoc Interpretability},
  author       = {Seth, Pratinav and Eswar, Ananth and Avaiya, Utsav and
                  Reddy, RamReddy Nishanth and Singh, Neeraj Kumar and
                  Kakade, Omkar and Chitroda, Chintan and Sankarapu, Vinay Kumar},
  year         = {2026},
  note         = {Co-first authors: Pratinav Seth, Ananth Eswar, Utsav Avaiya and RamReddy Nishanth Reddy},
  organization = {Lexsi Labs},
  url          = {https://github.com/Lexsi-Labs/InterpSuite}
}
```

## License

InterpSuite is released under the MIT License ([LICENSE](https://github.com/Lexsi-Labs/InterpSuite/blob/main/LICENSE)). Default installation also installs [DLBacktrace](https://github.com/Lexsi-Labs/DLBacktrace) (Lexsi Labs Source Available License: noncommercial and research use without a separate license), [Zennit](https://github.com/chr5tphr/zennit) (LGPL-3.0-or-later), and [LXT](https://github.com/rachtibat/LRP-eXplains-Transformers) (BSD 3-Clause); see [Licenses](community/licences.md).

<div class="is-lexsi-footer" markdown>
<a href="https://www.lexsi.ai">
  <img class="is-lexsi-on-light" src="assets/lexsi-logo-dark.png" alt="Lexsi Labs" width="200">
  <img class="is-lexsi-on-dark" src="assets/lexsi_logo_white.png" alt="Lexsi Labs" width="200">
</a>
<p>Built by <a href="https://www.lexsi.ai">Lexsi Labs</a></p>
</div>
