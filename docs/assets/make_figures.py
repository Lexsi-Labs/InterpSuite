"""Draws the example figures in the README and the docs from real InterpSuite runs.

    python docs/assets/make_figures.py            # all three; or pass "image", "text" or "generation"

Writes docs/assets/example-image.png, example-tokens.png and example-dlbacktrace-generation.png. Needs a CUDA GPU
(dl-backtrace compiles a CUDA kernel when it is imported), the pinned install (torch 2.6.0, transformers 4.52.3,
dl-backtrace 0.1.13), matplotlib and scikit-learn (for the sample photo). The figures in the repository were made on
one L40S.

Image: torchvision VGG16 (ImageNet weights); LRP, Integrated Gradients and DLBacktrace; target = the predicted class
logit (DLBacktrace explains the predicted class). Each map is scaled by the 99th percentile of its absolute scores
and clipped there. The photo is scikit-learn's sample image china.jpg, by danielbuechele, CC BY 2.0
(https://www.flickr.com/photos/danielbuechele/6061409035/).
Text and generation: Qwen/Qwen3-0.6B in float32, next-token prediction. LRP and Integrated Gradients explain the
logit of the predicted token (MaxLogitTarget); DLBacktrace explains the same greedy token (GenerationTarget,
max_new_tokens=1), and its first-token check compares its forward pass with the model's. Scores are divided by the
largest absolute score of each method.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Bbox

from interpsuite import (DLBacktraceMethod, ExplanationRun, GenerationTarget, IntegratedGradients, LogitTarget,
                         LRPMethod, MaxLogitTarget)

OUT = os.path.dirname(os.path.abspath(__file__))
INK, ORANGE, BLUE, PAPER = "#0f1012", "#ff4f0f", "#3b6fd4", "#fbfaf8"
CMAP = LinearSegmentedColormap.from_list("interpsuite", [BLUE, "#ffffff", ORANGE])
NAMES = ["LRP", "Integrated Gradients", "DLBacktrace"]
DEVICE = "cuda"
LM = "Qwen/Qwen3-0.6B"
PROMPT = "The Eiffel Tower is located in the city of"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.facecolor": PAPER, "figure.facecolor": PAPER})


def run(model, inputs, target, task, method):
    out = ExplanationRun(model=model, inputs=inputs, target_spec=target, method=method, task_type=task,
                         seed=0).execute()
    return out["canonical"].values.detach().float().cpu().numpy(), out["raw"]


class LogitsOnly(torch.nn.Module):        # DLBacktrace traces forward(input_ids, attention_mask) -> logits
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids=None, attention_mask=None, **kw):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def lm_scores():
    """Next-token scores of the three methods on PROMPT: tokens, next token, {method: scores}, first-token check."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LM)
    model = AutoModelForCausalLM.from_pretrained(LM, torch_dtype=torch.float32).to(DEVICE).eval()
    enc = tok(PROMPT, return_tensors="pt")
    inputs = {"input_ids": enc["input_ids"].to(DEVICE), "attention_mask": enc["attention_mask"].to(DEVICE)}
    with torch.no_grad():
        pred = int(model(**inputs).logits[0, -1].argmax())
    out = {"LRP": run(model, inputs, MaxLogitTarget(), "generation", LRPMethod())[0],
           "Integrated Gradients": run(model, inputs, MaxLogitTarget(), "generation",
                                       IntegratedGradients(config={"n_steps": 256}))[0]}
    dlb = DLBacktraceMethod(config={"dl_task": "generation", "tokenizer": tok, "max_new_tokens": 1})
    out["DLBacktrace"], raw = run(LogitsOnly(model).eval(), inputs, GenerationTarget(), "generation", dlb)
    gen = raw.metadata["generated_ids"][0][enc["input_ids"].shape[1]:]
    assert int(gen[0]) == pred, (int(gen[0]), pred)   # all three explain the same token
    tokens = [tok.convert_tokens_to_string([t]) for t in tok.convert_ids_to_tokens(enc["input_ids"][0])]
    out = {k: np.asarray(v, dtype=float).reshape(-1)[: len(tokens)] for k, v in out.items()}
    for k, v in out.items():
        print(f"{k}: " + " ".join(f"{t!r}:{s:+.3g}" for t, s in zip(tokens, v)))
    return tokens, tok.decode([pred]), out, raw.metadata.get("first_token_check")


def tokens_row(ax, fig, label, tokens, s, fontsize=12):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.0, 0.5, label, ha="left", va="center", fontsize=fontsize, color=INK, fontweight="bold")
    x, r = 0.25, fig.canvas.get_renderer()
    for t, v in zip(tokens, s):
        box = ax.text(x, 0.5, t.strip(), ha="left", va="center", fontsize=fontsize, color=INK,
                      bbox=dict(boxstyle="round,pad=0.3", facecolor=CMAP(0.5 + 0.5 * float(v)), edgecolor="none"))
        x = ax.transAxes.inverted().transform(box.get_window_extent(r))[1, 0] + 0.013
    return x


def text_figure(lm):
    tokens, nxt, scores, check = lm
    fig, axes = plt.subplots(len(NAMES), 1, figsize=(9.6, 2.1))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.02, hspace=0.05)
    right = 0.0
    for ax, name in zip(axes, NAMES):
        s = scores[name]
        right = max(right, tokens_row(ax, fig, name, tokens, s / (np.abs(s).max() or 1.0)))
    fig.suptitle(f'Qwen3-0.6B, next token "{nxt.strip()}".  Orange: towards it.  Blue: against it.',
                 fontsize=10.5, color=INK, x=0.012, ha="left", y=0.98)
    w, h = fig.get_size_inches()                         # crop at the last token, not at the (invisible) axes
    fig.savefig(os.path.join(OUT, "example-tokens.png"), dpi=200,
                bbox_inches=Bbox([[0, 0], [w * (0.01 + 0.98 * right) + 0.1, h]]))
    plt.close(fig)
    print("text: next token", repr(nxt), "| first-token check", check)


def generation_figure(lm):
    tokens, nxt, scores, check = lm
    m = np.stack([scores[n] / (np.abs(scores[n]).max() or 1.0) for n in NAMES])
    fig, ax = plt.subplots(figsize=(9.6, 2.6))
    ax.imshow(m, cmap=CMAP, vmin=-1, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(m[i, j]) > 0.6 else INK)
    ax.set_yticks(range(len(NAMES)), NAMES, fontsize=11, color=INK)
    ax.set_xticks(range(len(tokens)), [t.strip() for t in tokens], fontsize=11, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f'Qwen3-0.6B, next token "{nxt.strip()}". Each row is divided by its largest absolute score.',
                 fontsize=10.5, color=INK, loc="left")
    fig.savefig(os.path.join(OUT, "example-dlbacktrace-generation.png"), dpi=200, bbox_inches="tight",
                pad_inches=0.12)
    plt.close(fig)
    print("generation: next token", repr(nxt), "| first-token check", check)


def image_figure():
    from PIL import Image
    from sklearn.datasets import load_sample_image
    from torchvision import models, transforms
    weights = models.VGG16_Weights.IMAGENET1K_V1

    class VGG(torch.nn.Module):            # the library passes inputs by keyword
        def __init__(self, m):
            super().__init__(); self.vgg = m

        def forward(self, pixel_values=None, **kw):
            return self.vgg(pixel_values)

    model = VGG(models.vgg16(weights=weights)).to(DEVICE).eval()
    photo = Image.fromarray(load_sample_image("china.jpg"))
    crop = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])(photo)
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    x = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean.tolist(), std.tolist())])(crop)
    inputs = {"pixel_values": x.unsqueeze(0).to(DEVICE)}
    # LRP's first-layer rule needs the range of the normalised image (VGG16 has no BatchNorm: no canonizer).
    rng = {k: ((v - mean) / std).view(1, 3, 1, 1).expand(1, 3, 224, 224).clone().to(DEVICE)
           for k, v in (("low", 0.0), ("high", 1.0))}
    with torch.no_grad():
        pred = int(model(**inputs)[0].argmax())
    name = weights.meta["categories"][pred]
    target = LogitTarget(class_idx=pred)
    maps = {"LRP": run(model, inputs, target, "image-classification", LRPMethod(config=rng))[0],
            "Integrated Gradients": run(model, inputs, target, "image-classification", IntegratedGradients())[0],
            "DLBacktrace": run(model, inputs, target, "image-classification",
                               DLBacktraceMethod(config={"dl_task": "image-classification"}))[0]}
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.0))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.01, wspace=0.03)
    axes[0].imshow(crop); axes[0].set_title(f'Input ("{name}")', fontsize=10.5, color=INK)
    gray = np.asarray(crop.convert("L"))
    for ax, label in zip(axes[1:], NAMES):
        s = maps[label]
        s = s.sum(0) if s.ndim == 3 else s                 # DLBacktrace keeps the channel axis
        print(f"image {label}: shape {maps[label].shape}, nonzero {np.count_nonzero(s)}, "
              f"abs99 {np.percentile(np.abs(s), 99):.3g}")
        s = np.clip(s / (np.percentile(np.abs(s), 99) or 1.0), -1, 1)
        ax.imshow(gray, cmap="gray", alpha=0.35)
        ax.imshow(s, cmap=CMAP, vmin=-1, vmax=1, alpha=0.8)
        ax.set_title(label, fontsize=10.5, color=INK)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.savefig(os.path.join(OUT, "example-image.png"), dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("image: predicted", name)


if __name__ == "__main__":
    torch.manual_seed(0)
    which = sys.argv[1:] or ["image", "text", "generation"]
    if "image" in which:
        image_figure()
    if "text" in which or "generation" in which:
        lm = lm_scores()
        if "text" in which:
            text_figure(lm)
        if "generation" in which:
            generation_figure(lm)
