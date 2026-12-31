"""
Perturbation-based attribution: KernelSHAP (Lundberg & Lee, NeurIPS 2017).

No gradients and no model rewiring: the model is only ever run forward on copies of the input with some features
removed. Each feature's score is its Shapley value: its average contribution to the target over every order in
which the features could be added. KernelSHAP estimates these values with a weighted linear regression over
"coalitions" (subsets of features that are kept), using the Shapley kernel as weights. When every coalition fits in
the sample budget it evaluates them all, and the result is the exact Shapley value.

Features:
  text    one feature per token; a removed token is replaced (pad + attention mask 0 by default).
  images  one feature per image segment: a grid of square patches by default (16 x 16 pixels, the ViT patch size),
          or segments you supply (e.g. superpixels). A removed segment is filled in (0 in the model's input space by
          default, i.e. the normalisation mean colour; or a blurred copy, or the image mean).

Because it never looks inside the model, it is unaffected by how gradients flow (activation, multiplication,
normalisation) and by any patching of the model's code: a useful independent reference for the other methods.
The price is speed: one forward pass per coalition (2*M + 2048 by default for M features, batched).
"""
import inspect
import itertools
import math
import numbers
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from interpsuite.core.methods.base import AttributionMethod, MethodRegistry
from interpsuite.core.output import RawOutput
from interpsuite.core.target import GenerationTarget, LogProbTarget, MaxLogitTarget

ABSENT_MODES = ("remove", "mask")
IMAGE_FILLS = ("zero", "blur", "mean")


def frozen_scalar_target(target_spec, logits0: torch.Tensor, method_name: str = "KernelSHAP"):
    """The target as a function of (logits, row) for perturbation methods.

    Argmax-type targets (MaxLogitTarget, LogProbTarget without token_id) are frozen to the unperturbed prediction
    (logits0), so every perturbed input is scored on the same token (or class, for classifier logits of shape
    (B, classes)). Returns (fn, extra_metadata).
    """
    if isinstance(target_spec, GenerationTarget):
        raise ValueError(f"{method_name} needs a scalar target; GenerationTarget has none (use MaxLogitTarget, "
                         "LogitTarget or LogProbTarget).")
    if isinstance(target_spec, MaxLogitTarget):
        if logits0.ndim == 2:                                # classifier output: freeze the predicted class
            cls = int(torch.argmax(logits0[0]).item())
            return (lambda lg, b: lg[b, cls]), {"frozen_class_idx": cls}
        tok = int(torch.argmax(logits0[0, -1, :]).item())
        return (lambda lg, b: lg[b, -1, tok]), {"frozen_token_id": tok}
    if isinstance(target_spec, LogProbTarget) and target_spec.token_id is None:
        tok = int(torch.argmax(logits0[0, target_spec.position, :]).item())
        frozen = LogProbTarget(position=target_spec.position, token_id=tok)
        return (lambda lg, b: frozen.compute_scalar(lg, {"batch_idx": b})), {"frozen_token_id": tok}
    return (lambda lg, b: target_spec.compute_scalar(lg, {"batch_idx": b})), {}


def _rows_to_floats(scalar, lg: torch.Tensor, n: int) -> List[float]:
    """scalar(lg, r) for r < n, copied to the CPU once per batch (not once per row, which syncs the GPU each time)."""
    vals = [torch.as_tensor(scalar(lg, r), device=lg.device).reshape(()).float() for r in range(n)]
    return torch.stack(vals).cpu().tolist()


def shapley_kernel_weight(M: int, s: int) -> float:
    """Shapley-kernel weight of one coalition of size s out of M features (0 < s < M)."""
    return (M - 1) / (math.comb(M, s) * s * (M - s))


def solve_kernel_shap(Z: np.ndarray, y: np.ndarray, w: np.ndarray, delta: float) -> np.ndarray:
    """
    Weighted least squares  min sum_i w_i (y_i - Z_i . phi)^2  subject to  sum(phi) = delta.

    Z: (n, M) 0/1 coalition matrix; y: (n,) target(coalition) - target(no features); delta: target(all) - target(none).
    Solved through the KKT system, so the efficiency property (scores add up to delta) holds exactly.
    """
    M = Z.shape[1]
    if M == 1:
        return np.array([delta], dtype=np.float64)
    X = Z.astype(np.float64)
    w = w / w.sum()
    A = X.T @ (w[:, None] * X)
    b = X.T @ (w * y)
    kkt = np.zeros((M + 1, M + 1))
    kkt[:M, :M] = A
    kkt[:M, M] = 1.0
    kkt[M, :M] = 1.0
    rhs = np.concatenate([b, [delta]])
    sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
    return sol[:M]


def grid_segments(H: int, W: int, patch_h: int, patch_w: int) -> torch.Tensor:
    """(H, W) map of patch ids for a grid of patch_h x patch_w patches, row by row. Edge patches may be smaller."""
    rows = torch.arange(H) // patch_h
    cols = torch.arange(W) // patch_w
    n_cols = (W + patch_w - 1) // patch_w
    return rows[:, None] * n_cols + cols[None, :]


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a (B, C, H, W) tensor (edge pixels repeated at the border). Returns float32."""
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    C = x.shape[1]
    y = F.pad(x.float(), (r, r, 0, 0), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    y = F.pad(y, (0, 0, r, r), mode="replicate")
    return F.conv2d(y, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


def _is_number(v) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


@MethodRegistry.register("KernelSHAP")
class KernelSHAP(AttributionMethod):
    """
    KernelSHAP over input tokens (text classification and generation) or image segments (image classification).

    config:
        n_samples:  "auto" (default: 2*M + 2048, as in the shap library) or an int. If all 2**M - 2 coalitions fit
                    in the budget, they are all evaluated and the scores are the exact Shapley values; otherwise
                    coalitions are sampled from the Shapley kernel, each with its complement (paired sampling).
        batch_size: coalitions per forward pass (default 32).
        seed:       sampling seed. Default: the run's seed (ExplanationRun(seed=...) sets torch's seed, and KernelSHAP
                    reads it with torch.initial_seed()), so a seed-stability check sees different samples per seed.
                    The seed used is in metadata["sampling_seed"] (None when every coalition was evaluated).
      text only:
        absent:     how a token is removed. "remove" (default): pad id + attention_mask 0, the same removal the
                    library's deletion/insertion metrics use. "mask": the tokenizer's mask token (or unk), attention
                    kept. An int: that token id, attention kept.
        keep_special_tokens: True (default). Special tokens ([CLS], [SEP], BOS, chat markers...) are always kept
                    and get score 0. Padding positions (attention_mask 0) are never features.
      images only:
        patch_size: grid patch size in pixels, an int or (height, width) (default 16: 196 patches on a 224 x 224
                    image, the same patches ViT-B/16 sees). Ignored when segments are given.
        segments:   optional (H, W) integer map, one id per segment (e.g. superpixels); pixels with a negative id
                    are never removed and get score 0. Can also be passed per call: explain(..., segments=...).
        image_fill: what a removed segment is filled with. "zero" (default): 0 in the model's input space, which
                    after a standard image processor is the normalisation mean colour; the same fill the library's
                    image deletion/insertion metrics use. "blur": a Gaussian-blurred copy of the image (blur_sigma,
                    default 8 pixels). "mean": the image's own mean colour. A number: that constant value.

    Output:
      text    (1, T): one signed score per token. Positive = the token raises the target.
      images  (1, H, W): each pixel gets its segment's Shapley value divided by the segment's pixel count, so the
              map adds up the same way; the per-segment values are in metadata["segment_values"].
    The scores add up to target(everything) - target(all features removed) (metadata "base_value", "full_value").
    Targets that pick the argmax (MaxLogitTarget, LogProbTarget without token_id) are frozen to the token or class
    predicted for the unperturbed input, so every coalition is scored on the same output.
    """
    requires_target_spec = True
    requires_gradients = False

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name="KernelSHAP", config=config)
        cfg = self.config
        n = cfg.get("n_samples", "auto")
        if not (n == "auto" or (isinstance(n, int) and not isinstance(n, bool) and n >= 2)):
            raise ValueError(f"KernelSHAP n_samples must be 'auto' or an int >= 2; got {n!r}")
        absent = cfg.get("absent", "remove")
        if not (absent in ABSENT_MODES or (isinstance(absent, int) and not isinstance(absent, bool))):
            raise ValueError(f"KernelSHAP absent must be one of {ABSENT_MODES} or a token id; got {absent!r}")
        bs = cfg.get("batch_size", 32)
        if not (isinstance(bs, int) and not isinstance(bs, bool) and bs >= 1):
            raise ValueError(f"KernelSHAP batch_size must be a positive int; got {bs!r}")
        self._patch_hw()                                       # validates patch_size
        fill = cfg.get("image_fill", "zero")
        if not (fill in IMAGE_FILLS or _is_number(fill)):
            raise ValueError(f"KernelSHAP image_fill must be one of {IMAGE_FILLS} or a number; got {fill!r}")
        sigma = cfg.get("blur_sigma", 8.0)
        if not (_is_number(sigma) and sigma > 0):
            raise ValueError(f"KernelSHAP blur_sigma must be a positive number; got {sigma!r}")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _scalar_fn(target_spec, logits0: torch.Tensor):
        """Target as a function of (logits, row), with argmax-type targets frozen to the unperturbed prediction."""
        return frozen_scalar_target(target_spec, logits0, "KernelSHAP")

    def _patch_hw(self):
        p = self.config.get("patch_size", 16)
        if isinstance(p, int) and not isinstance(p, bool) and p >= 1:
            return p, p
        if (isinstance(p, (tuple, list)) and len(p) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in p)):
            return int(p[0]), int(p[1])
        raise ValueError(f"KernelSHAP patch_size must be a positive int or (height, width); got {p!r}")

    def _absent_token(self, tokenizer, vocab_size: Optional[int]):
        absent = self.config.get("absent", "remove")
        if absent == "remove":
            pad = None if tokenizer is None else getattr(tokenizer, "pad_token_id", None)
            pad = 0 if pad is None else int(pad)          # same choice as FaithfulnessMetrics.deletion_curve
            return pad, True, f"remove (token id {pad}, attention_mask 0)"
        if absent == "mask":
            tid = None
            if tokenizer is not None:
                tid = getattr(tokenizer, "mask_token_id", None)
                if tid is None:
                    tid = getattr(tokenizer, "unk_token_id", None)
            if tid is None:
                raise ValueError("KernelSHAP absent='mask' needs a tokenizer with a mask or unk token; "
                                 "use absent='remove' or an explicit token id.")
            return int(tid), False, f"mask (token id {int(tid)}, attention kept)"
        if vocab_size is not None and not (0 <= absent < vocab_size):
            raise ValueError(f"KernelSHAP absent token id {absent} is outside the vocabulary (size {vocab_size}).")
        return int(absent), False, f"token id {int(absent)} (attention kept)"

    def _sampling_seed(self) -> int:
        """config["seed"] if given, else the seed the run set (torch.initial_seed(); see set_seed)."""
        seed = self.config.get("seed")
        return int(torch.initial_seed()) if seed is None else int(seed)

    def _coalitions(self, M: int):
        """Coalition matrix (n, M) and regression weights: all coalitions if they fit, else paired kernel samples."""
        n = self.config.get("n_samples", "auto")
        budget = 2 * M + 2048 if n == "auto" else int(n)
        if M <= 30 and 2 ** M - 2 <= budget:
            rows, weights = [], []
            for s in range(1, M):
                wt = shapley_kernel_weight(M, s)
                for idx in itertools.combinations(range(M), s):
                    z = np.zeros(M, dtype=bool)
                    z[list(idx)] = True
                    rows.append(z)
                    weights.append(wt)
            return np.array(rows).reshape(-1, M), np.array(weights), True
        rng = np.random.default_rng(self._sampling_seed())
        sizes = np.arange(1, M)
        p = (M - 1) / (sizes * (M - sizes))
        p = p / p.sum()
        half = (budget + 1) // 2
        Z = np.zeros((2 * half, M), dtype=bool)
        for i, s in enumerate(rng.choice(sizes, size=half, p=p)):
            Z[2 * i, rng.choice(M, size=s, replace=False)] = True
            Z[2 * i + 1] = ~Z[2 * i]                       # its complement (paired sampling)
        return Z, np.ones(len(Z)), False

    def _estimate(self, evaluate, M: int, what: str):
        """Evaluate the coalitions with evaluate(Z) -> targets and solve for the Shapley values."""
        ends = evaluate(np.array([[True] * M, [False] * M], dtype=bool).reshape(2, M))
        full_value, base_value = float(ends[0]), float(ends[1])
        if M >= 2:
            Z, weights, exact = self._coalitions(M)
            fz = evaluate(Z)
        else:
            Z, weights, exact, fz = np.zeros((0, M), dtype=bool), np.zeros(0), True, np.zeros(0)
        if not (np.all(np.isfinite(fz)) and np.isfinite(full_value) and np.isfinite(base_value)):
            raise RuntimeError(f"KernelSHAP: the model returned a non-finite target for some coalition "
                               f"(e.g. every {what} removed). Try another removal setting.")
        delta = full_value - base_value
        phi = solve_kernel_shap(Z, fz - base_value, weights, delta) if M else np.zeros(0)
        return {"phi": phi, "full_value": full_value, "base_value": base_value, "exact": bool(exact),
                "n_coalitions": int(len(Z)) + 2, "sampling_seed": None if exact else self._sampling_seed(),
                "efficiency_gap": float(abs(phi.sum() - delta)) if M else 0.0}

    # ------------------------------------------------------------------ main
    def explain(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec, **kwargs) -> RawOutput:
        has_ids, has_pix = "input_ids" in inputs, "pixel_values" in inputs
        if has_ids and has_pix:
            raise NotImplementedError("KernelSHAP does not support inputs with both input_ids and pixel_values "
                                      "(multimodal) yet.")
        if has_pix:
            return self._explain_image(model, inputs, target_spec, **kwargs)
        if not has_ids:
            raise ValueError("KernelSHAP needs input_ids (text) or pixel_values (images).")
        return self._explain_text(model, inputs, target_spec, **kwargs)

    def _explain_text(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec, **kwargs) -> RawOutput:
        tokenizer = kwargs.get("tokenizer")
        device = next(model.parameters()).device
        ids = inputs["input_ids"].to(device)
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError(f"KernelSHAP explains one input at a time; got input_ids of shape {tuple(ids.shape)}")
        attn = inputs.get("attention_mask")
        attn = torch.ones_like(ids) if attn is None else attn.to(device)
        others = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
                  if k not in ("input_ids", "attention_mask")}
        T = ids.shape[1]

        special = set()
        if self.config.get("keep_special_tokens", True) and tokenizer is not None:
            special = set(int(t) for t in (getattr(tokenizer, "all_special_ids", None) or []))
        feats = [t for t in range(T) if int(attn[0, t]) != 0 and int(ids[0, t]) not in special]
        fixed = [t for t in range(T) if t not in feats]
        M = len(feats)

        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        vocab = getattr(emb, "num_embeddings", None) if emb is not None else None
        absent_id, hide, absent_desc = self._absent_token(tokenizer, vocab)

        use_cache = "use_cache" in inspect.signature(model.forward).parameters
        was_training = model.training
        model.eval()
        try:
            def forward(batch_ids, batch_attn):
                kw = {"input_ids": batch_ids, "attention_mask": batch_attn}
                for k, v in others.items():
                    kw[k] = v.expand(batch_ids.shape[0], *v.shape[1:]) if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == 1 else v
                if use_cache:
                    kw["use_cache"] = False
                out = model(**kw)
                return out.logits if hasattr(out, "logits") else out

            with torch.no_grad():
                logits0 = forward(ids, attn)
                scalar, frozen = self._scalar_fn(target_spec, logits0)
                feat_idx = torch.tensor(feats, device=device, dtype=torch.long)

                def evaluate(Z: np.ndarray) -> np.ndarray:
                    out = []
                    bs = self.config.get("batch_size", 32)
                    for start in range(0, len(Z), bs):
                        chunk = torch.as_tensor(Z[start:start + bs], device=device)
                        n = chunk.shape[0]
                        b_ids = ids.repeat(n, 1)
                        b_attn = attn.repeat(n, 1)
                        if M:
                            absent = ~chunk                                    # (n, M) True = removed
                            cols = b_ids[:, feat_idx]
                            b_ids[:, feat_idx] = torch.where(absent, torch.full_like(cols, absent_id), cols)
                            if hide:
                                a = b_attn[:, feat_idx]
                                b_attn[:, feat_idx] = torch.where(absent, torch.zeros_like(a), a)
                        lg = forward(b_ids, b_attn)
                        out.extend(_rows_to_floats(scalar, lg, n))
                    return np.array(out, dtype=np.float64)

                est = self._estimate(evaluate, M, "token")
        finally:
            model.train(was_training)

        phi = est["phi"]
        values = torch.zeros(1, T, dtype=torch.float32)
        if M:
            values[0, feats] = torch.tensor(phi, dtype=torch.float32)
        metadata = {
            "interpretation_note": "Shapley value of each token for the target (signed); the scores add up to "
                                   "full_value - base_value. Fixed positions (special tokens, padding) get 0.",
            "absent": absent_desc,
            "n_features": M,
            "n_coalitions": est["n_coalitions"],
            "exact": est["exact"],
            "sampling_seed": est["sampling_seed"],
            "base_value": est["base_value"],
            "full_value": est["full_value"],
            "efficiency_gap": est["efficiency_gap"],
            "fixed_positions": fixed,
            **frozen,
        }
        return RawOutput(values=values, method_name=self.name, target_scalar_value=est["full_value"],
                         metadata=metadata)

    def _explain_image(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec, **kwargs) -> RawOutput:
        device = next(model.parameters()).device
        pv = inputs["pixel_values"]
        if not isinstance(pv, torch.Tensor) or pv.ndim != 4 or pv.shape[0] != 1:
            shape = tuple(pv.shape) if isinstance(pv, torch.Tensor) else type(pv).__name__
            raise ValueError(f"KernelSHAP explains one image at a time; expected pixel_values of shape "
                             f"(1, C, H, W), got {shape}")
        pv = pv.to(device)
        others = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
                  if k != "pixel_values"}
        _, C, H, W = pv.shape

        # segments: one id per pixel; negative = never removed
        seg = kwargs.get("segments")
        if seg is None:
            seg = self.config.get("segments")
        if seg is None:
            ph, pw = self._patch_hw()
            seg = grid_segments(H, W, ph, pw)
            seg_desc = f"grid of {ph}x{pw}-pixel patches"
        else:
            seg = torch.as_tensor(seg)
            if tuple(seg.shape) != (H, W) or seg.is_floating_point() or seg.dtype == torch.bool:
                raise ValueError(f"KernelSHAP segments must be an integer map of shape ({H}, {W}); "
                                 f"got {seg.dtype} of shape {tuple(seg.shape)}")
            seg_desc = "custom segments"
        seg = seg.long().cpu()
        labels = torch.unique(seg[seg >= 0])                       # sorted
        M = int(labels.numel())
        if M:
            idx = torch.where(seg >= 0, torch.searchsorted(labels, seg.contiguous()), torch.full_like(seg, -1))
        else:
            idx = torch.full_like(seg, -1)
        sizes = torch.bincount(idx[idx >= 0], minlength=M).double()

        fill_cfg = self.config.get("image_fill", "zero")
        if fill_cfg == "zero":
            fill = torch.zeros_like(pv)
            fill_desc = "zero (0 in the model's input space)"
        elif fill_cfg == "mean":
            fill = pv.mean(dim=(2, 3), keepdim=True).expand_as(pv)
            fill_desc = "mean (the image's mean colour)"
        elif fill_cfg == "blur":
            sigma = float(self.config.get("blur_sigma", 8.0))
            fill = gaussian_blur(pv, sigma).to(pv.dtype)
            fill_desc = f"blur (Gaussian, sigma {sigma:g} pixels)"
        else:
            fill = torch.full_like(pv, float(fill_cfg))
            fill_desc = f"constant {float(fill_cfg):g}"

        idx_dev = idx.to(device)
        gather = idx_dev.clamp(min=0)
        fixed_pix = idx_dev < 0

        was_training = model.training
        model.eval()
        try:
            def forward(x):
                if others:
                    kw = {k: v.expand(x.shape[0], *v.shape[1:]) if isinstance(v, torch.Tensor) and v.ndim >= 1
                          and v.shape[0] == 1 else v for k, v in others.items()}
                    out = model(pixel_values=x, **kw)
                else:
                    out = model(x)
                return out.logits if hasattr(out, "logits") else out

            with torch.no_grad():
                logits0 = forward(pv)
                scalar, frozen = self._scalar_fn(target_spec, logits0)

                def evaluate(Z: np.ndarray) -> np.ndarray:
                    out = []
                    bs = self.config.get("batch_size", 32)
                    for start in range(0, len(Z), bs):
                        chunk = torch.as_tensor(Z[start:start + bs], device=device)        # (n, M) True = kept
                        n = chunk.shape[0]
                        if M:
                            keep = chunk[:, gather] | fixed_pix                           # (n, H, W)
                        else:
                            keep = torch.ones(n, H, W, dtype=torch.bool, device=device)
                        x = torch.where(keep[:, None], pv, fill)                           # (n, C, H, W)
                        lg = forward(x)
                        out.extend(_rows_to_floats(scalar, lg, n))
                    return np.array(out, dtype=np.float64)

                est = self._estimate(evaluate, M, "segment")
        finally:
            model.train(was_training)

        phi = est["phi"]
        pix = torch.zeros(H, W, dtype=torch.float64)
        if M:
            density = torch.as_tensor(phi, dtype=torch.float64) / sizes
            pix = torch.where(idx >= 0, density[idx.clamp(min=0)], pix)
        metadata = {
            "interpretation_note": "Shapley value of each image segment for the target (signed), spread evenly "
                                   "over the segment's pixels; the map adds up to full_value - base_value. "
                                   "Per-segment values are in segment_values.",
            "segments": seg_desc,
            "image_fill": fill_desc,
            "n_features": M,
            "segment_values": [float(v) for v in phi],
            "segment_sizes": [int(v) for v in sizes.tolist()],
            "n_coalitions": est["n_coalitions"],
            "exact": est["exact"],
            "sampling_seed": est["sampling_seed"],
            "base_value": est["base_value"],
            "full_value": est["full_value"],
            "efficiency_gap": est["efficiency_gap"],
            **frozen,
        }
        return RawOutput(values=pix.float().unsqueeze(0), method_name=self.name,
                         target_scalar_value=est["full_value"], metadata=metadata)
