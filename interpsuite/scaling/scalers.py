"""
Scalers for neuron/layer importance score dictionaries.

Operates on dicts of the form Dict[layer_name, Tensor] — the output shape of
RawOutput.get_neuron_scores() in interpsuite.core.output. Every scaler preserves
dict keys and tensor devices/dtypes; only values are rescaled.

Three scaling modes:
    - per_layer: normalize each layer's tensor independently
    - per_neuron: normalize each neuron position across layers (requires equal layer widths)
    - global: normalize across the concatenation of every layer's values
"""

from typing import Dict, Literal
import torch

ScaleFn = Literal["minmax", "zscore", "absolute", "signed_log", "percentile"]
ScaleMode = Literal["per_layer", "per_neuron", "global"]


def _as_float(t: torch.Tensor) -> torch.Tensor:
    """Promote to float32 for scaling arithmetic if tensor is integer or bf16."""
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.float()
    if not t.is_floating_point():
        return t.float()
    return t


def _concat_all(scores: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Concatenate all layer tensors into a 1D tensor on the first tensor's device."""
    tensors = [_as_float(v).flatten() for v in scores.values()]
    return torch.cat(tensors, dim=0)


def minmax(
    scores: Dict[str, torch.Tensor],
    mode: ScaleMode = "per_layer",
    *,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Rescale each value to [0, 1] using min-max normalization."""
    if mode == "per_layer":
        out: Dict[str, torch.Tensor] = {}
        for name, tensor in scores.items():
            t = _as_float(tensor)
            lo = t.min()
            hi = t.max()
            rng = (hi - lo).clamp_min(eps)
            out[name] = (t - lo) / rng
        return out

    if mode == "global":
        flat = _concat_all(scores)
        lo = flat.min()
        hi = flat.max()
        rng = (hi - lo).clamp_min(eps)
        return {name: (_as_float(t) - lo) / rng for name, t in scores.items()}

    if mode == "per_neuron":
        # Requires equal-width tensors across layers. Stack as [n_layers, neurons].
        names = list(scores.keys())
        first = _as_float(scores[names[0]])
        if first.dim() != 1:
            raise ValueError(
                "per_neuron mode requires 1-D neuron tensors; got shape "
                f"{tuple(first.shape)} for layer '{names[0]}'."
            )
        width = first.shape[0]
        for name in names[1:]:
            if scores[name].shape[0] != width:
                raise ValueError(
                    "per_neuron mode requires all layers to have equal neuron width; "
                    f"layer '{names[0]}' has width {width} but '{name}' has "
                    f"{scores[name].shape[0]}."
                )
        stacked = torch.stack([_as_float(scores[n]) for n in names], dim=0)  # [L, N]
        lo = stacked.min(dim=0, keepdim=True).values
        hi = stacked.max(dim=0, keepdim=True).values
        rng = (hi - lo).clamp_min(eps)
        normed = (stacked - lo) / rng
        return {name: normed[i] for i, name in enumerate(names)}

    raise ValueError(f"Unknown scaling mode: {mode!r}. Use per_layer/per_neuron/global.")


def zscore(
    scores: Dict[str, torch.Tensor],
    mode: ScaleMode = "per_layer",
    *,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Standardize each value to zero-mean / unit-std."""
    if mode == "per_layer":
        out: Dict[str, torch.Tensor] = {}
        for name, tensor in scores.items():
            t = _as_float(tensor)
            mu = t.mean()
            sd = t.std(unbiased=False).clamp_min(eps)
            out[name] = (t - mu) / sd
        return out

    if mode == "global":
        flat = _concat_all(scores)
        mu = flat.mean()
        sd = flat.std(unbiased=False).clamp_min(eps)
        return {name: (_as_float(t) - mu) / sd for name, t in scores.items()}

    if mode == "per_neuron":
        names = list(scores.keys())
        first = _as_float(scores[names[0]])
        if first.dim() != 1:
            raise ValueError(
                "per_neuron mode requires 1-D neuron tensors; got shape "
                f"{tuple(first.shape)} for layer '{names[0]}'."
            )
        width = first.shape[0]
        for name in names[1:]:
            if scores[name].shape[0] != width:
                raise ValueError(
                    "per_neuron mode requires equal neuron width across layers."
                )
        stacked = torch.stack([_as_float(scores[n]) for n in names], dim=0)
        mu = stacked.mean(dim=0, keepdim=True)
        sd = stacked.std(dim=0, keepdim=True, unbiased=False).clamp_min(eps)
        normed = (stacked - mu) / sd
        return {name: normed[i] for i, name in enumerate(names)}

    raise ValueError(f"Unknown scaling mode: {mode!r}. Use per_layer/per_neuron/global.")


def absolute(scores: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Take the absolute value of every entry. Sign-invariant."""
    return {name: _as_float(t).abs() for name, t in scores.items()}


def signed_log(
    scores: Dict[str, torch.Tensor], *, eps: float = 1e-12
) -> Dict[str, torch.Tensor]:
    """
    Signed log transform: sign(x) * log1p(|x|).

    Preserves sign while compressing magnitude — useful when attribution values
    have very heavy tails (common with LRP on deep networks).
    """
    out: Dict[str, torch.Tensor] = {}
    for name, tensor in scores.items():
        t = _as_float(tensor)
        out[name] = torch.sign(t) * torch.log1p(t.abs() + eps)
    return out


def percentile(
    scores: Dict[str, torch.Tensor],
    p: float = 99.0,
    mode: ScaleMode = "per_layer",
) -> Dict[str, torch.Tensor]:
    """
    Clip values at the p-th percentile (by absolute value), then min-max to [0, 1].

    Robust to extreme outliers. 'p' is in the range (0, 100].
    """
    if not (0.0 < p <= 100.0):
        raise ValueError(f"percentile p must be in (0, 100], got {p}")
    q = p / 100.0

    def _clip_tensor(t: torch.Tensor, q_val: torch.Tensor) -> torch.Tensor:
        # Clip |t| at q_val, preserve sign, then min-max rescale
        clipped = torch.sign(t) * torch.minimum(t.abs(), q_val)
        lo = clipped.min()
        hi = clipped.max()
        rng = (hi - lo).clamp_min(1e-12)
        return (clipped - lo) / rng

    if mode == "per_layer":
        out: Dict[str, torch.Tensor] = {}
        for name, tensor in scores.items():
            t = _as_float(tensor)
            abs_t = t.abs().flatten()
            # torch.quantile requires float input and may OOM on huge tensors; flat is fine
            q_val = torch.quantile(abs_t, q)
            out[name] = _clip_tensor(t, q_val)
        return out

    if mode == "global":
        flat_abs = _concat_all(scores).abs()
        q_val = torch.quantile(flat_abs, q)
        return {name: _clip_tensor(_as_float(t), q_val) for name, t in scores.items()}

    if mode == "per_neuron":
        names = list(scores.keys())
        first = _as_float(scores[names[0]])
        if first.dim() != 1:
            raise ValueError("per_neuron mode requires 1-D neuron tensors.")
        stacked = torch.stack([_as_float(scores[n]) for n in names], dim=0)
        abs_stack = stacked.abs()
        q_val = torch.quantile(abs_stack, q, dim=0, keepdim=True)
        clipped = torch.sign(stacked) * torch.minimum(stacked.abs(), q_val)
        lo = clipped.min(dim=0, keepdim=True).values
        hi = clipped.max(dim=0, keepdim=True).values
        rng = (hi - lo).clamp_min(1e-12)
        normed = (clipped - lo) / rng
        return {name: normed[i] for i, name in enumerate(names)}

    raise ValueError(f"Unknown scaling mode: {mode!r}.")


_VALID_FNS = ("minmax", "zscore", "absolute", "signed_log", "percentile")


def scale(
    neuron_scores: Dict[str, torch.Tensor],
    fn: ScaleFn = "minmax",
    mode: ScaleMode = "per_layer",
    *,
    eps: float = 1e-12,
    percentile_clip: float = 99.0,
) -> Dict[str, torch.Tensor]:
    """
    Dispatch entry point.

    Args:
        neuron_scores: Dict[layer_name, Tensor] — typically the output of
            RawOutput.get_neuron_scores().
        fn: Which scaler to apply.
        mode: Scope of normalization (per_layer / per_neuron / global).
            Ignored by `absolute` and `signed_log`.
        eps: Numerical stability floor for zero-range denominators.
        percentile_clip: Percentile threshold when fn='percentile' (in 0..100].

    Returns:
        Dict[layer_name, Tensor] with the same keys as the input.
    """
    if fn not in _VALID_FNS:
        raise ValueError(f"Unknown scaling fn {fn!r}. Valid: {_VALID_FNS}")
    if not neuron_scores:
        return {}
    if fn == "minmax":
        return minmax(neuron_scores, mode=mode, eps=eps)
    if fn == "zscore":
        return zscore(neuron_scores, mode=mode, eps=eps)
    if fn == "absolute":
        return absolute(neuron_scores)
    if fn == "signed_log":
        return signed_log(neuron_scores, eps=eps)
    if fn == "percentile":
        return percentile(neuron_scores, p=percentile_clip, mode=mode)
    raise ValueError(f"Unknown scaling fn {fn!r}")  # unreachable
