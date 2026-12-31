"""
Reducers / filters for neuron importance dictionaries.

Each function takes and returns a Dict[layer_name, Tensor] so they chain with
interpsuite.scaling.scalers.scale() and can be consumed by MultiMethodBundle.

Convention: these functions *mask* or *rank* — they do not change dict keys or
tensor shapes. Non-selected entries are zeroed; ranks are returned as int64 tensors
in a companion function.
"""

from typing import Dict, Literal
import torch

SelectBy = Literal["absolute", "signed"]


def _magnitude(t: torch.Tensor, by: SelectBy) -> torch.Tensor:
    """Return the magnitude tensor used for selection."""
    if by == "absolute":
        return t.abs()
    if by == "signed":
        return t
    raise ValueError(f"Unknown selector by={by!r}. Use 'absolute' or 'signed'.")


def _as_float(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.float()
    return t


def topk(
    scores: Dict[str, torch.Tensor],
    k: int,
    *,
    by: SelectBy = "absolute",
    per_layer: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Keep only the top-k neurons per layer (or globally); zero out the rest.

    Args:
        scores: Dict[layer_name, Tensor].
        k: Number of neurons to keep. If per_layer=False, k is the *global* total.
        by: Rank by absolute value or signed value.
        per_layer: If True, keep top-k within each layer. If False, keep top-k
            across every layer concatenated (layers with no survivors still
            appear in the output with all-zero tensors).

    Returns:
        Dict[layer_name, Tensor] — same shapes; non-selected entries are 0.
    """
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    if not scores:
        return {}

    if per_layer:
        out: Dict[str, torch.Tensor] = {}
        for name, tensor in scores.items():
            t = _as_float(tensor)
            mag = _magnitude(t, by).flatten()
            keep = min(k, mag.numel())
            if keep == 0:
                out[name] = torch.zeros_like(t)
                continue
            _, idx = torch.topk(mag, keep, largest=True)
            mask = torch.zeros_like(mag, dtype=torch.bool)
            mask[idx] = True
            out[name] = torch.where(
                mask.view_as(t), t, torch.zeros_like(t)
            )
        return out

    # Global top-k
    names = list(scores.keys())
    shapes = [scores[n].shape for n in names]
    sizes = [scores[n].numel() for n in names]
    flats = [_magnitude(_as_float(scores[n]), by).flatten() for n in names]
    all_mag = torch.cat(flats, dim=0)
    keep = min(k, all_mag.numel())
    if keep == 0:
        return {n: torch.zeros_like(_as_float(scores[n])) for n in names}
    _, global_idx = torch.topk(all_mag, keep, largest=True)
    mask_flat = torch.zeros_like(all_mag, dtype=torch.bool)
    mask_flat[global_idx] = True

    out = {}
    offset = 0
    for name, sz, shp in zip(names, sizes, shapes):
        sub_mask = mask_flat[offset : offset + sz].view(shp)
        t = _as_float(scores[name])
        out[name] = torch.where(sub_mask, t, torch.zeros_like(t))
        offset += sz
    return out


def threshold(
    scores: Dict[str, torch.Tensor],
    value: float,
    *,
    by: SelectBy = "absolute",
) -> Dict[str, torch.Tensor]:
    """
    Keep only neurons whose score (abs or signed) exceeds `value`; zero the rest.
    """
    out: Dict[str, torch.Tensor] = {}
    for name, tensor in scores.items():
        t = _as_float(tensor)
        mag = _magnitude(t, by)
        mask = mag > value
        out[name] = torch.where(mask, t, torch.zeros_like(t))
    return out


def percentile_filter(
    scores: Dict[str, torch.Tensor],
    p: float,
    *,
    by: SelectBy = "absolute",
    per_layer: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Keep only neurons above the p-th percentile; zero the rest.

    Args:
        p: Percentile cutoff in [0, 100). 90 → keep top 10%.
    """
    if not (0.0 <= p < 100.0):
        raise ValueError(f"percentile p must be in [0, 100), got {p}")
    q = p / 100.0

    if per_layer:
        out: Dict[str, torch.Tensor] = {}
        for name, tensor in scores.items():
            t = _as_float(tensor)
            mag = _magnitude(t, by).flatten()
            if mag.numel() == 0:
                out[name] = torch.zeros_like(t)
                continue
            cutoff = torch.quantile(mag, q)
            mask = _magnitude(t, by) >= cutoff
            out[name] = torch.where(mask, t, torch.zeros_like(t))
        return out

    # Global
    names = list(scores.keys())
    all_mag = torch.cat(
        [_magnitude(_as_float(scores[n]), by).flatten() for n in names], dim=0
    )
    if all_mag.numel() == 0:
        return {n: torch.zeros_like(_as_float(scores[n])) for n in names}
    cutoff = torch.quantile(all_mag, q)
    out = {}
    for name in names:
        t = _as_float(scores[name])
        mask = _magnitude(t, by) >= cutoff
        out[name] = torch.where(mask, t, torch.zeros_like(t))
    return out


def rank(
    scores: Dict[str, torch.Tensor],
    *,
    by: SelectBy = "absolute",
    descending: bool = True,
    per_layer: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Return ordinal ranks (0 = highest if descending=True) per layer or globally.

    Returns Dict[layer_name, LongTensor] with the same shape as the input.
    Ties are broken by position (stable).
    """
    if per_layer:
        out: Dict[str, torch.Tensor] = {}
        for name, tensor in scores.items():
            t = _as_float(tensor)
            mag = _magnitude(t, by).flatten()
            order = torch.argsort(mag, descending=descending, stable=True)
            ranks_flat = torch.empty_like(order, dtype=torch.long)
            ranks_flat[order] = torch.arange(order.numel(), dtype=torch.long, device=t.device)
            out[name] = ranks_flat.view_as(t)
        return out

    names = list(scores.keys())
    shapes = [scores[n].shape for n in names]
    sizes = [scores[n].numel() for n in names]
    flats = [_magnitude(_as_float(scores[n]), by).flatten() for n in names]
    all_mag = torch.cat(flats, dim=0)
    order = torch.argsort(all_mag, descending=descending, stable=True)
    ranks_flat = torch.empty_like(order, dtype=torch.long)
    ranks_flat[order] = torch.arange(order.numel(), dtype=torch.long, device=all_mag.device)

    out = {}
    offset = 0
    for name, sz, shp in zip(names, sizes, shapes):
        out[name] = ranks_flat[offset : offset + sz].view(shp)
        offset += sz
    return out
