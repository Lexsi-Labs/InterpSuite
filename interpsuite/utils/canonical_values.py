"""
Normalize CanonicalOutput.values for evaluation and cross-method analysis.

Centralizes handling of tensor shapes and the legacy DLBacktrace list-of-dicts
form so faithfulness, stability, and agreement metrics stay consistent.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from interpsuite.core.output import CanonicalOutput


def canonical_values_for_evaluation(
    canonical: CanonicalOutput,
    *,
    batch_idx: int = 0,
    sequential_column: Optional[int] = None,
    view: str = "default",
) -> Optional[torch.Tensor]:
    """
    Map canonical.values to a torch.Tensor suitable for faithfulness / sanity checks.

    - Text: 1D sequence scores (length T), float32 CPU.
    - Pixel: 2D (H, W) map when possible; otherwise reduced for downstream flattening.
    - Sequential matrix [n_input, n_generated]: pass ``sequential_column`` to take one column.
    - Legacy DLBacktrace: list of dicts with ``input_ids`` tensor (first step).
    - view: "default" (canonical.values), "signed" or "magnitude" (see CanonicalOutput.view; raises ValueError
      when that view does not exist for the output).

    Returns None if the structure cannot be interpreted (e.g. empty list).
    """
    values = getattr(canonical, "values", None) if view == "default" else canonical.view(view)
    if values is None:
        return None

    feature_space = getattr(canonical, "feature_space", "token")

    if isinstance(values, list):
        if (
            len(values) > 0
            and isinstance(values[0], dict)
            and "input_ids" in values[0]
        ):
            t = values[0]["input_ids"]
            if not isinstance(t, torch.Tensor):
                raise TypeError(
                    f"Expected input_ids to be torch.Tensor, got {type(t).__name__}"
                )
            if t.dim() == 2 and t.shape[0] == 1:
                t = t.squeeze(0)
            if t.dim() == 2:
                t = t.sum(dim=-1)
            elif t.dim() != 1:
                return None
            return t.detach().float().cpu().contiguous()
        return None

    if not isinstance(values, torch.Tensor):
        return None

    t = values.detach().float()

    if feature_space == "pixel":
        if t.dim() == 4 and t.shape[0] == 1:
            t = t.squeeze(0)
        if t.dim() == 3:
            t = t.sum(dim=0)
        return t.cpu().contiguous()

    if sequential_column is not None:
        if t.dim() != 2:
            return None
        if sequential_column < 0 or sequential_column >= t.shape[1]:
            return None
        return t[:, sequential_column].detach().float().cpu().contiguous()

    return _reduce_text_or_sequence_tensor(t, batch_idx=batch_idx)


def _reduce_text_or_sequence_tensor(t: torch.Tensor, *, batch_idx: int) -> torch.Tensor:
    if t.dim() == 1:
        return t.cpu().contiguous()
    if t.dim() == 2:
        if t.shape[0] == 1:
            t = t.squeeze(0)
            if t.dim() == 1:
                return t.cpu().contiguous()
            return t.sum(dim=-1).cpu().contiguous()
        if t.shape[0] <= 16:
            if batch_idx < 0 or batch_idx >= t.shape[0]:
                raise IndexError(
                    f"batch_idx={batch_idx} out of range for tensor shape {tuple(t.shape)}"
                )
            return t[batch_idx].cpu().contiguous()
        return t.sum(dim=-1).cpu().contiguous()
    if t.dim() == 3 and t.shape[0] == 1:
        t = t.squeeze(0)
        if t.dim() == 2:
            return t.sum(dim=-1).cpu().contiguous()
        return t.cpu().contiguous()
    return t.reshape(-1).cpu().contiguous()


def canonical_to_flat_numpy(
    canonical: CanonicalOutput,
    *,
    batch_idx: int = 0,
    sequential_column: Optional[int] = None,
    view: str = "default",
) -> np.ndarray:
    """
    Flatten canonical relevance to a 1D float64 numpy vector (for correlation / overlap).
    """
    t = canonical_values_for_evaluation(
        canonical,
        batch_idx=batch_idx,
        sequential_column=sequential_column,
        view=view,
    )
    if t is None:
        raise ValueError(
            "Cannot flatten canonical.values: unsupported structure or empty content."
        )
    return t.detach().cpu().numpy().astype(np.float64).reshape(-1)


def compare_canonical_flat_shape(
    a: CanonicalOutput,
    b: CanonicalOutput,
    *,
    batch_idx: int = 0,
    sequential_column: Optional[int] = None,
    view: str = "default",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Return aligned 1D numpy vectors and a small meta dict (length_mismatch, n).
    view="signed" or "magnitude" compares both outputs in the same view (recommended across method families).
    """
    va = canonical_to_flat_numpy(
        a, batch_idx=batch_idx, sequential_column=sequential_column, view=view
    )
    vb = canonical_to_flat_numpy(
        b, batch_idx=batch_idx, sequential_column=sequential_column, view=view
    )
    meta: dict = {"length_mismatch": va.size != vb.size, "n_a": va.size, "n_b": vb.size}
    if va.size != vb.size:
        n = int(min(va.size, vb.size))
        meta["n_compared"] = n
        return va[:n], vb[:n], meta
    meta["n_compared"] = va.size
    return va, vb, meta
