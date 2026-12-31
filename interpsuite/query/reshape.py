"""
Shape/reduction contracts for layer-wise attribution tensors.

Attribution methods (LRP, IG, DLBacktrace) emit layer-wise relevance at the
model's native shape — typically one of:
    - Transformers: [batch, seq_len, hidden_dim]
    - CNNs:         [batch, channels, H, W]
    - Linear:       [batch, neurons]

Different downstream use-cases need different slices of this tensor. Pruning
wants [neurons]. Token heatmaps want [seq]. Probing wants [seq, hidden].
Mechanistic analysis wants the full [batch, seq, hidden]. Attention-head
studies want [seq, n_heads, d_head].

This module implements the reduction contract exposed through
InterpQuery.shape(mode=..., signed=...).

The returned dict is always `Dict[layer_name, Tensor]` with tensor shapes:

    neuron_1d              Tensor[neurons]              (pruning, ranking)
    signed_neuron_1d       Tensor[neurons]              (counterfactual)
    position_1d            Tensor[seq]                  (token heatmaps, deletion/insertion)
    position_neuron_2d     Tensor[seq, neurons]         (probing, per-token dissection)
    spatial_2d             Tensor[channels, H, W]       (saliency, Grad-CAM regions)
    channel_spatial_2d     Tensor[channels, H*W]        (flattened regions)
    scalar                 Tensor[] (0-D)               (LRP conservation audits)
    full                   Tensor as-emitted            (mech-interp, circuit analysis)

Every non-'full' mode removes the batch dimension (sums/means/maxes over it).
'full' returns the original tensor unchanged (still detached).
"""

from typing import Dict, Literal, Optional
import torch

ReduceMode = Literal[
    "neuron_1d",
    "signed_neuron_1d",
    "position_1d",
    "position_neuron_2d",
    "spatial_2d",
    "channel_spatial_2d",
    "scalar",
    "full",
]

AggregateOp = Literal["sum", "mean", "max"]

_VALID_MODES = (
    "neuron_1d",
    "signed_neuron_1d",
    "position_1d",
    "position_neuron_2d",
    "spatial_2d",
    "channel_spatial_2d",
    "scalar",
    "full",
)


def _maybe_abs(t: torch.Tensor, signed: bool) -> torch.Tensor:
    return t if signed else t.abs()


def _reduce_dims(t: torch.Tensor, dims, op: AggregateOp) -> torch.Tensor:
    """Reduce across a set of dims with sum/mean/max."""
    if not dims:
        return t
    if op == "sum":
        return t.sum(dim=dims)
    if op == "mean":
        return t.mean(dim=dims)
    if op == "max":
        # torch.max reduces one dim at a time; collapse smallest→largest
        out = t
        for d in sorted(dims, reverse=True):
            out = out.max(dim=d).values
        return out
    raise ValueError(f"Unknown aggregate op: {op!r}")


def _normalises_last_dim(layer_type: Optional[str]) -> bool:
    """True for LayerNorm and RMSNorm classes: their neuron axis is the last one whatever the rank."""
    return bool(layer_type) and ("LayerNorm" in layer_type or "RMSNorm" in layer_type)


def reduce_layer_tensor(
    tensor: torch.Tensor,
    mode: ReduceMode,
    *,
    signed: bool = False,
    aggregate: AggregateOp = "sum",
    layer_type: Optional[str] = None,
) -> torch.Tensor:
    """
    Apply `mode` reduction to a single layer tensor.

    Shape conventions (N = tensor rank):
      - rank 2: [batch, neurons]
      - rank 3: [batch, seq, hidden]
      - rank 4: [batch, channels, H, W], or [batch, seq, heads, head_dim] when `layer_type` names a
        LayerNorm or RMSNorm (Qwen3's q_norm and k_norm sit inside attention and emit this shape)
    Other ranks are passed through with best-effort reduction.

    `layer_type` is the module's class name (from `layer_type_map`). Without it a rank-4 tensor is read
    as an image map, as before.
    """
    if mode == "full":
        return tensor.detach()

    t = _maybe_abs(tensor, signed=(signed or mode == "signed_neuron_1d"))
    # For signed_neuron_1d explicitly requested, force signed=True regardless.
    if mode == "signed_neuron_1d":
        t = tensor  # override: keep signs

    rank = t.dim()

    if mode in ("neuron_1d", "signed_neuron_1d"):
        # The "neuron" axis depends on tensor rank / layer type:
        #   rank 4 CNN [batch, channels, H, W]      -> channels (dim 1) — filter pruning
        #   rank 3 Transformer [batch, seq, hidden] -> hidden  (dim -1)
        #   rank 2 Linear [batch, neurons]          -> neurons (dim -1)
        if rank <= 1:
            return t
        if rank == 4 and not _normalises_last_dim(layer_type):
            # Keep channel axis (dim 1), reduce batch + spatial dims (0, 2, 3)
            reduce_over = (0, 2, 3)
        else:
            # Keep the last dim (hidden/neurons)
            reduce_over = tuple(range(rank - 1))
        return _reduce_dims(t, reduce_over, aggregate)

    if mode == "position_1d":
        # Keep sequence dim (dim 1 for 3D tensors), reduce the rest.
        # For CNNs (rank 4) this becomes a channel-summed H*W-flattened view.
        if rank == 3:  # [batch, seq, hidden]
            return _reduce_dims(t, (0, 2), aggregate)  # → [seq]
        if rank == 4:  # [batch, channels, H, W] — "position" = spatial cells
            # Reduce batch + channels → [H, W] → flatten to [H*W]
            reduced = _reduce_dims(t, (0, 1), aggregate)
            return reduced.flatten()
        if rank == 2:  # [batch, neurons] — no seq dim; sum over batch
            return _reduce_dims(t, (0,), aggregate)
        if rank <= 1:
            return t
        # Fallback: reduce all but second-to-last dim
        keep = rank - 2
        reduce_over = tuple(d for d in range(rank) if d != keep)
        return _reduce_dims(t, reduce_over, aggregate)

    if mode == "position_neuron_2d":
        # Keep seq + hidden (or channels + spatial-flat), reduce batch.
        if rank == 3:  # [batch, seq, hidden] → [seq, hidden]
            return _reduce_dims(t, (0,), aggregate)
        if rank == 4:  # [batch, channels, H, W] → [channels, H*W]
            reduced = _reduce_dims(t, (0,), aggregate)
            return reduced.reshape(reduced.shape[0], -1)
        if rank == 2:  # [batch, neurons] → [neurons] (only dim)
            return _reduce_dims(t, (0,), aggregate)
        if rank <= 1:
            return t
        # Fallback: reduce only dim 0
        return _reduce_dims(t, (0,), aggregate)

    if mode == "spatial_2d":
        # For CNNs: [batch, channels, H, W] → [channels, H, W] (reduce batch).
        if rank == 4:
            return _reduce_dims(t, (0,), aggregate)
        # Not applicable for other ranks — warn caller via shape check.
        if rank == 3:  # [batch, seq, hidden] — no true spatial structure
            return _reduce_dims(t, (0,), aggregate)  # [seq, hidden]
        if rank == 2:
            return _reduce_dims(t, (0,), aggregate)
        return t

    if mode == "scalar":
        # Reduce EVERY dim to a single scalar (for LRP conservation audits,
        # layer-level energy comparison, per-layer ranking as a number).
        if rank == 0:
            return t
        return _reduce_dims(t, tuple(range(rank)), aggregate).reshape(())

    if mode == "channel_spatial_2d":
        if rank == 4:  # [batch, channels, H, W] → [channels, H*W]
            reduced = _reduce_dims(t, (0,), aggregate)
            return reduced.reshape(reduced.shape[0], -1)
        if rank == 3:  # [batch, seq, hidden] → [seq, hidden] (fallback)
            return _reduce_dims(t, (0,), aggregate)
        if rank == 2:
            return _reduce_dims(t, (0,), aggregate)
        return t

    raise ValueError(f"Unknown reduction mode: {mode!r}. Valid: {_VALID_MODES}")


def reduce_layer_tensors(
    tensors: Dict[str, torch.Tensor],
    mode: ReduceMode,
    *,
    signed: bool = False,
    aggregate: AggregateOp = "sum",
    layer_types: Optional[Dict[str, str]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Dict-level reducer. Preserves keys; applies `reduce_layer_tensor` per value.
    `layer_types` maps layer name to module class name (a run's `layer_type_map`).
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}. Valid: {_VALID_MODES}")
    types = layer_types or {}
    return {
        name: reduce_layer_tensor(t, mode, signed=signed, aggregate=aggregate, layer_type=types.get(name))
        for name, t in tensors.items()
    }


def split_by_heads(
    tensor: torch.Tensor,
    n_heads: int,
    *,
    hidden_dim_index: int = -1,
) -> torch.Tensor:
    """
    Reshape the hidden dimension of an attention-layer tensor into
    (n_heads, d_head). Useful for attention-head importance studies.

    Args:
        tensor: Shape [..., hidden_dim] (hidden_dim must be divisible by n_heads).
        n_heads: Number of attention heads.
        hidden_dim_index: Which dim holds hidden_dim (default: last).

    Returns:
        Tensor with shape [..., n_heads, d_head] where
        d_head = hidden_dim // n_heads.

    Example:
        q_proj = bundle.raw_outputs[0].metadata['layer_wise_neuron_relevance'][
            'model.layers.0.self_attn.q_proj'
        ]  # shape [batch, seq, 4096]
        per_head = split_by_heads(q_proj, n_heads=32)  # [batch, seq, 32, 128]
    """
    if n_heads <= 0:
        raise ValueError(f"n_heads must be > 0, got {n_heads}")
    dim = hidden_dim_index if hidden_dim_index >= 0 else tensor.dim() + hidden_dim_index
    hidden = tensor.shape[dim]
    if hidden % n_heads != 0:
        raise ValueError(
            f"hidden_dim={hidden} at dim={dim} is not divisible by n_heads={n_heads}"
        )
    d_head = hidden // n_heads
    new_shape = list(tensor.shape)
    new_shape[dim : dim + 1] = [n_heads, d_head]
    return tensor.reshape(*new_shape)


def per_head_scores(
    tensor: torch.Tensor,
    n_heads: int,
    *,
    signed: bool = False,
    aggregate: AggregateOp = "sum",
) -> torch.Tensor:
    """
    Reduce an attention-layer tensor to one scalar per head.

    Args:
        tensor: [batch, seq, hidden] or [hidden] (hidden = n_heads * d_head).

    Returns:
        Tensor[n_heads] — per-head importance.
    """
    split = split_by_heads(tensor, n_heads, hidden_dim_index=-1)  # [..., n_heads, d_head]
    t = _maybe_abs(split, signed=signed)
    # Reduce all dims except the n_heads dim
    n_heads_axis = t.dim() - 2
    reduce_dims = tuple(d for d in range(t.dim()) if d != n_heads_axis)
    return _reduce_dims(t, reduce_dims, aggregate)
