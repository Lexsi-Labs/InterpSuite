"""
Rank-based consensus aggregation over a MultiMethodBundle.

Per Bhatt 2020 (AIES) and Rieger & Hansen (2020): rank aggregation over
normalized attribution maps is more robust than raw-magnitude averaging,
which is dominated by high-magnitude methods.

This module provides Borda count, rank-mean, and score-mean strategies, plus two
rank strategies for methods that disagree: 'veto' (a neuron counts as important
if ANY method ranks it high) and 'strict' (only if EVERY method does).
Kemeny aggregation is NP-hard and intentionally not implemented here —
request a specific approximation if you need it.
"""

from typing import Dict, Literal
import warnings

import torch

from interpsuite.multi.bundle import MultiMethodBundle

ConsensusStrategy = Literal["borda", "rank_mean", "score_mean", "veto", "strict"]
ConsensusPer = Literal["layer", "neuron"]
RankScope = Literal["layer", "global"]
_STRATEGIES = ("borda", "rank_mean", "score_mean", "veto", "strict")


def _average_ranks(row: torch.Tensor) -> torch.Tensor:
    """Rank 1 = highest score; ties get their average rank (vectorised version of _ranks_from_scores)."""
    order = torch.argsort(row, descending=True, stable=True)
    _, inverse, counts = torch.unique_consecutive(row[order], return_inverse=True, return_counts=True)
    ends = torch.cumsum(counts, 0).float()
    avg = ends - (counts.float() - 1.0) / 2.0
    r = torch.empty(row.shape[0], dtype=torch.float32, device=row.device)
    r[order] = avg[inverse]
    return r


def _combine_ranks(ranks: torch.Tensor, strategy: str) -> torch.Tensor:
    """[M, N] ranks (1 = best) -> [N] consensus score, higher = more important."""
    M, N = ranks.shape
    if strategy == "rank_mean":
        return (N - ranks.mean(dim=0) + 1.0) / float(N)
    if strategy == "borda":
        return (N - ranks + 1.0).sum(dim=0)
    normalized = (N - ranks + 1.0) / float(N)          # (0, 1], 1 = the method's most important neuron
    if strategy == "veto":
        return normalized.max(dim=0).values
    return normalized.min(dim=0).values                  # strict


def _layer_aligned_scores(
    bundle: MultiMethodBundle,
    layer: str,
) -> torch.Tensor:
    """
    Return a [n_methods, n_neurons] tensor of scores for one layer, using only
    methods that have scores for that layer. Rows are L1-normalized to |.|=1
    to equalize scale across methods.
    """
    rows = []
    for d in bundle.neuron_scores_per_method:
        if not d or layer not in d:
            continue
        t = d[layer].flatten().float().abs()
        norm = t.sum().clamp_min(1e-12)
        rows.append(t / norm)
    if not rows:
        return torch.empty(0, 0)
    return torch.stack(rows, dim=0)


def _ranks_from_scores(stacked: torch.Tensor) -> torch.Tensor:
    """
    Convert a [M, N] score matrix into a [M, N] rank matrix where higher score
    → higher rank (rank 1 = best). Ties get average rank.
    """
    M, N = stacked.shape
    ranks = torch.empty_like(stacked)
    for m in range(M):
        row = stacked[m]
        # average-rank style
        order = torch.argsort(row, descending=True, stable=True)
        r = torch.empty(N, dtype=torch.float32, device=row.device)
        r[order] = torch.arange(1, N + 1, dtype=torch.float32, device=row.device)
        # average ties
        sorted_vals = row[order]
        i = 0
        while i < N:
            j = i + 1
            while j < N and sorted_vals[j].item() == sorted_vals[i].item():
                j += 1
            if j - i > 1:
                avg = (i + 1 + j) / 2.0
                for k in range(i, j):
                    r[order[k]] = avg
            i = j
        ranks[m] = r
    return ranks


def consensus(
    bundle: MultiMethodBundle,
    strategy: ConsensusStrategy = "rank_mean",
    *,
    normalize_first: bool = True,
    per: ConsensusPer = "neuron",
    rank_scope: RankScope = "layer",
) -> Dict[str, torch.Tensor]:
    """
    Combine per-method neuron scores into a single consensus score per layer.

    Args:
        bundle: A MultiMethodBundle produced from InterpQuery or manually.
        strategy:
            'borda'       — Borda count. Each method votes: score_i = (N - rank_i + 1)
                            per neuron. Sum across methods; output in [0, N·M].
            'rank_mean'   — Mean of per-method ranks per neuron; output in [1, N].
                            Lower = better. Returned as (N - rank_mean + 1) / N so
                            higher = better, output in [0, 1].
            'score_mean'  — Arithmetic mean of (L1-normalized) scores across methods.
            'veto'        — The BEST normalized rank any method gives the neuron:
                            max over methods of (N - rank_i + 1) / N, in (0, 1].
                            One method ranking a neuron high is enough to make it
                            important, so pruning the lowest scores removes only
                            neurons that every method ranks low. Averaging ('borda',
                            'rank_mean') instead puts a neuron that one method ranks
                            top and another bottom in the middle, where it can be
                            pruned. Pruning a fixed fraction by this score removes
                            the same number of neurons as any other strategy.
            'strict'      — The opposite: the WORST normalized rank (min over methods).
                            A neuron is important only if every method ranks it high
                            (e.g. to remove only neurons all methods agree matter).
        normalize_first: If False and strategy='score_mean', emits a warning
            because raw magnitudes differ drastically across methods.
        per: Currently only 'neuron' is supported; 'layer' is reserved for future.
        rank_scope: 'layer' (default): neurons are ranked within each layer, so a
            score says how a neuron compares with the rest of ITS layer.
            'global': all neurons of all common layers are ranked together (on
            |score|), so scores are comparable across layers, as needed for
            global pruning. With 'rank_mean' this is the 2-method Consensus of
            the llm_pruning experiments (mean of global normalized ranks).
            Ignored by 'score_mean'.

    Returns:
        Dict[layer_name, Tensor[neurons]] with the consensus score per neuron.
    """
    if per != "neuron":
        raise NotImplementedError(
            "consensus(per='layer') is not yet supported. Call with per='neuron'."
        )
    if strategy not in _STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}. Use one of {_STRATEGIES}.")
    if rank_scope not in ("layer", "global"):
        raise ValueError(f"rank_scope must be 'layer' or 'global'; got {rank_scope!r}")
    if rank_scope == "global" and strategy != "score_mean":
        return _consensus_global(bundle, strategy)
    if strategy == "score_mean" and not normalize_first:
        warnings.warn(
            "consensus(strategy='score_mean', normalize_first=False) produces "
            "magnitude-dominated output. Prefer 'rank_mean' or 'borda', or pass "
            "normalize_first=True (which L1-normalizes each method's scores).",
            RuntimeWarning,
        )

    out: Dict[str, torch.Tensor] = {}
    for layer in bundle.common_layer_names:
        stacked = _layer_aligned_scores(bundle, layer)  # [M, N] L1-normed
        if stacked.numel() == 0:
            continue
        M, N = stacked.shape

        if strategy == "score_mean":
            if normalize_first:
                out[layer] = stacked.mean(dim=0)
            else:
                # User asked for raw averaging: undo the L1 norm by
                # loading unnormalized scores again.
                raw_rows = []
                for d in bundle.neuron_scores_per_method:
                    if not d or layer not in d:
                        continue
                    raw_rows.append(d[layer].flatten().float().abs())
                raw = torch.stack(raw_rows, dim=0)
                out[layer] = raw.mean(dim=0)

        elif strategy == "rank_mean":
            ranks = _ranks_from_scores(stacked)  # [M, N], rank 1 = best
            mean_rank = ranks.mean(dim=0)  # [N]
            # Map to [0, 1] where higher is better
            out[layer] = (N - mean_rank + 1.0) / float(N)

        elif strategy == "borda":
            ranks = _ranks_from_scores(stacked)  # [M, N]
            borda_points = (N - ranks + 1.0)  # higher rank → more points
            out[layer] = borda_points.sum(dim=0)  # [N]

        else:  # veto / strict
            out[layer] = _combine_ranks(_ranks_from_scores(stacked), strategy)

    return out


def _consensus_global(bundle: MultiMethodBundle, strategy: str) -> Dict[str, torch.Tensor]:
    """Rank every neuron of every common layer together (per method, on |score|), combine, split by layer."""
    layers, sizes, rows = [], [], []
    for layer in bundle.common_layer_names:
        per_method = [d[layer].flatten().float().abs() for d in bundle.neuron_scores_per_method if d and layer in d]
        if not per_method:
            continue
        layers.append(layer)
        sizes.append(per_method[0].numel())
        rows.append(torch.stack(per_method, dim=0))
    if not layers:
        return {}
    stacked = torch.cat(rows, dim=1)                                   # [M, N_total]
    ranks = torch.stack([_average_ranks(stacked[m]) for m in range(stacked.shape[0])], dim=0)
    combined = _combine_ranks(ranks, strategy)
    return dict(zip(layers, torch.split(combined, sizes)))
