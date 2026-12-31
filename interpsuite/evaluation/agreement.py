"""
Cross-method agreement between two canonical attributions (e.g. LRP vs DLBacktrace).

Uses the same flat vector convention as stability metrics: one score per input position
(token or flattened pixel). For sequential matrices, pass ``sequential_column`` when
building inputs to :func:`canonical_to_flat_numpy` / :func:`compare_canonical_attributions`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr

from interpsuite.core.output import CanonicalOutput
from interpsuite.utils.canonical_values import compare_canonical_flat_shape


def _topk_jaccard(
    a: np.ndarray,
    b: np.ndarray,
    k: int,
    *,
    by_absolute: bool,
) -> float:
    k = max(1, min(k, len(a), len(b)))
    if by_absolute:
        ia = set(np.argsort(np.abs(a))[-k:].tolist())
        ib = set(np.argsort(np.abs(b))[-k:].tolist())
    else:
        ia = set(np.argsort(a)[-k:].tolist())
        ib = set(np.argsort(b)[-k:].tolist())
    union = ia | ib
    if not union:
        return 0.0
    return len(ia & ib) / len(union)


def compare_token_attributions(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    top_k_percent: float = 0.1,
    topk_sizes: Optional[Sequence[int]] = None,
    rank_by_absolute: bool = True,
) -> Dict[str, Any]:
    """
    Compare two 1D attribution vectors of equal length.

    Args:
        scores_a: First 1D attribution array.
        scores_b: Second 1D attribution array, the same length as scores_a.
        top_k_percent: Fraction of positions for Jaccard on top-magnitude indices.
        topk_sizes: Additional fixed k values (e.g. (5, 10, 20)) for Jaccard.
        rank_by_absolute: If True, top-k uses |score|; else uses signed values.
    """
    a = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    b = np.asarray(scores_b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(
            f"Length mismatch: {a.size} vs {b.size}. Truncate upstream or use "
            "compare_canonical_attributions(), which aligns by min length."
        )
    if a.size == 0:
        return {
            "pearson": float("nan"),
            "spearman": float("nan"),
            "top_k_percent": top_k_percent,
            "top_k_jaccard": float("nan"),
            "topk_jaccard": {},
            "n": 0,
        }

    pearson_corr, _ = pearsonr(a, b)
    spearman_corr, _ = spearmanr(a, b)
    if np.isnan(pearson_corr):
        pearson_corr = 0.0
    if np.isnan(spearman_corr):
        spearman_corr = 0.0

    k_pct = max(1, int(a.size * top_k_percent))
    jaccard_pct = _topk_jaccard(a, b, k_pct, by_absolute=rank_by_absolute)

    topk_jaccard: Dict[str, float] = {}
    if topk_sizes:
        for k in topk_sizes:
            kk = int(k)
            topk_jaccard[f"top_{kk}_jaccard"] = _topk_jaccard(
                a, b, kk, by_absolute=rank_by_absolute
            )

    return {
        "pearson": float(pearson_corr),
        "spearman": float(spearman_corr),
        "top_k_percent": float(top_k_percent),
        "top_k_jaccard": float(jaccard_pct),
        "topk_jaccard": topk_jaccard,
        "n": int(a.size),
    }


def compare_canonical_attributions(
    canonical_a: CanonicalOutput,
    canonical_b: CanonicalOutput,
    *,
    batch_idx: int = 0,
    sequential_column: Optional[int] = None,
    top_k_percent: float = 0.1,
    topk_sizes: Tuple[int, ...] = (5, 10, 20),
    rank_by_absolute: bool = True,
) -> Dict[str, Any]:
    """
    Compare two :class:`CanonicalOutput` instances (e.g. two methods on the same input).

    If vector lengths differ (e.g. tokenizer edge cases), compares the first
    ``min(len(a), len(b))`` positions and sets ``aligned.length_mismatch`` True.
    """
    va, vb, meta = compare_canonical_flat_shape(
        canonical_a,
        canonical_b,
        batch_idx=batch_idx,
        sequential_column=sequential_column,
    )
    out = compare_token_attributions(
        va,
        vb,
        top_k_percent=top_k_percent,
        topk_sizes=topk_sizes,
        rank_by_absolute=rank_by_absolute,
    )
    out["aligned"] = meta
    return out
