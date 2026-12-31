"""
MethodRecommender — runs candidate attribution methods, evaluates each on a
multi-metric panel, gates out methods that fail sanity checks, and returns a
ranked list. Does not silently pick a winner; always returns the full ranking
plus a disagreement warning when the top-1 varies by criterion.

Metrics are computed via interpsuite.evaluation.run_metrics.run_evaluation —
we do not reimplement faithfulness/sanity math.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
import warnings

import torch
import torch.nn as nn

from interpsuite.core.target import TargetSpec
from interpsuite.core.run import ExplanationRun
from interpsuite.core.methods.base import MethodRegistry
from interpsuite.evaluation.run_metrics import run_evaluation
from interpsuite.query._constants import _canonical_method_name

Criterion = Literal[
    "faithfulness_correlation",
    "deletion_auc",
    "insertion_auc",
    "loo_spearman",
    "sensitivity",
    "composite",
]

# Default weights for composite ranking. LOO correlation is the most widely
# accepted single faithfulness metric (Bhatt 2020); deletion AUC adds a second
# independent view.
_DEFAULT_COMPOSITE_WEIGHTS: Dict[str, float] = {
    "loo_spearman": 0.5,
    "deletion_auc": 0.3,
    "insertion_auc": 0.2,
}


@dataclass
class MethodRanking:
    """Single method's ranking record."""
    method: str
    criterion_scores: Dict[str, float]
    composite_score: float
    sanity_passed: bool
    failure_reason: Optional[str] = None
    raw_metrics: Dict[str, Any] = field(default_factory=dict)


def _safe_get(d: Dict[str, Any], *path: str, default: float = float("nan")) -> float:
    """Nested dict navigation returning NaN on any missing key."""
    cur: Any = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


def _higher_is_better(criterion: str) -> bool:
    """Insertion AUC, faithfulness correlation, LOO spearman → higher better.
    Deletion AUC: lower is better (removing top features should drop confidence).
    Sensitivity: lower is better (stability).
    """
    if criterion in ("deletion_auc", "sensitivity"):
        return False
    return True


def _zscore_rank(scores: List[float], higher_is_better: bool) -> List[float]:
    """
    Convert a list of scalar scores into [0, 1] normalized ranking where
    1.0 = best. NaN entries receive 0.0 (worst). Ties get the same value.
    """
    n = len(scores)
    if n == 0:
        return []
    valid = [(i, s) for i, s in enumerate(scores) if s == s]  # drop NaN
    if not valid:
        return [0.0] * n
    # Sort valid scores
    valid_sorted = sorted(
        valid, key=lambda x: x[1], reverse=higher_is_better
    )
    out = [0.0] * n
    # Rank 0 = best
    for rank, (original_idx, _) in enumerate(valid_sorted):
        # Map rank [0, len(valid)-1] to [1.0, ~0.0]
        out[original_idx] = 1.0 - (rank / max(len(valid) - 1, 1)) if len(valid) > 1 else 1.0
    return out


class MethodRecommender:
    """
    Runs N candidate methods on the same input, evaluates each, and ranks them.

    The recommender never silently picks a winner. It returns a List[MethodRanking]
    sorted by composite score, and emits a disagreement warning if the top-1
    method differs across individual criteria.

    Example:
        rec = MethodRecommender(candidates=["LRP", "IntegratedGradients", "Saliency"])
        rankings = rec.rank(model, inputs, LogitTarget(1), task_type="text-classification")
        for r in rankings:
            print(r.method, r.composite_score, r.criterion_scores)
    """

    def __init__(
        self,
        candidates: List[str],
        criterion: Criterion = "composite",
        *,
        gate_on_sanity: bool = True,
        composite_weights: Optional[Dict[str, float]] = None,
        method_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        if not candidates:
            raise ValueError("candidates cannot be empty")
        self.candidates = [_canonical_method_name(c) for c in candidates]
        self.criterion = criterion
        self.gate_on_sanity = gate_on_sanity
        self.composite_weights = dict(composite_weights or _DEFAULT_COMPOSITE_WEIGHTS)
        # normalize weights
        wsum = sum(self.composite_weights.values())
        if wsum <= 0:
            raise ValueError("composite_weights must sum to a positive number")
        self.composite_weights = {k: v / wsum for k, v in self.composite_weights.items()}
        self.method_configs = {
            _canonical_method_name(k): v
            for k, v in (method_configs or {}).items()
        }

    def rank(
        self,
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        target_spec: TargetSpec,
        task_type: str,
        *,
        tokenizer: Optional[Any] = None,
        evaluation_config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> List[MethodRanking]:
        if evaluation_config is None:
            evaluation_config = self._default_eval_config(task_type)

        raw_rankings: List[MethodRanking] = []
        for method_name in self.candidates:
            record = self._evaluate_one(
                method_name=method_name,
                model=model,
                inputs=inputs,
                target_spec=target_spec,
                task_type=task_type,
                tokenizer=tokenizer,
                evaluation_config=evaluation_config,
                seed=seed,
            )
            raw_rankings.append(record)

        # Compute composite scores per method (zscore-normalized across candidates)
        self._populate_composite(raw_rankings)

        # Gate on sanity
        eligible = [r for r in raw_rankings if (r.sanity_passed or not self.gate_on_sanity)]
        rejected = [r for r in raw_rankings if not (r.sanity_passed or not self.gate_on_sanity)]

        # Sort eligible descending by composite
        eligible.sort(key=lambda r: r.composite_score, reverse=True)
        # Rejected go after, sorted descending too (informational)
        rejected.sort(key=lambda r: r.composite_score, reverse=True)

        final = eligible + rejected

        # Disagreement check — if chosen criterion differs from composite top-1
        self._emit_disagreement_warning(final)
        return final

    # -------------------------------------------------------------- internal

    def _evaluate_one(
        self,
        method_name: str,
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        target_spec: TargetSpec,
        task_type: str,
        tokenizer: Optional[Any],
        evaluation_config: Dict[str, Any],
        seed: int,
    ) -> MethodRanking:
        user_cfg = dict(self.method_configs.get(method_name, {}))
        try:
            method = MethodRegistry.get_method(method_name, config=user_cfg)
            run = ExplanationRun(
                model=model,
                inputs=inputs,
                target_spec=target_spec,
                method=method,
                task_type=task_type,
                seed=seed,
                tokenizer=tokenizer,
            )
            result = run.execute()
        except Exception as exc:
            return MethodRanking(
                method=method_name,
                criterion_scores={},
                composite_score=float("-inf"),
                sanity_passed=False,
                failure_reason=f"explanation run failed: {exc}",
                raw_metrics={},
            )

        try:
            metrics = run_evaluation(
                result=result,
                model=model,
                inputs=inputs,
                task_type=task_type,
                evaluation_config=evaluation_config,
                tokenizer=tokenizer,
            )
        except Exception as exc:
            return MethodRanking(
                method=method_name,
                criterion_scores={},
                composite_score=float("-inf"),
                sanity_passed=False,
                failure_reason=f"evaluation failed: {exc}",
                raw_metrics={},
            )

        # Extract scalars from nested metrics dict
        crit = self._extract_criteria(metrics)
        sanity_ok, reason = self._sanity_passed(metrics)

        return MethodRanking(
            method=method_name,
            criterion_scores=crit,
            composite_score=float("nan"),  # filled in by _populate_composite
            sanity_passed=sanity_ok,
            failure_reason=reason,
            raw_metrics=metrics,
        )

    def _extract_criteria(self, metrics: Dict[str, Any]) -> Dict[str, float]:
        return {
            "loo_spearman": _safe_get(
                metrics, "faithfulness", "loo_correlation", "correlation"
            ),
            "deletion_auc": _safe_get(
                metrics, "faithfulness", "deletion_curve", "auc"
            ),
            "insertion_auc": _safe_get(
                metrics, "faithfulness", "insertion_curve", "auc"
            ),
        }

    def _sanity_passed(
        self, metrics: Dict[str, Any]
    ) -> "tuple[bool, Optional[str]]":
        sanity = metrics.get("sanity", {}) or {}
        num = sanity.get("numeric_validity", {}) or {}
        sens = sanity.get("sensitivity", {}) or {}
        if num and num.get("all_valid") is False:
            return False, "numeric_validity: NaN or Inf detected"
        if sens and sens.get("passed") is False:
            flags = [
                k for k in ("is_all_zeros", "is_constant", "is_too_sparse")
                if sens.get(k)
            ]
            return False, f"sensitivity failed: {', '.join(flags) or 'unknown'}"
        return True, None

    def _populate_composite(self, rankings: List[MethodRanking]) -> None:
        """
        Normalize each criterion across candidates, then weighted-sum per method.
        """
        keys = list(self.composite_weights.keys())
        per_criterion_vectors: Dict[str, List[float]] = {k: [] for k in keys}
        for r in rankings:
            for k in keys:
                per_criterion_vectors[k].append(r.criterion_scores.get(k, float("nan")))

        normed: Dict[str, List[float]] = {}
        for k, vec in per_criterion_vectors.items():
            normed[k] = _zscore_rank(vec, higher_is_better=_higher_is_better(k))

        for i, r in enumerate(rankings):
            total = 0.0
            for k in keys:
                total += self.composite_weights[k] * normed[k][i]
            r.composite_score = total

    def _emit_disagreement_warning(self, rankings: List[MethodRanking]) -> None:
        if len(rankings) < 2:
            return
        # Top-1 by composite:
        top_by_composite = rankings[0].method if rankings else None

        # Check top-1 per criterion (excluding NaN)
        for crit in self.composite_weights.keys():
            vec = [r.criterion_scores.get(crit, float("nan")) for r in rankings]
            hib = _higher_is_better(crit)
            valid_idx = [i for i, v in enumerate(vec) if v == v]
            if not valid_idx:
                continue
            best_idx = max(
                valid_idx, key=lambda i: vec[i] if hib else -vec[i]
            )
            best_method = rankings[best_idx].method
            if best_method != top_by_composite:
                warnings.warn(
                    f"Method disagreement: composite top-1 is {top_by_composite!r} "
                    f"but criterion {crit!r} ranks {best_method!r} highest. "
                    "Per Krishna et al. 2022, this disagreement is common — inspect "
                    "criterion_scores before trusting any single method.",
                    RuntimeWarning,
                )

    def _default_eval_config(self, task_type: str) -> Dict[str, Any]:
        """
        A reasonable default evaluation config. Includes LOO (slow but reliable)
        plus deletion/insertion (fast, OOD-biased but standard).
        """
        return {
            "sanity_checks": {
                "numeric_validity": True,
                "sensitivity": True,
                "randomization": False,
            },
            "faithfulness": {
                "deletion_curve": True,
                "insertion_curve": True,
                "deletion_steps": 10,
                "insertion_steps": 10,
                "loo_correlation": True,
                "loo_batch_size": 16,
            },
            "stability": {"enabled": False},
        }

    def to_dataframe(self, rankings: List[MethodRanking]):
        """Return a pandas DataFrame of the rankings for display."""
        import pandas as pd

        rows = []
        for r in rankings:
            row = {
                "method": r.method,
                "composite_score": r.composite_score,
                "sanity_passed": r.sanity_passed,
                "failure_reason": r.failure_reason or "",
            }
            row.update(r.criterion_scores)
            rows.append(row)
        return pd.DataFrame(rows)
