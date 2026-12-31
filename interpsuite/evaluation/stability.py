import torch
import numpy as np
from typing import Dict, Any, List, Optional, Callable
from scipy.stats import pearsonr, spearmanr
from interpsuite.core.output import CanonicalOutput
from interpsuite.utils.canonical_values import canonical_to_flat_numpy


class StabilityMetrics:
    """
    Evaluates the stability of attribution methods across different runs.
    """

    @staticmethod
    def compare_runs(
        canonical_a: CanonicalOutput,
        canonical_b: CanonicalOutput,
        top_k_percent: float = 0.1
    ) -> Dict[str, Any]:
        """
        Compares two attribution outputs.
        """
        vals_a = canonical_to_flat_numpy(canonical_a)
        vals_b = canonical_to_flat_numpy(canonical_b)

        pearson_corr, _ = pearsonr(vals_a, vals_b)
        spearman_corr, _ = spearmanr(vals_a, vals_b)

        def get_top_k_indices(vals, k_percent):
            k = max(1, int(len(vals) * k_percent))
            return set(np.argsort(vals)[-k:])

        top_k_a = get_top_k_indices(vals_a, top_k_percent)
        top_k_b = get_top_k_indices(vals_b, top_k_percent)
        jaccard = len(top_k_a.intersection(top_k_b)) / len(top_k_a.union(top_k_b))

        return {
            "pearson_correlation": float(pearson_corr),
            "spearman_rank_correlation": float(spearman_corr),
            "top_k_jaccard_overlap": float(jaccard),
            "top_k_percent": top_k_percent,
        }

    @staticmethod
    def check_batch_order_stability(
        method_fn: Callable,
        inputs_list: List[Dict[str, "torch.Tensor"]],
        n_shuffles: int = 3,
        seed: int = 42,
        top_k_percent: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Check whether aggregated neuron scores are stable under different batch orderings.

        A well-behaved attribution method should produce the same average importance
        scores regardless of the order in which examples are processed.

        Strategy:
            1. Run method_fn on inputs_list in original order → get per-layer scores.
            2. Shuffle inputs_list N times, run again each time.
            3. Compare each shuffled result against the original via Spearman correlation
               and top-k Jaccard overlap on the flattened neuron score vector.

        Args:
            method_fn:    Callable(inputs_list) -> Dict[layer_name, Tensor[neurons]].
                          Should return aggregated neuron scores (e.g. from
                          raw.get_neuron_scores() averaged across the list).
            inputs_list:  List of input dicts, one per example.
            n_shuffles:   Number of different orderings to test (default 3).
            seed:         Base random seed for shuffling.
            top_k_percent: Fraction of neurons to use for Jaccard overlap (default 0.1).

        Returns:
            Dict with:
                is_stable           — True if all shuffles have mean_spearman > 0.95
                mean_spearman       — mean Spearman ρ across all shuffles
                min_spearman        — worst-case Spearman ρ
                mean_jaccard        — mean top-k Jaccard overlap
                min_jaccard         — worst-case Jaccard overlap
                per_shuffle         — list of per-shuffle result dicts
                n_shuffles_tested   — number of shuffles run
                interpretation      — human-readable summary
        """
        if len(inputs_list) < 2:
            return {
                "is_stable": True,
                "mean_spearman": 1.0,
                "min_spearman": 1.0,
                "mean_jaccard": 1.0,
                "min_jaccard": 1.0,
                "per_shuffle": [],
                "n_shuffles_tested": 0,
                "interpretation": "Only one example — batch order stability not applicable.",
            }

        # Run on original order
        try:
            original_scores = method_fn(inputs_list)
        except Exception as e:
            return {"error": f"Original-order run failed: {e}"}

        # Flatten all neuron scores into a single vector for comparison
        def _flatten_scores(scores: Dict[str, "torch.Tensor"]) -> np.ndarray:
            parts = []
            for layer in sorted(scores.keys()):
                t = scores[layer]
                if isinstance(t, torch.Tensor):
                    parts.append(t.detach().cpu().float().numpy().flatten())
                else:
                    parts.append(np.array(t, dtype=np.float32).flatten())
            return np.concatenate(parts) if parts else np.array([])

        orig_vec = _flatten_scores(original_scores)
        if orig_vec.size == 0:
            return {"error": "method_fn returned empty scores for original order."}

        rng = np.random.default_rng(seed)
        per_shuffle = []
        spearman_vals = []
        jaccard_vals = []

        for i in range(n_shuffles):
            shuffled = list(inputs_list)
            rng.shuffle(shuffled)

            try:
                shuffled_scores = method_fn(shuffled)
            except Exception as e:
                per_shuffle.append({"shuffle_idx": i, "error": str(e)})
                continue

            shuf_vec = _flatten_scores(shuffled_scores)

            if shuf_vec.size != orig_vec.size:
                per_shuffle.append({
                    "shuffle_idx": i,
                    "error": (
                        f"Shape mismatch: original {orig_vec.size} vs shuffled {shuf_vec.size}. "
                        "method_fn must return scores for the same set of layers."
                    ),
                })
                continue

            spearman_corr, _ = spearmanr(orig_vec, shuf_vec)
            if np.isnan(spearman_corr):
                spearman_corr = 0.0

            k = max(1, int(len(orig_vec) * top_k_percent))
            top_orig = set(np.argsort(orig_vec)[-k:])
            top_shuf = set(np.argsort(shuf_vec)[-k:])
            jaccard = len(top_orig & top_shuf) / len(top_orig | top_shuf)

            spearman_vals.append(float(spearman_corr))
            jaccard_vals.append(float(jaccard))
            per_shuffle.append({
                "shuffle_idx": i,
                "spearman": round(float(spearman_corr), 4),
                "jaccard": round(float(jaccard), 4),
            })

        if not spearman_vals:
            return {
                "error": "All shuffled runs failed.",
                "per_shuffle": per_shuffle,
                "n_shuffles_tested": n_shuffles,
            }

        mean_spearman = float(np.mean(spearman_vals))
        min_spearman = float(np.min(spearman_vals))
        mean_jaccard = float(np.mean(jaccard_vals))
        min_jaccard = float(np.min(jaccard_vals))

        # Threshold: Spearman > 0.95 means batch order has negligible effect.
        is_stable = min_spearman > 0.95

        if is_stable:
            interpretation = (
                f"Batch order stable (min Spearman ρ={min_spearman:.3f} > 0.95). "
                f"Aggregated scores are consistent regardless of processing order."
            )
        else:
            interpretation = (
                f"Batch order sensitivity detected (min Spearman ρ={min_spearman:.3f} ≤ 0.95). "
                f"Aggregated scores vary with processing order — check for stateful "
                f"operations in the method (e.g. running mean, KV cache leakage)."
            )

        return {
            "is_stable": is_stable,
            "mean_spearman": round(mean_spearman, 4),
            "min_spearman": round(min_spearman, 4),
            "mean_jaccard": round(mean_jaccard, 4),
            "min_jaccard": round(min_jaccard, 4),
            "per_shuffle": per_shuffle,
            "n_shuffles_tested": len(spearman_vals),
            "interpretation": interpretation,
        }
