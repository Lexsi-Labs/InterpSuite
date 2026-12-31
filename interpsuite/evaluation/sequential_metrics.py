"""
Sequential attribution evaluation metrics.

Provides evaluation metrics specifically designed for multi-token generation
with sequential attribution. Includes per-token and aggregated metrics.

This module implements sanity checks, stability analysis, attribution dynamics,
and LOO correlation specifically adapted for sequential attribution matrices.
"""

from typing import Dict, Any, List, Optional, Callable, Union
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from interpsuite.evaluation.sanity import SanityMetrics
from interpsuite.evaluation.stability import StabilityMetrics


class SequentialMetrics:
    """
    Evaluation metrics for sequential attribution in multi-token generation.
    
    Sequential attribution produces a matrix A[i,j] where:
    - i = input token index  
    - j = generated token index
    - A[i,j] = importance of input token i for generating output token j
    
    This class provides:
    1. Per-token metrics: Evaluate each generated token (column) independently
    2. Aggregated metrics: Summary statistics across all generated tokens
    3. Sequential-specific metrics: Attribution dynamics, sequential stability
    4. Method-agnostic design: Works with LRP, IG, Saliency, etc.
    """
    
    @staticmethod
    def compute_sanity_checks(
        attribution_matrix: torch.Tensor,
        step_metadata: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compute comprehensive sanity checks for sequential attribution.
        
        For each generated token (column), computes:
        - Numeric validity (NaN/Inf detection)
        - Sensitivity (non-trivial attributions)
        - Conservation (sum matches target scalar)
        
        Then aggregates results across all tokens.
        
        Args:
            attribution_matrix: Attribution matrix [n_input, n_generated]
            step_metadata: List of dicts with step info (must include target_scalar_value)
            
        Returns:
            Dictionary with:
                - per_token: List of per-token results
                - aggregate: Summary statistics across all tokens
        """
        if attribution_matrix.ndim != 2:
            raise ValueError(f"Expected 2D attribution matrix, got shape {attribution_matrix.shape}")
        
        n_input, n_generated = attribution_matrix.shape
        
        if len(step_metadata) != n_generated:
            raise ValueError(
                f"Step metadata length ({len(step_metadata)}) doesn't match "
                f"number of generated tokens ({n_generated})"
            )
        
        per_token_results = []
        
        for j in range(n_generated):
            column = attribution_matrix[:, j]
            step_info = step_metadata[j]
            # CRITICAL: Use None as default, not 0, to properly detect missing values
            target_scalar = step_info.get("target_scalar_value", None)
            
            # Use existing SanityMetrics for consistency
            numeric_validity = SanityMetrics.check_numeric_validity(column, name=f"token_{j}")
            sensitivity = SanityMetrics.check_sensitivity(column)
            conservation = SequentialMetrics._check_conservation_per_token(column, target_scalar)
            
            token_result = {
                "token_index": j,
                "token_id": step_info.get("token_id"),
                "token_text": step_info.get("token_text", ""),
                "numeric_validity": numeric_validity,
                "sensitivity": sensitivity,
                "conservation": conservation
            }
            
            per_token_results.append(token_result)
        
        # Aggregate across all tokens
        aggregate = SequentialMetrics._aggregate_sanity_checks(per_token_results)
        
        return {
            "per_token": per_token_results,
            "aggregate": aggregate,
            "matrix_shape": [n_input, n_generated],
            "evaluation_type": "sequential_sanity_checks"
        }
    
    @staticmethod
    def _check_conservation_per_token(
        attribution_column: torch.Tensor, 
        target_scalar: float
    ) -> Dict[str, Any]:
        """
        Check conservation for a single generated token (one column).
        
        Conservation means the sum of attributions should equal the target scalar
        (the logit value that was explained).
        
        Args:
            attribution_column: Attribution scores for one generated token [n_input]
            target_scalar: Expected sum (target scalar value from forward pass), or None if not available
            
        Returns:
            Dictionary with conservation error metrics
        """
        if isinstance(attribution_column, torch.Tensor):
            attribution_sum = attribution_column.sum().item()
        else:
            attribution_sum = float(np.sum(attribution_column))
        
        # Handle case where target_scalar is not available (e.g., DLBacktrace)
        # CRITICAL: Check this BEFORE computing absolute_error to avoid NoneType error
        if target_scalar is None:
            return {
                "attribution_sum": float(attribution_sum),
                "target_scalar": None,
                "absolute_error": None,
                "relative_error": None,
                "passed": None,
                "note": "Conservation check not applicable (no target scalar available)"
            }
        
        # Only compute errors if target_scalar is available
        absolute_error = abs(attribution_sum - target_scalar)
        relative_error = absolute_error / abs(target_scalar) if abs(target_scalar) > 1e-10 else absolute_error
        
        return {
            "attribution_sum": float(attribution_sum),
            "target_scalar": float(target_scalar),
            "absolute_error": float(absolute_error),
            "relative_error": float(relative_error),
            "passed": relative_error < 0.05  # 5% threshold
        }
    
    @staticmethod
    def _aggregate_sanity_checks(per_token_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate per-token sanity checks into summary statistics."""
        if not per_token_results:
            return {"error": "No per-token results to aggregate"}
        
        n_tokens = len(per_token_results)
        
        # Numeric validity aggregation
        num_invalid = sum(
            not r["numeric_validity"]["all_valid"] 
            for r in per_token_results
        )
        
        # Sensitivity aggregation
        num_insensitive = sum(
            not r["sensitivity"]["passed"] 
            for r in per_token_results
        )
        variances = [r["sensitivity"]["variance"] for r in per_token_results]
        non_zero_ratios = [r["sensitivity"]["non_zero_ratio"] for r in per_token_results]
        
        # Conservation aggregation - handle None values (e.g., DLBacktrace)
        conservation_errors = [
            r["conservation"]["relative_error"] 
            for r in per_token_results
            if r["conservation"]["relative_error"] is not None
        ]
        
        if conservation_errors:
            # Conservation metrics available
            conservation_result = {
                "mean_error": float(np.mean(conservation_errors)),
                "std_error": float(np.std(conservation_errors)),
                "min_error": float(np.min(conservation_errors)),
                "max_error": float(np.max(conservation_errors)),
                "all_passed": all(e < 0.05 for e in conservation_errors),
                "num_passed": sum(e < 0.05 for e in conservation_errors),
                "num_failed": sum(e >= 0.05 for e in conservation_errors),
                "pass_rate": sum(e < 0.05 for e in conservation_errors) / len(conservation_errors)
            }
        else:
            # Conservation not applicable (e.g., DLBacktrace)
            conservation_result = {
                "applicable": False,
                "note": "Conservation check not applicable for this method (no target scalar)"
            }
        
        return {
            "numeric_validity": {
                "all_tokens_valid": num_invalid == 0,
                "num_invalid_tokens": num_invalid,
                "num_valid_tokens": n_tokens - num_invalid,
                "validity_rate": (n_tokens - num_invalid) / n_tokens
            },
            "sensitivity": {
                "all_tokens_sensitive": num_insensitive == 0,
                "num_insensitive_tokens": num_insensitive,
                "num_sensitive_tokens": n_tokens - num_insensitive,
                "sensitivity_rate": (n_tokens - num_insensitive) / n_tokens,
                "mean_variance": float(np.mean(variances)),
                "std_variance": float(np.std(variances)),
                "min_variance": float(np.min(variances)),
                "max_variance": float(np.max(variances)),
                "mean_non_zero_ratio": float(np.mean(non_zero_ratios)),
                "min_non_zero_ratio": float(np.min(non_zero_ratios))
            },
            "conservation": conservation_result
        }
    
    @staticmethod
    def compute_attribution_dynamics(attribution_matrix: torch.Tensor) -> Dict[str, Any]:
        """
        Compute how attribution patterns evolve during sequential generation.
        
        This measures how attribution patterns change as generation progresses.
        Changes are EXPECTED and NORMAL - different tokens naturally have different
        importance patterns. This is a descriptive statistic, not a quality metric.
        
        High correlation = similar importance patterns across tokens
        Low correlation = diverse importance patterns (expected for diverse tokens)
        
        Args:
            attribution_matrix: Attribution matrix [n_input, n_generated]
            
        Returns:
            Dictionary with attribution dynamics metrics
        """
        if attribution_matrix.ndim != 2:
            raise ValueError(f"Expected 2D attribution matrix, got shape {attribution_matrix.shape}")
        
        n_input, n_generated = attribution_matrix.shape
        
        if n_generated < 2:
            return {
                "applicable": False,
                "reason": "Need at least 2 generated tokens for attribution dynamics",
                "n_generated": n_generated
            }
        
        correlations = []
        step_pairs = []
        
        for j in range(n_generated - 1):
            col_current = attribution_matrix[:, j].detach().cpu().float().numpy()
            col_next = attribution_matrix[:, j + 1].detach().cpu().float().numpy()
            
            # Use Spearman correlation (rank-based, robust to outliers)
            try:
                corr, p_value = spearmanr(col_current, col_next)
                
                # Handle NaN (can occur if all values are identical)
                if np.isnan(corr):
                    # Check if columns are identical
                    if np.allclose(col_current, col_next, atol=1e-10):
                        corr = 1.0
                    else:
                        corr = 0.0
                    p_value = 1.0
                
                correlations.append(float(corr))
                step_pairs.append({
                    "step_from": j,
                    "step_to": j + 1,
                    "correlation": float(corr),
                    "p_value": float(p_value)
                })
                
            except Exception as e:
                # Fallback for edge cases
                correlations.append(0.0)
                step_pairs.append({
                    "step_from": j,
                    "step_to": j + 1,
                    "correlation": 0.0,
                    "p_value": 1.0,
                    "error": str(e)
                })
        
        if not correlations:
            return {
                "applicable": False,
                "reason": "Could not compute any correlations",
                "n_generated": n_generated
            }
        
        mean_corr = float(np.mean(correlations))
        
        return {
            "applicable": True,
            "step_pairs": step_pairs,
            "correlations": correlations,
            "mean_correlation": mean_corr,
            "std_correlation": float(np.std(correlations)),
            "min_correlation": float(np.min(correlations)),
            "max_correlation": float(np.max(correlations)),
            "num_steps": len(correlations),
            "interpretation": SequentialMetrics._interpret_dynamics(mean_corr),
            "evaluation_type": "attribution_dynamics"
        }
    
    @staticmethod
    def _interpret_dynamics(mean_corr: float) -> str:
        """Interpret attribution dynamics score."""
        if mean_corr > 0.8:
            return "High similarity - Attribution patterns remain very similar across tokens"
        elif mean_corr > 0.6:
            return "Moderate similarity - Attribution patterns show some variation"
        elif mean_corr > 0.4:
            return "Diverse patterns - Attribution patterns change noticeably between tokens"
        else:
            return "Highly diverse - Attribution patterns vary significantly (expected for diverse tokens)"
    
    @staticmethod
    def compute_stability(
        attribution_matrices: List[torch.Tensor],
        base_matrix: torch.Tensor,
        base_seed: int = 42
    ) -> Dict[str, Any]:
        """
        Compute stability across multiple runs with different seeds.
        
        For sequential attribution, stability is computed both:
        1. Per-token: For each generated token (column) independently
        2. Aggregate: Summary statistics across all tokens
        
        Args:
            attribution_matrices: List of matrices from different seeds [n_input, n_generated]
            base_matrix: Reference matrix (typically seed=42) [n_input, n_generated]
            base_seed: Seed used for base matrix
            
        Returns:
            Dictionary with per-token and aggregated stability metrics
        """
        if base_matrix.ndim != 2:
            raise ValueError(f"Expected 2D base matrix, got shape {base_matrix.shape}")
        
        n_input, n_generated = base_matrix.shape
        n_seeds = len(attribution_matrices)
        
        if n_seeds == 0:
            return {
                "error": "No attribution matrices provided for stability testing"
            }
        
        # Validate all matrices have same shape
        for i, mat in enumerate(attribution_matrices):
            if mat.shape != base_matrix.shape:
                return {
                    "error": f"Matrix {i} shape {mat.shape} doesn't match base shape {base_matrix.shape}"
                }
        
        per_token_stability = []
        
        for j in range(n_generated):
            # Get column j from all matrices
            base_col = base_matrix[:, j].detach().cpu().float().numpy()
            other_cols = [mat[:, j].detach().cpu().float().numpy() for mat in attribution_matrices]
            
            # Compute correlations with base
            correlations = []
            p_values = []
            for seed_idx, other_col in enumerate(other_cols):
                try:
                    corr, p_val = spearmanr(base_col, other_col)
                    
                    # Handle NaN correlation
                    if np.isnan(corr):
                        if np.allclose(base_col, other_col, atol=1e-10):
                            corr = 1.0
                        else:
                            corr = 0.0
                        p_val = 1.0
                    
                    correlations.append(float(corr))
                    p_values.append(float(p_val))
                    
                except Exception:
                    correlations.append(0.0)
                    p_values.append(1.0)
            
            # Jaccard overlap for top-k tokens
            top_k = min(5, n_input)
            base_top_k = set(np.argsort(np.abs(base_col))[-top_k:].tolist())
            
            jaccard_scores = []
            for other_col in other_cols:
                other_top_k = set(np.argsort(np.abs(other_col))[-top_k:].tolist())
                intersection = len(base_top_k & other_top_k)
                union = len(base_top_k | other_top_k)
                jaccard = intersection / union if union > 0 else 0.0
                jaccard_scores.append(float(jaccard))
            
            # Per-token stability assessment
            min_corr = float(np.min(correlations)) if correlations else 0.0
            min_jaccard = float(np.min(jaccard_scores)) if jaccard_scores else 0.0
            
            per_token_stability.append({
                "token_index": j,
                "correlations": correlations,
                "p_values": p_values,
                "mean_correlation": float(np.mean(correlations)) if correlations else 0.0,
                "std_correlation": float(np.std(correlations)) if correlations else 0.0,
                "min_correlation": min_corr,
                "max_correlation": float(np.max(correlations)) if correlations else 0.0,
                "jaccard_scores": jaccard_scores,
                "mean_jaccard": float(np.mean(jaccard_scores)) if jaccard_scores else 0.0,
                "std_jaccard": float(np.std(jaccard_scores)) if jaccard_scores else 0.0,
                "min_jaccard": min_jaccard,
                "max_jaccard": float(np.max(jaccard_scores)) if jaccard_scores else 0.0,
                "is_stable": min_corr > 0.8 and min_jaccard > 0.7,
                "top_k": top_k
            })
        
        # Aggregate across all tokens
        if per_token_stability:
            all_mean_correlations = [s["mean_correlation"] for s in per_token_stability]
            all_min_correlations = [s["min_correlation"] for s in per_token_stability]
            all_mean_jaccards = [s["mean_jaccard"] for s in per_token_stability]
            all_min_jaccards = [s["min_jaccard"] for s in per_token_stability]
            
            aggregate_stability = {
                "mean_correlation": float(np.mean(all_mean_correlations)),
                "std_correlation": float(np.std(all_mean_correlations)),
                "min_correlation": float(np.min(all_min_correlations)),
                "max_correlation": float(np.max([s["max_correlation"] for s in per_token_stability])),
                "mean_jaccard": float(np.mean(all_mean_jaccards)),
                "std_jaccard": float(np.std(all_mean_jaccards)),
                "min_jaccard": float(np.min(all_min_jaccards)),
                "max_jaccard": float(np.max([s["max_jaccard"] for s in per_token_stability])),
                "is_stable": all(s["is_stable"] for s in per_token_stability),
                "num_stable_tokens": sum(s["is_stable"] for s in per_token_stability),
                "num_unstable_tokens": sum(not s["is_stable"] for s in per_token_stability),
                "stability_rate": sum(s["is_stable"] for s in per_token_stability) / len(per_token_stability)
            }
        else:
            aggregate_stability = {"error": "No per-token stability results"}
        
        return {
            "per_token": per_token_stability,
            "aggregate": aggregate_stability,
            "base_seed": base_seed,
            "num_seeds_tested": n_seeds,
            "matrix_shape": [n_input, n_generated],
            "evaluation_type": "sequential_stability"
        }
    
    @staticmethod
    def compute_loo_correlation(
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        attribution_matrix: torch.Tensor,
        step_metadata: List[Dict[str, Any]],
        tokenizer: Optional[Any] = None,
        batch_size: int = 16
    ) -> Dict[str, Any]:
        """
        Compute Leave-One-Out correlation for sequential attribution.
        
        For each generated token, computes LOO importance by masking each input
        token and measuring the effect on the prediction of that generated token.
        
        CRITICAL: Only perturbs INPUT tokens. Generated tokens are kept fixed
        to maintain the generation trajectory.
        
        Args:
            model: PyTorch model
            inputs: Original model inputs (input_ids, attention_mask, etc.)
            attribution_matrix: Attribution matrix [n_input, n_generated]
            step_metadata: Metadata for each generation step
            tokenizer: Tokenizer (for mask token)
            batch_size: Batch size for efficient processing
            
        Returns:
            Dictionary with per-token and aggregated LOO correlation results
        """
        if attribution_matrix.ndim != 2:
            raise ValueError(f"Expected 2D attribution matrix, got shape {attribution_matrix.shape}")
        
        n_input, n_generated = attribution_matrix.shape
        device = next(model.parameters()).device
        
        # Ensure inputs are on correct device
        inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        
        # Get mask token ID
        mask_token_id = 0  # Default fallback
        if tokenizer is not None:
            if hasattr(tokenizer, 'mask_token_id') and tokenizer.mask_token_id is not None:
                mask_token_id = tokenizer.mask_token_id
            elif hasattr(tokenizer, 'unk_token_id') and tokenizer.unk_token_id is not None:
                mask_token_id = tokenizer.unk_token_id
            elif hasattr(tokenizer, 'pad_token_id') and tokenizer.pad_token_id is not None:
                mask_token_id = tokenizer.pad_token_id
        
        per_token_loo = []
        
        model.eval()
        
        for j in range(n_generated):
            step_info = step_metadata[j]
            target_token_id = step_info.get("token_id")
            
            if target_token_id is None:
                per_token_loo.append({
                    "token_index": j,
                    "error": "Missing token_id in step metadata"
                })
                continue
            
            # Build context for this generation step
            # Context = original inputs + generated tokens up to step j-1
            # CRITICAL: Filter out None token_ids (shouldn't happen, but be defensive)
            generated_so_far = [
                step_metadata[k]["token_id"] 
                for k in range(j) 
                if step_metadata[k].get("token_id") is not None
            ]
            
            # Validate we got all expected tokens
            if len(generated_so_far) != j:
                per_token_loo.append({
                    "token_index": j,
                    "error": f"Missing token_ids in previous steps (expected {j}, got {len(generated_so_far)})"
                })
                continue
            
            if generated_so_far:
                gen_tensor = torch.tensor(
                    generated_so_far, 
                    device=device, 
                    dtype=inputs["input_ids"].dtype
                ).unsqueeze(0)
                full_input_ids = torch.cat([inputs["input_ids"], gen_tensor], dim=1)
                
                if "attention_mask" in inputs:
                    gen_mask = torch.ones(
                        (1, len(generated_so_far)), 
                        device=device,
                        dtype=inputs["attention_mask"].dtype
                    )
                    full_attention_mask = torch.cat([inputs["attention_mask"], gen_mask], dim=1)
                else:
                    full_attention_mask = torch.ones_like(full_input_ids)
            else:
                full_input_ids = inputs["input_ids"]
                full_attention_mask = inputs.get("attention_mask", torch.ones_like(full_input_ids))
            
            # Get original prediction score
            with torch.no_grad():
                full_inputs = {
                    "input_ids": full_input_ids,
                    "attention_mask": full_attention_mask
                }
                outputs = model(**full_inputs)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                original_score = logits[0, -1, target_token_id].item()
            
            # Compute LOO scores for INPUT tokens only (not generated tokens)
            loo_scores = []
            
            # Process in batches for efficiency
            for start_idx in range(0, n_input, batch_size):
                end_idx = min(start_idx + batch_size, n_input)
                batch_indices = list(range(start_idx, end_idx))
                
                batch_scores = []
                
                for input_idx in batch_indices:
                    # Create perturbed inputs (mask only INPUT token)
                    perturbed_input_ids = inputs["input_ids"].clone()
                    perturbed_input_ids[0, input_idx] = mask_token_id
                    
                    # Rebuild full context with same generated tokens
                    if generated_so_far:
                        perturbed_full = torch.cat([perturbed_input_ids, gen_tensor], dim=1)
                    else:
                        perturbed_full = perturbed_input_ids
                    
                    # Get perturbed score
                    with torch.no_grad():
                        perturbed_inputs = {
                            "input_ids": perturbed_full,
                            "attention_mask": full_attention_mask
                        }
                        outputs = model(**perturbed_inputs)
                        logits = outputs.logits if hasattr(outputs, "logits") else outputs
                        perturbed_score = logits[0, -1, target_token_id].item()
                    
                    # LOO importance = original - perturbed
                    loo_importance = original_score - perturbed_score
                    batch_scores.append(loo_importance)
                
                loo_scores.extend(batch_scores)
            
            # Compute correlation with attribution scores
            attribution_scores = attribution_matrix[:, j].detach().cpu().float().numpy()
            loo_scores_array = np.array(loo_scores)
            
            try:
                # Use absolute values for correlation (magnitude comparison)
                correlation, p_value = spearmanr(np.abs(attribution_scores), np.abs(loo_scores_array))
                
                if np.isnan(correlation):
                    correlation = 0.0
                    p_value = 1.0
                
                per_token_loo.append({
                    "token_index": j,
                    "token_id": target_token_id,
                    "token_text": step_info.get("token_text", ""),
                    "loo_scores": loo_scores,
                    "attribution_scores": attribution_scores.tolist(),
                    "correlation": float(correlation),
                    "p_value": float(p_value),
                    "original_score": original_score,
                    "num_features": n_input
                })
                
            except Exception as e:
                per_token_loo.append({
                    "token_index": j,
                    "token_id": target_token_id,
                    "error": f"Correlation computation failed: {str(e)}"
                })
        
        # Aggregate results
        valid_results = [r for r in per_token_loo if "correlation" in r]
        
        if valid_results:
            correlations = [r["correlation"] for r in valid_results]
            p_values = [r["p_value"] for r in valid_results]
            
            aggregate_loo = {
                "mean_correlation": float(np.mean(correlations)),
                "std_correlation": float(np.std(correlations)),
                "min_correlation": float(np.min(correlations)),
                "max_correlation": float(np.max(correlations)),
                "mean_p_value": float(np.mean(p_values)),
                "num_significant": sum(p < 0.05 for p in p_values),
                "significance_rate": sum(p < 0.05 for p in p_values) / len(p_values),
                "num_valid_tokens": len(valid_results),
                "num_failed_tokens": len(per_token_loo) - len(valid_results)
            }
        else:
            aggregate_loo = {
                "error": "No valid LOO correlations computed",
                "num_failed_tokens": len(per_token_loo)
            }
        
        return {
            "per_token": per_token_loo,
            "aggregate": aggregate_loo,
            "matrix_shape": [n_input, n_generated],
            "mask_token_id": mask_token_id,
            "evaluation_type": "sequential_loo_correlation"
        }


# Method-agnostic helper functions for easy integration with other attribution methods

def create_method_agnostic_evaluator(
    method_factory: Callable[[], Any],
    model: nn.Module,
    inputs: Dict[str, torch.Tensor],
    tokenizer: Any,
    generation_config: Any
) -> Callable[[], Dict[str, Any]]:
    """
    Create a method-agnostic evaluator function for sequential attribution.
    
    This function returns a callable that can be used with any attribution method
    to generate sequential attribution results for evaluation.
    
    Args:
        method_factory: Function that returns a new method instance
        model: PyTorch model
        inputs: Model inputs
        tokenizer: Tokenizer
        generation_config: GenerationConfig object
        
    Returns:
        Callable that returns sequential attribution results
        
    Example:
        >>> evaluator = create_method_agnostic_evaluator(
        ...     lambda: LRPMethod(),
        ...     model, inputs, tokenizer, gen_config
        ... )
        >>> results = evaluator()  # Can be called multiple times with different seeds
    """
    def run_sequential_attribution():
        from interpsuite.core.run import ExplanationRun
        from interpsuite.core.target import MaxLogitTarget
        
        method = method_factory()
        
        run = ExplanationRun(
            model=model,
            inputs=inputs,
            target_spec=MaxLogitTarget(),
            method=method,
            task_type="generation",
            tokenizer=tokenizer,
            generation_config=generation_config
        )
        
        return run.execute()
    
    return run_sequential_attribution


def run_comprehensive_sequential_evaluation(
    method_factory: Callable[[], Any],
    model: nn.Module,
    inputs: Dict[str, torch.Tensor],
    tokenizer: Any,
    generation_config: Any,
    evaluation_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Run comprehensive evaluation for sequential attribution with any method.
    
    This is a convenience function that handles the entire evaluation pipeline
    for sequential attribution, making it easy to evaluate any attribution method.
    
    Args:
        method_factory: Function that returns a new method instance
        model: PyTorch model
        inputs: Model inputs
        tokenizer: Tokenizer
        generation_config: GenerationConfig object
        evaluation_config: Optional evaluation configuration following standard structure
        
    Returns:
        Dictionary with comprehensive evaluation results
        
    Example:
        ```python
        # Evaluate LRP
        lrp_results = run_comprehensive_sequential_evaluation(
            lambda: LRPMethod(),
            model, inputs, tokenizer, gen_config,
        )

        # Evaluate Integrated Gradients
        ig_results = run_comprehensive_sequential_evaluation(
            lambda: IntegratedGradients(),
            model, inputs, tokenizer, gen_config,
        )
        ```
    """
    if evaluation_config is None:
        # Default evaluation configuration following standard structure
        evaluation_config = {
            "sanity_checks": {
                "numeric_validity": True,
                "sensitivity": True,
                "conservation": True
            },
            "faithfulness": {
                "loo_correlation": False,        # Disabled by default (expensive)
                "deletion_curve": False,         # Not applicable
                "insertion_curve": False,        # Not applicable
                "loo_batch_size": 16
            },
            "dynamics": {
                "attribution_dynamics": True     # How patterns evolve during generation
            },
            "stability": {
                "enabled": True,
                "num_seeds": 3,
                "base_seed": 42
            }
        }
    
    # Create evaluator function
    evaluator = create_method_agnostic_evaluator(
        method_factory, model, inputs, tokenizer, generation_config
    )
    
    # Run base evaluation
    base_results = evaluator()
    
    # Import evaluation functions
    from interpsuite.evaluation.run_metrics import run_sequential_evaluation
    
    # Run comprehensive evaluation
    metrics = run_sequential_evaluation(
        result=base_results,
        model=model,
        inputs=inputs,
        task_type="generation",
        evaluation_config=evaluation_config,
        tokenizer=tokenizer,
        randomization_config={"method_fn": method_factory}
    )
    
    return {
        "results": base_results,
        "metrics": metrics,
        "method_name": method_factory().name if hasattr(method_factory(), 'name') else "unknown"
    }