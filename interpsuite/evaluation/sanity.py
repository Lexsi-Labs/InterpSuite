"""
Sanity checks for attribution quality.

Provides automated checks for:
- Numeric validity (NaN/Inf detection)
- Sensitivity (non-trivial attributions)
- Randomization test (Adebayo et al.)
"""

from typing import Dict, Any, Optional, Callable, Union

import numpy as np
import torch
import torch.nn as nn


class SanityMetrics:
    """
    Automated sanity checks for attributions.
    
    These checks help ensure that explanations are meaningful
    and not artifacts of numerical issues or trivial behavior.
    
    All checks are static methods that can be called independently.
    
    Example:
        >>> checks = SanityMetrics.check_numeric_validity(relevance)
        >>> if checks["has_nan"]:
        ...     print("Warning: Attribution contains NaN values!")
    """
    
    @staticmethod
    def check_numeric_validity(
        relevance: Union[np.ndarray, torch.Tensor],
        name: str = "relevance"
    ) -> Dict[str, Any]:
        """
        Check for NaN, Inf, and compute basic statistics.
        
        Args:
            relevance: Attribution scores (any shape)
            name: Name for logging purposes
            
        Returns:
            Dictionary with:
                - has_nan: True if any NaN values
                - has_inf: True if any Inf values
                - min, max, mean, std: Basic statistics
                - range: Max - min
                - all_valid: True if no NaN/Inf
        """
        # Convert to numpy if tensor
        if isinstance(relevance, torch.Tensor):
            # Convert bfloat16 to float32 for numpy compatibility
            if relevance.dtype == torch.bfloat16:
                relevance = relevance.float()
            relevance = relevance.detach().cpu().numpy()
        
        relevance_flat = relevance.flatten()
        
        has_nan = bool(np.isnan(relevance_flat).any())
        has_inf = bool(np.isinf(relevance_flat).any())
        
        # Compute stats, handling NaN/Inf safely
        if has_nan or has_inf:
            # Filter out NaN/Inf for stats
            valid_values = relevance_flat[np.isfinite(relevance_flat)]
            if len(valid_values) == 0:
                return {
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "min": float("nan"),
                    "max": float("nan"),
                    "mean": float("nan"),
                    "std": float("nan"),
                    "range": float("nan"),
                    "all_valid": False,
                }
            stats_array = valid_values
        else:
            stats_array = relevance_flat
        
        return {
            "has_nan": has_nan,
            "has_inf": has_inf,
            "min": float(stats_array.min()),
            "max": float(stats_array.max()),
            "mean": float(stats_array.mean()),
            "std": float(stats_array.std()),
            "range": float(stats_array.max() - stats_array.min()),
            "all_valid": not has_nan and not has_inf,
            # Shape and dtype recorded for audit — useful for catching bfloat16 precision
            # issues or unexpected output dimensions.
            "shape": list(relevance.shape),
            "dtype": str(relevance.dtype),
        }
    
    @staticmethod
    def check_sensitivity(
        relevance: Union[np.ndarray, torch.Tensor],
        sparsity_threshold: float = 0.05,
        variance_threshold: float = 1e-8
    ) -> Dict[str, Any]:
        """
        Check if attribution is non-trivial.
        
        Rejects attributions that are:
        - All zeros
        - Constant across tokens
        - Too sparse (< threshold% non-zero)
        
        Args:
            relevance: Attribution scores
            sparsity_threshold: Minimum fraction of non-zero values
            variance_threshold: Minimum variance to not be "constant"
            
        Returns:
            Dictionary with check results
        """
        if isinstance(relevance, torch.Tensor):
            # Convert bfloat16 to float32 for numpy compatibility
            if relevance.dtype == torch.bfloat16:
                relevance = relevance.float()
            relevance = relevance.detach().cpu().numpy()
        
        relevance_flat = relevance.flatten()
        
        # Check all zeros
        is_all_zeros = np.allclose(relevance_flat, 0)
        
        # Check constant
        variance = float(np.var(relevance_flat))
        is_constant = variance < variance_threshold
        
        # Check sparsity
        non_zero_ratio = float((np.abs(relevance_flat) > 1e-10).mean())
        is_too_sparse = non_zero_ratio < sparsity_threshold
        
        passed = not is_all_zeros and not is_constant and not is_too_sparse
        
        return {
            "passed": passed,
            "is_all_zeros": is_all_zeros,
            "is_constant": is_constant,
            "is_too_sparse": is_too_sparse,
            "variance": variance,
            "non_zero_ratio": non_zero_ratio,
        }
    
    @staticmethod
    def check_randomization(
        model_class: Callable[[], nn.Module],
        model_name: str,
        inputs: Dict[str, torch.Tensor],
        method_fn: Callable[[nn.Module, Dict[str, torch.Tensor]], np.ndarray],
        correlation_threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Adebayo et al. randomization sanity check.
        
        Explanations should degrade (low correlation) when model 
        weights are randomized. If correlation remains high, the
        method may not be capturing meaningful learned features.
        
        Args:
            model_class: Callable that returns a new model instance
            model_name: Model name for loading
            inputs: Dictionary of model inputs (input_ids, pixel_values, etc.)
            method_fn: Function(model, inputs) -> relevance
            correlation_threshold: Threshold for "degraded" (default 0.5)
            
        Returns:
            Dictionary with:
                - correlation: Correlation between original and random
                - degraded: True if correlation < threshold (good)
                - interpretation: Human-readable result
        """
        # Determine device from inputs
        if "input_ids" in inputs:
            device = inputs["input_ids"].device
        elif "pixel_values" in inputs:
            device = inputs["pixel_values"].device
        else:
            device = "cpu"
        
        # Get original explanation
        try:
            original_model = model_class(model_name)
        except TypeError:
            original_model = model_class() # Fallback if factory doesn't take name
            
        original_model = original_model.to(device).eval()
        original_relevance = method_fn(original_model, inputs)
        
        # Randomize model weights
        try:
            random_model = model_class(model_name)
        except TypeError:
            random_model = model_class()
        random_model = random_model.to(device)
        for param in random_model.parameters():
            if param.requires_grad:
                start_std = param.data.std().item()
                param.data = torch.randn_like(param.data) * (start_std if start_std > 0 else 0.02)
        random_model.eval()
        
        # Get randomized explanation
        random_relevance = method_fn(random_model, inputs)
        
        # Compute correlation
        orig_flat = original_relevance.flatten()
        rand_flat = random_relevance.flatten()
        
        # Handle edge cases
        if len(orig_flat) == 0 or np.std(orig_flat) < 1e-10 or np.std(rand_flat) < 1e-10:
            correlation = 0.0
        else:
            correlation = float(np.corrcoef(orig_flat, rand_flat)[0, 1])
            if np.isnan(correlation):
                correlation = 0.0
        
        degraded = abs(correlation) < correlation_threshold
        
        return {
            "correlation": correlation,
            "degraded": degraded,
            "threshold": correlation_threshold,
            "interpretation": (
                "PASSED: Explanation degrades with random weights (good)"
                if degraded else
                "FAILED: Explanation does not degrade with random weights (suspicious)"
            ),
        }
