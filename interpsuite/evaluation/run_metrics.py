"""
Evaluation runner: runs sanity and faithfulness checks from config and returns
a metrics dict suitable for RunManifest.metrics.

Called by CLI and run_golden after execute() when evaluation is enabled.
"""

from typing import Dict, Any, Optional

import torch
import numpy as np

from interpsuite.core.modality import normalize_task_name


def _eval_ok(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Successful metric: status ok plus metric-specific keys (JSON-serializable)."""
    out: Dict[str, Any] = {"status": "ok"}
    out.update(payload)
    return out


def _ranking_relevance(canonical, values_tensor, ranking: str):
    """
    The scores the deletion / insertion curves should rank, and which view they are ("signed" or "magnitude").

    canonical.values is the default view, which for gradient methods on images (IG, Gradient x Input) is a
    magnitude (|.| summed over channels). ranking="signed" must rank the signed scores, so the signed view is used
    when it exists. Saliency has no signed view (it is a sensitivity, never negative), and there both rankings are
    the same; outputs without views (DLBacktrace) keep their default values. The view used is returned so the
    result can say what was ranked.
    """
    prov = getattr(canonical, "provenance", None) or {}
    default_view = prov.get("default_view", "default")
    if ranking != "signed" or values_tensor is None:
        return values_tensor, default_view
    try:
        signed = canonical_values_for_evaluation(canonical, batch_idx=0, view="signed")
    except (AttributeError, IndexError, TypeError, ValueError):   # no views (e.g. a plain object with .values)
        signed = None
    if signed is None:
        return values_tensor, default_view
    return signed, "signed"


def _with_view(curve: Dict[str, Any], ranking_view: str) -> Dict[str, Any]:
    out = dict(curve)
    out["ranking_view"] = ranking_view
    return out


def _eval_failed(error: str) -> Dict[str, Any]:
    return {"status": "failed", "error": error}


def _eval_skipped(reason: str) -> Dict[str, Any]:
    return {"status": "skipped", "reason": reason}


def _wrap_sequential_stability(stability_results: Dict[str, Any]) -> Dict[str, Any]:
    """Sequential stability returns either a full metrics dict or a bare error dict."""
    if "error" in stability_results and "num_seeds_tested" not in stability_results:
        return _eval_failed(str(stability_results["error"]))
    return _eval_ok(dict(stability_results))
from interpsuite.evaluation.sanity import SanityMetrics
from interpsuite.evaluation.faithfulness import FaithfulnessMetrics
from interpsuite.evaluation.stability import StabilityMetrics
from interpsuite.evaluation.sequential_metrics import SequentialMetrics
from interpsuite.utils.seeding import set_seed
from interpsuite.utils.canonical_values import canonical_values_for_evaluation


def run_evaluation(
    result: Dict[str, Any],
    model: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
    task_type: str,
    evaluation_config: Optional[Dict[str, Any]] = None,
    *,
    tokenizer: Optional[Any] = None,
    randomization_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run requested sanity and faithfulness checks and return a metrics dict.

    Args:
        result: Dict from ExplanationRun.execute() with keys "raw", "canonical".
        model: The model used for the run (for faithfulness and randomization).
        inputs: The inputs dict (for faithfulness and randomization).
        task_type: Canonical task type (e.g. "text-classification", "generation").
        evaluation_config: Config aligned with YAML: optional "sanity_checks" with
            numeric_validity, sensitivity, randomization (bool);
            optional "faithfulness" with deletion_curve, insertion_curve, loo_correlation (bool),
            deletion_steps, insertion_steps (int); ranking ("abs" or "signed", default "abs") and
            topk_bins (list of fractions, default ERASER 0.01/0.05/0.10/0.20/0.50) for the deletion and
            insertion curves (see FaithfulnessMetrics);
            optional "stability" with enabled, num_seeds, base_seed.
        tokenizer: Optional tokenizer for text faithfulness (pad_token_id).
        randomization_config: Optional {"model_name": str, "method_key": str} to run
            randomization check (expensive); only used when sanity_checks.randomization is True.

    Returns:
        Nested dict for RunManifest.metrics: sanity.*, faithfulness.*, stability.*.
        JSON-serializable. Empty dict if evaluation_config is missing or no checks enabled.
    """
    if not evaluation_config:
        return {}

    sanity_cfg = evaluation_config.get("sanity_checks") or {}
    faithfulness_cfg = evaluation_config.get("faithfulness") or {}
    stability_cfg = evaluation_config.get("stability") or {}
    
    canonical = result.get("canonical")
    if canonical is None:
        return {}

    metrics: Dict[str, Any] = {}
    task_canonical = normalize_task_name(task_type)
    is_generation = task_canonical == "generation"

    # Check if this is sequential attribution
    raw = result.get("raw")
    is_sequential = raw.metadata.get("sequential_attribution", False) if raw else False
    
    # Route to sequential evaluation if applicable
    if is_sequential:
        return run_sequential_evaluation(
            result=result,
            model=model,
            inputs=inputs,
            task_type=task_type,
            evaluation_config=evaluation_config,
            tokenizer=tokenizer,
            randomization_config=randomization_config
        )

    # Relevance tensor: unified path for tensor vs legacy DLBacktrace list-of-dicts
    try:
        values_tensor = canonical_values_for_evaluation(canonical, batch_idx=0)
    except (IndexError, TypeError, ValueError) as e:
        values_tensor = None
        _unreadable = f"{type(e).__name__}: {e}"
    else:
        _unreadable = "the canonical output has no values that can be read" if values_tensor is None else None
    if values_tensor is None:
        # Every metric below needs these values. Mark the requested ones as failed, so none is silently left out.
        _reason = f"canonical values could not be read for evaluation: {_unreadable}"
        for _key in ("numeric_validity", "sensitivity"):
            if sanity_cfg.get(_key, False):
                metrics.setdefault("sanity", {})[_key] = _eval_failed(_reason)
        for _key in ("deletion_curve", "insertion_curve", "loo_correlation"):
            if faithfulness_cfg.get(_key, False) and not (is_generation and _key != "loo_correlation"):
                metrics.setdefault("faithfulness", {})[_key] = _eval_failed(_reason)
        if stability_cfg.get("enabled", False):
            metrics["stability"] = _eval_failed(_reason)

    # --- Sanity: numeric validity ---
    if sanity_cfg.get("numeric_validity", False) and values_tensor is not None:
        try:
            metrics.setdefault("sanity", {})["numeric_validity"] = _eval_ok(
                SanityMetrics.check_numeric_validity(values_tensor, name="canonical")
            )
        except Exception as e:
            metrics.setdefault("sanity", {})["numeric_validity"] = _eval_failed(str(e))

    # --- Sanity: sensitivity ---
    if sanity_cfg.get("sensitivity", False) and values_tensor is not None:
        try:
            metrics.setdefault("sanity", {})["sensitivity"] = _eval_ok(
                SanityMetrics.check_sensitivity(values_tensor)
            )
        except Exception as e:
            metrics.setdefault("sanity", {})["sensitivity"] = _eval_failed(str(e))

    # --- Faithfulness: deletion/insertion (classification only) ---
    if not is_generation and values_tensor is not None:
        deletion_steps = faithfulness_cfg.get("deletion_steps", 10)
        insertion_steps = faithfulness_cfg.get("insertion_steps", 10)
        # Passed to FaithfulnessMetrics so the YAML / evaluation_config can choose them.
        ranking = faithfulness_cfg.get("ranking", "abs")
        curve_kwargs = {"ranking": ranking}
        if faithfulness_cfg.get("topk_bins") is not None:
            curve_kwargs["bins"] = tuple(float(k) for k in faithfulness_cfg["topk_bins"])
        curve_relevance, ranking_view = _ranking_relevance(canonical, values_tensor, ranking)
        if faithfulness_cfg.get("deletion_curve", False):  # ← Fixed: use faithfulness_cfg
            try:
                metrics.setdefault("faithfulness", {})["deletion_curve"] = _eval_ok(
                    _with_view(FaithfulnessMetrics.deletion_curve(
                        model=model,
                        inputs=inputs,
                        relevance=curve_relevance,
                        steps=deletion_steps,
                        batch_idx=0,
                        tokenizer=tokenizer,
                        **curve_kwargs,
                    ), ranking_view)
                )
            except Exception as e:
                metrics.setdefault("faithfulness", {})["deletion_curve"] = _eval_failed(str(e))
        if faithfulness_cfg.get("insertion_curve", False):  # ← Fixed: use faithfulness_cfg
            try:
                metrics.setdefault("faithfulness", {})["insertion_curve"] = _eval_ok(
                    _with_view(FaithfulnessMetrics.insertion_curve(
                        model=model,
                        inputs=inputs,
                        relevance=curve_relevance,
                        steps=insertion_steps,
                        batch_idx=0,
                        tokenizer=tokenizer,
                        **curve_kwargs,
                    ), ranking_view)
                )
            except Exception as e:
                metrics.setdefault("faithfulness", {})["insertion_curve"] = _eval_failed(str(e))
    
    # --- Faithfulness: LOO correlation (works for all task types) ---
    if faithfulness_cfg.get("loo_correlation", False) and values_tensor is not None:
        try:
            task_type_for_loo = "generation" if is_generation else "classification"
            
            # For vision tasks, use patch-level analysis
            patch_size = 14  # Default for 224x224 images (16x16 patches)
            if faithfulness_cfg.get("loo_patch_size"):
                patch_size = faithfulness_cfg["loo_patch_size"]
            
            metrics.setdefault("faithfulness", {})["loo_correlation"] = _eval_ok(
                FaithfulnessMetrics.loo_correlation(
                    model=model,
                    inputs=inputs,
                    relevance=values_tensor,
                    batch_idx=0,
                    tokenizer=tokenizer,
                    batch_size=faithfulness_cfg.get("loo_batch_size", 16),
                    task_type=task_type_for_loo,
                    patch_size=patch_size,
                )
            )
        except Exception as e:
            metrics.setdefault("faithfulness", {})["loo_correlation"] = _eval_failed(str(e))

    # --- Stability: seed stability (NEW) ---
    if stability_cfg.get("enabled", False) and values_tensor is not None:
        try:
            num_seeds = stability_cfg.get("num_seeds", 3)
            base_seed = stability_cfg.get("base_seed", 42)
            
            # Get the method from result metadata or randomization_config
            method_fn = None
            if randomization_config and "method_fn" in randomization_config:
                method_fn = randomization_config["method_fn"]
            
            if method_fn is not None:
                stability_results = run_stability_check(
                    model=model,
                    inputs=inputs,
                    method_fn=method_fn,
                    num_seeds=num_seeds,
                    base_seed=base_seed,
                    original_canonical=canonical
                )
                if isinstance(stability_results, dict) and "error" in stability_results:
                    metrics["stability"] = _eval_failed(str(stability_results["error"]))
                else:
                    metrics["stability"] = _eval_ok(dict(stability_results))
            else:
                metrics["stability"] = _eval_failed(
                    "Stability check requires method_fn in randomization_config"
                )
        except Exception as e:
            metrics["stability"] = _eval_failed(str(e))

    # --- Sanity: randomization (expensive; only when caller provides model_loader + method_fn) ---
    # Caller (CLI/run_golden) must pass randomization_config with model_name, model_loader (model_name -> model), method_fn (model, inputs -> np.ndarray).
    if sanity_cfg.get("randomization", False) and randomization_config:
        model_name = randomization_config.get("model_name")
        model_loader = randomization_config.get("model_loader")
        method_fn = randomization_config.get("method_fn")
        if model_name and callable(model_loader) and callable(method_fn):
            try:
                import numpy as np

                def model_class():
                    return model_loader(model_name)

                def method_fn_wrapper(m, inp):
                    out = method_fn(m, inp)
                    if out is None:
                        return np.zeros(1)
                    return out

                metrics.setdefault("sanity", {})["randomization"] = _eval_ok(
                    SanityMetrics.check_randomization(
                        model_class=model_class,
                        model_name=model_name,
                        inputs=inputs,
                        method_fn=method_fn_wrapper,
                    )
                )
            except Exception as e:
                metrics.setdefault("sanity", {})["randomization"] = _eval_failed(str(e))

    return metrics


def run_stability_check(
    model: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
    method_fn: callable,
    num_seeds: int = 3,
    base_seed: int = 42,
    original_canonical: Any = None
) -> Dict[str, Any]:
    """
    Run stability check by comparing attributions across different seeds.
    
    Args:
        model: PyTorch model
        inputs: Model inputs
        method_fn: Function(model, inputs) -> CanonicalOutput
        num_seeds: Number of different seeds to test
        base_seed: Base seed value
        original_canonical: Original canonical output to compare against
        
    Returns:
        Dictionary with stability metrics
    """
    # Store original seed state
    original_state = torch.get_rng_state()
    original_np_state = np.random.get_state()
    
    try:
        correlations = []
        jaccard_overlaps = []
        
        # Use original result as reference if available
        if original_canonical is not None:
            reference_canonical = original_canonical
        else:
            # Generate reference with base seed
            set_seed(base_seed)
            reference_canonical = method_fn(model, inputs)
        
        # Test with different seeds
        for i in range(1, num_seeds + 1):
            test_seed = base_seed + i * 100  # Spread seeds apart
            set_seed(test_seed)
            
            try:
                # Generate attribution with different seed
                test_canonical = method_fn(model, inputs)
                
                # Compare using StabilityMetrics
                comparison = StabilityMetrics.compare_runs(
                    reference_canonical, 
                    test_canonical,
                    top_k_percent=0.1
                )
                
                correlations.append(comparison["pearson_correlation"])
                jaccard_overlaps.append(comparison["top_k_jaccard_overlap"])
            except Exception:
                # Skip this seed — don't let one failure kill the whole check
                continue
        
        # If all seed runs failed, return a clear error rather than crashing on np.min([])
        if not correlations:
            return {
                "error": (
                    "All stability seed runs failed. "
                    "This can happen when the method is non-rerunnable (e.g. DLBacktrace "
                    "re-traces the model on each call and may fail on subsequent runs). "
                    "Stability analysis is not applicable for this method/input combination."
                )
            }
        
        # Compute aggregate statistics
        mean_correlation = float(np.mean(correlations))
        std_correlation = float(np.std(correlations))
        min_correlation = float(np.min(correlations))
        
        mean_jaccard = float(np.mean(jaccard_overlaps))
        std_jaccard = float(np.std(jaccard_overlaps))
        min_jaccard = float(np.min(jaccard_overlaps))
        
        # Stability assessment
        is_stable = min_correlation > 0.8 and min_jaccard > 0.7
        
        return {
            "num_seeds_tested": num_seeds,
            "base_seed": base_seed,
            "correlations": correlations,
            "jaccard_overlaps": jaccard_overlaps,
            "mean_correlation": mean_correlation,
            "std_correlation": std_correlation,
            "min_correlation": min_correlation,
            "mean_jaccard": mean_jaccard,
            "std_jaccard": std_jaccard,
            "min_jaccard": min_jaccard,
            "is_stable": is_stable,
            "interpretation": (
                f"Stable across {num_seeds} seeds (min_corr={min_correlation:.3f}, min_jaccard={min_jaccard:.3f})"
                if is_stable else
                f"Unstable across {num_seeds} seeds (min_corr={min_correlation:.3f}, min_jaccard={min_jaccard:.3f})"
            )
        }
        
    finally:
        # Restore original seed state
        torch.set_rng_state(original_state)
        np.random.set_state(original_np_state)



def run_sequential_evaluation(
    result: Dict[str, Any],
    model: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
    task_type: str,
    evaluation_config: Optional[Dict[str, Any]] = None,
    *,
    tokenizer: Optional[Any] = None,
    randomization_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run evaluation for sequential attribution (multi-token generation).
    
    Sequential attribution produces a matrix [n_input, n_generated] where each
    column represents attributions for one generated token.
    
    Follows standard evaluation structure:
    - sanity_checks: Per-token and aggregated (numeric validity, sensitivity, conservation)
    - faithfulness: LOO correlation (optional)
    - dynamics: Attribution dynamics (how patterns evolve during generation)
    - stability: Per-token and aggregated stability across seeds
    
    Note: Deletion/insertion curves are NOT applicable for sequential attribution
    because perturbing inputs changes the generation trajectory.
    
    Args:
        result: Dict from ExplanationRun.execute() with "raw" and "canonical"
        model: PyTorch model
        inputs: Model inputs
        task_type: Task type (should be "generation")
        evaluation_config: Evaluation configuration dict following standard structure
        tokenizer: Tokenizer (required for sequential attribution)
        randomization_config: Config for stability testing (contains method_fn)
        
    Returns:
        Dictionary with sequential evaluation metrics following standard structure
    """
    if not evaluation_config:
        return {}
    
    raw = result.get("raw")
    canonical = result.get("canonical")
    
    if raw is None or canonical is None:
        return _eval_failed("Missing raw or canonical output")
    
    # Extract sequential attribution data
    attribution_matrix = canonical.values  # [n_input, n_generated]
    
    # Try to get step_metadata from raw.metadata first, then from canonical.provenance
    step_metadata = raw.metadata.get("step_metadata", [])
    if not step_metadata and hasattr(canonical, 'provenance'):
        step_metadata = canonical.provenance.get("step_metadata", [])
    
    if not isinstance(attribution_matrix, torch.Tensor):
        return _eval_failed("Expected tensor attribution matrix")
    
    if attribution_matrix.ndim != 2:
        return _eval_failed(f"Expected 2D matrix, got shape {attribution_matrix.shape}")
    
    metrics: Dict[str, Any] = {}
    
    # Extract config sections following standard structure
    sanity_cfg = evaluation_config.get("sanity_checks") or {}
    faithfulness_cfg = evaluation_config.get("faithfulness") or {}
    dynamics_cfg = evaluation_config.get("dynamics") or {}
    stability_cfg = evaluation_config.get("stability") or {}
    
    # --- SANITY CHECKS (per-token + aggregate) ---
    if (sanity_cfg.get("numeric_validity") or 
        sanity_cfg.get("sensitivity") or 
        sanity_cfg.get("conservation")):
        try:
            sanity_results = SequentialMetrics.compute_sanity_checks(
                attribution_matrix=attribution_matrix,
                step_metadata=step_metadata
            )
            metrics["sanity"] = _eval_ok(sanity_results)
        except Exception as e:
            metrics["sanity"] = _eval_failed(str(e))
    
    # --- DYNAMICS METRICS ---
    
    # Attribution Dynamics (sequential-specific: how patterns evolve during generation)
    if dynamics_cfg.get("attribution_dynamics", True):  # Enabled by default
        try:
            dynamics_results = SequentialMetrics.compute_attribution_dynamics(
                attribution_matrix=attribution_matrix
            )
            metrics.setdefault("dynamics", {})["attribution_dynamics"] = _eval_ok(dynamics_results)
        except Exception as e:
            metrics.setdefault("dynamics", {})["attribution_dynamics"] = _eval_failed(str(e))
    
    # LOO Correlation (optional, expensive)
    if faithfulness_cfg.get("loo_correlation", False):
        try:
            batch_size = faithfulness_cfg.get("loo_batch_size", 16)
            
            if tokenizer is not None:
                loo_results = SequentialMetrics.compute_loo_correlation(
                    model=model,
                    inputs=inputs,
                    attribution_matrix=attribution_matrix,
                    step_metadata=step_metadata,
                    tokenizer=tokenizer,
                    batch_size=batch_size
                )
                metrics.setdefault("faithfulness", {})["loo_correlation"] = _eval_ok(loo_results)
            else:
                metrics.setdefault("faithfulness", {})["loo_correlation"] = _eval_failed(
                    "LOO correlation requires tokenizer"
                )
        except Exception as e:
            metrics.setdefault("faithfulness", {})["loo_correlation"] = _eval_failed(str(e))
    
    # Note about inapplicable faithfulness metrics
    if faithfulness_cfg.get("deletion_curve") or faithfulness_cfg.get("insertion_curve"):
        metrics.setdefault("faithfulness", {})["deletion_insertion"] = _eval_skipped(
            "Not applicable for sequential attribution (would change generation trajectory)"
        )
    
    # --- STABILITY (per-token + aggregate) ---
    if stability_cfg.get("enabled", False):
        try:
            num_seeds = stability_cfg.get("num_seeds", 3)
            base_seed = stability_cfg.get("base_seed", 42)
            
            # Get method function for re-running with different seeds
            method_fn = None
            if randomization_config and "method_fn" in randomization_config:
                method_fn = randomization_config["method_fn"]
            
            if method_fn is not None and tokenizer is not None:
                # CRITICAL FIX: Detect if method_fn is a factory function or explanation function
                # For sequential attribution, we need a method factory function
                try:
                    # Test if method_fn is a factory function by calling it
                    test_result = method_fn()
                    
                    # Check if it returns a method instance (has required method attributes)
                    if hasattr(test_result, 'name') and hasattr(test_result, 'explain'):
                        # This is a method factory - use directly
                        method_factory = method_fn
                        
                        # Proceed with stability analysis using the provided method factory
                        stability_results = run_sequential_stability_check(
                            model=model,
                            inputs=inputs,
                            tokenizer=tokenizer,
                            method_fn=method_factory,
                            num_seeds=num_seeds,
                            base_seed=base_seed,
                            base_matrix=attribution_matrix,
                            generation_config=raw.metadata.get("generation_config")
                        )
                        metrics["stability"] = _wrap_sequential_stability(stability_results)
                    else:
                        # This is an explanation function that returns results
                        # We need to create a method factory based on the original method
                        raise ValueError("Not a method factory - will create one from result")
                        
                except Exception as e:
                    # method_fn is not a factory function - create one based on the original method
                    # Extract method name from the original result
                    original_method_name = "Unknown"  # Default for error reporting
                    
                    # Try multiple sources for method name
                    if result.get("raw") and hasattr(result["raw"], 'method_name'):
                        original_method_name = result["raw"].method_name
                    elif result.get("raw") and hasattr(result["raw"], 'metadata') and "method_name" in result["raw"].metadata:
                        original_method_name = result["raw"].metadata["method_name"]
                    elif result.get("canonical") and hasattr(result["canonical"], 'method_name'):
                        original_method_name = result["canonical"].method_name
                    
                    # Create appropriate method factory
                    method_factory = None
                    
                    if "LRP" in original_method_name or "LayerwiseRelevance" in original_method_name:
                        from interpsuite.core.methods.relevance import LRPMethod
                        method_factory = lambda: LRPMethod(config={'verbose': False})
                        
                    elif "IntegratedGradients" in original_method_name or "IG" in original_method_name:
                        from interpsuite.core.methods.gradient import IntegratedGradients
                        method_factory = lambda: IntegratedGradients()
                        
                    elif "Saliency" in original_method_name or "Gradient" in original_method_name:
                        from interpsuite.core.methods.gradient import Saliency
                        method_factory = lambda: Saliency()
                        
                    elif "GradientXInput" in original_method_name or "GXI" in original_method_name:
                        from interpsuite.core.methods.gradient import GradientXInput
                        method_factory = lambda: GradientXInput()
                        
                    elif "DLBacktrace" in original_method_name or "DLB" in original_method_name or "DeepLift" in original_method_name:
                        from interpsuite.core.methods.relevance import DLBacktraceMethod
                        # DLBacktrace requires specific configuration - extract from original result
                        original_config = {}
                        if result.get("raw") and hasattr(result["raw"], 'metadata'):
                            original_config = result["raw"].metadata.get("method_config", {})
                        
                        method_factory = lambda: DLBacktraceMethod(config=original_config)
                        
                    else:
                        # Unknown method - cannot create factory, return error
                        metrics["stability"] = _eval_failed(
                            f"Stability analysis failed: Unknown method '{original_method_name}'. "
                            f"Supported methods for sequential stability: LRP, IntegratedGradients, Saliency, DLBacktrace. "
                            f"Please provide a method factory function in randomization_config['method_fn'] "
                            f"that returns a method instance (e.g., lambda: LRPMethod())."
                        )
                        method_factory = None  # Signal that we cannot proceed
                    
                    if method_factory is not None:
                        # Proceed with stability analysis using the created method factory
                        stability_results = run_sequential_stability_check(
                            model=model,
                            inputs=inputs,
                            tokenizer=tokenizer,
                            method_fn=method_factory,
                            num_seeds=num_seeds,
                            base_seed=base_seed,
                            base_matrix=attribution_matrix,
                            generation_config=raw.metadata.get("generation_config")
                        )
                        metrics["stability"] = _wrap_sequential_stability(stability_results)
            else:
                metrics["stability"] = _eval_failed(
                    "Stability check requires method_fn and tokenizer"
                )
        except Exception as e:
            metrics["stability"] = _eval_failed(str(e))
    
    # Add metadata about sequential evaluation
    # Decode generated text if tokenizer is available
    generated_text = raw.metadata.get("generated_text", "")
    if not generated_text and tokenizer is not None and step_metadata:
        # Decode only the newly generated tokens (not the input)
        try:
            generated_token_ids = [step["token_id"] for step in step_metadata if "token_id" in step]
            if generated_token_ids:
                generated_text = tokenizer.decode(generated_token_ids)
        except Exception as e:
            # If decoding fails, show token IDs
            generated_text = f"[Token IDs: {generated_token_ids}]"
    
    # Fill in token text in step_metadata if tokenizer available
    if tokenizer is not None and step_metadata:
        for step in step_metadata:
            if not step.get("token_text") and "token_id" in step:
                try:
                    step["token_text"] = tokenizer.decode([step["token_id"]])
                except Exception as e:
                    step["token_text"] = f"[{step['token_id']}]"
    
    metrics["_meta"] = {
        "evaluation_type": "sequential_attribution",
        "matrix_shape": list(attribution_matrix.shape),
        "num_input_tokens": attribution_matrix.shape[0],
        "num_generated_tokens": attribution_matrix.shape[1],
        "generated_text": generated_text,
        "note": "Follows standard evaluation structure: sanity_checks, faithfulness, dynamics, stability"
    }
    
    return metrics


def run_sequential_stability_check(
    model: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
    tokenizer: Any,
    method_fn: callable,
    num_seeds: int,
    base_seed: int,
    base_matrix: torch.Tensor,
    generation_config: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Run stability check for sequential attribution across different seeds.
    
    Args:
        model: PyTorch model
        inputs: Model inputs
        tokenizer: Tokenizer
        method_fn: Function that returns a method instance (not ExplanationRun)
        num_seeds: Number of seeds to test
        base_seed: Base seed value
        base_matrix: Reference attribution matrix [n_input, n_generated]
        generation_config: GenerationConfig object
        
    Returns:
        Dictionary with per-token and aggregated stability metrics
    """
    # Store original seed state
    original_state = torch.get_rng_state()
    original_np_state = np.random.get_state()
    
    # Suppress DLBacktrace output during stability testing to avoid clutter
    import sys
    import os
    from contextlib import contextmanager
    
    @contextmanager
    def suppress_output():
        """Suppress stdout and stderr during stability testing."""
        with open(os.devnull, 'w') as devnull:
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            try:
                sys.stdout = devnull
                sys.stderr = devnull
                yield
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
    
    try:
        attribution_matrices = []
        
        # Generate attributions with different seeds
        for i in range(1, num_seeds + 1):
            test_seed = base_seed + i * 100
            set_seed(test_seed)
            
            # Get method instance - method_fn should return a method, not ExplanationRun
            method = method_fn()
            
            # Import here to avoid circular dependency
            from interpsuite.core.run import ExplanationRun
            from interpsuite.core.target import MaxLogitTarget
            
            # CRITICAL: Ensure we're doing sequential attribution
            if generation_config is None:
                # Try to reconstruct generation_config from base_matrix shape
                n_input, n_generated = base_matrix.shape
                
                # Create a minimal generation_config for sequential attribution
                try:
                    from transformers import GenerationConfig
                    generation_config = GenerationConfig(
                        max_new_tokens=n_generated,
                        do_sample=False,  # Deterministic generation
                        pad_token_id=tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else 0,
                        eos_token_id=tokenizer.eos_token_id if hasattr(tokenizer, 'eos_token_id') else None
                    )
                except ImportError:
                    return {
                        "error": f"Seed {test_seed}: generation_config is None and cannot reconstruct "
                        f"(transformers not available). Sequential stability analysis requires a valid generation_config."
                    }
                except Exception as e:
                    return {
                        "error": f"Seed {test_seed}: generation_config is None and reconstruction failed: {e}"
                    }
            
            # Run sequential attribution with different seed
            # CRITICAL: For DLBacktrace, must use GenerationTarget, not MaxLogitTarget
            # Detect method type and use appropriate target
            method_name = getattr(method, 'name', method.__class__.__name__)
            method_class_name = method.__class__.__name__
            
            # Check both name attribute and class name
            is_dlbacktrace = (
                'DLBacktrace' in method_name or 
                'DLB' in method_name or
                'DLBacktrace' in method_class_name or
                'DLB' in method_class_name
            )
            
            if is_dlbacktrace:
                from interpsuite.core.target import GenerationTarget
                target_for_run = GenerationTarget()
                # DLBacktrace doesn't use generation_config parameter - it uses internal config
                # Pass None to avoid conflicts
                gen_config_for_run = None
            else:
                # LRP/IG use MaxLogitTarget for sequential generation
                target_for_run = MaxLogitTarget()
                gen_config_for_run = generation_config
            
            run = ExplanationRun(
                model=model,
                inputs=inputs,
                target_spec=target_for_run,
                method=method,
                task_type="generation",
                tokenizer=tokenizer,
                generation_config=gen_config_for_run,
                seed=test_seed
            )
            
            results = run.execute()
            canonical_output = results["canonical"]
            test_matrix = canonical_output.values
            
            # CRITICAL FIX: Handle different output formats
            # For DLBacktrace single-token: values is List[Dict[str, Tensor]]
            # For DLBacktrace multi-token with sequential_attribution: values is Tensor[n_input, n_generated]
            # For LRP/IG sequential: values is Tensor[n_input, n_generated]
            
            if isinstance(test_matrix, dict):
                # DLBacktrace single-token format: {"relevance_trace": List[Dict]}
                # This shouldn't happen for multi-token, but handle gracefully
                return {
                    "error": f"Seed {test_seed}: Expected tensor attribution, got {type(test_matrix)}. "
                    f"This indicates single-token generation instead of multi-token sequential attribution. "
                    f"Possible causes: (1) method config has max_new_tokens=1, (2) generation stopped early, "
                    f"(3) method doesn't support multi-token generation. "
                    f"Method: {method.__class__.__name__}, Config: {getattr(method, 'config', {})}"
                }
            
            if isinstance(test_matrix, list):
                # DLBacktrace step-wise format: List[Dict[str, Tensor]]
                # This is the raw format before projection - shouldn't happen here
                return {
                    "error": f"Seed {test_seed}: Got unprojected step-wise format (list). "
                    f"Expected projected matrix format (tensor). "
                    f"This indicates a projection issue. Method: {method.__class__.__name__}"
                }
            
            if not isinstance(test_matrix, torch.Tensor):
                return {
                    "error": f"Seed {test_seed}: Expected tensor, got {type(test_matrix)}. "
                    f"Method '{method.__class__.__name__}' may not be returning proper attribution results."
                }
            
            if test_matrix.ndim == 1:
                return {
                    "error": f"Seed {test_seed}: Expected 2D matrix for sequential attribution, got 1D tensor {test_matrix.shape}. "
                    f"Method '{method.__class__.__name__}' is not producing sequential attribution. "
                    f"Possible causes: (1) task_type not set to 'generation', (2) method doesn't support multi-token generation, "
                    f"(3) generation_config.max_new_tokens=1 (single token), (4) method configuration issue."
                }
            elif test_matrix.ndim != 2:
                return {
                    "error": f"Seed {test_seed}: Expected 2D matrix, got {test_matrix.ndim}D tensor {test_matrix.shape}. "
                    f"Method '{method.__class__.__name__}' returned unexpected tensor dimensionality."
                }
            
            if test_matrix.shape != base_matrix.shape:
                # For generation tasks, different number of tokens can occur due to:
                # 1. EOS token generated at different positions
                # 2. Non-deterministic model operations
                # 3. Different random seeds affecting generation trajectory
                
                n_input_test, n_gen_test = test_matrix.shape
                n_input_base, n_gen_base = base_matrix.shape
                
                if n_input_test != n_input_base:
                    # Input size mismatch is a serious error
                    return {
                        "error": f"Seed {test_seed}: Input size mismatch: {n_input_test} vs {n_gen_base}. "
                        f"This indicates a fundamental issue with the method or inputs."
                    }
                
                if n_gen_test != n_gen_base:
                    # Different number of generated tokens - this is expected for generation
                    # We can either:
                    # 1. Skip this seed and continue
                    # 2. Truncate to minimum length
                    # 3. Report as unstable
                    
                    # For now, report as unstable generation
                    return {
                        "error": f"Seed {test_seed}: Generated {n_gen_test} tokens vs base {n_gen_base} tokens. "
                        f"This indicates non-deterministic generation. "
                        f"To fix: (1) Set min_new_tokens=max_new_tokens in method config, "
                        f"(2) Set do_sample=False for deterministic generation, "
                        f"(3) Ensure model has no non-deterministic operations. "
                        f"Note: This is expected behavior for generation tasks and doesn't indicate a problem with attributions."
                    }
            
            attribution_matrices.append(test_matrix)
        
        # Compute stability metrics using SequentialMetrics
        if len(attribution_matrices) == 0:
            return {
                "error": "No attribution matrices were successfully generated for stability testing. "
                "This indicates that all stability test runs failed."
            }
        
        stability_results = SequentialMetrics.compute_stability(
            attribution_matrices=attribution_matrices,
            base_matrix=base_matrix,
            base_seed=base_seed
        )
        
        return stability_results
        
    except Exception as e:
        return {"error": f"Stability check failed: {str(e)}"}
        
    finally:
        # Restore original seed state
        torch.set_rng_state(original_state)
        np.random.set_state(original_np_state)
