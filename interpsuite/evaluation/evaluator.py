"""
Clean evaluation interface for InterpSuite colab notebooks.
Provides simple functions that handle complexity while keeping configuration visible.
"""

from typing import Dict, Any, Optional, Union

import torch
from interpsuite.evaluation.run_metrics import run_evaluation


def _eval_block_ok(block: Any) -> bool:
    """True if a metric dict is usable (legacy shape or ``status`` ok / not failed/skipped)."""
    if not isinstance(block, dict):
        return False
    if block.get("status") in ("failed", "skipped"):
        return False
    if "error" in block:
        return False
    return True


def run_comprehensive_evaluation(
    result: Dict[str, Any],
    model: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
    task_type: str,
    config: Dict[str, Any],
    tokenizer: Optional[Any] = None,
    method_fn: Optional[callable] = None,
    # Batch-order stability: pass a list of input dicts and a callable that
    # takes that list and returns Dict[layer_name, Tensor[neurons]].
    batch_order_inputs: Optional[list] = None,
    batch_order_method_fn: Optional[callable] = None,
) -> Dict[str, Any]:
    """
    Run comprehensive evaluation with clean error handling.
    
    This function handles all the complexity internally while keeping
    the configuration visible in the colab notebook.
    
    Args:
        result: Output from ExplanationRun.execute()
        model: PyTorch model
        inputs: Model inputs
        task_type: Task type ("text-classification", "image-classification", "generation")
        config: Evaluation configuration dict (visible in colab)
        tokenizer: Tokenizer for text tasks
        method_fn: Method function for seed-stability testing
        batch_order_inputs: List of input dicts for batch-order stability check.
            Required when `config["stability"]["batch_order"]` is True.
        batch_order_method_fn: `Callable(inputs_list) -> Dict[layer, Tensor[neurons]]`.
            Should aggregate neuron scores across the list (e.g. average get_neuron_scores()).
            Required when `config["stability"]["batch_order"]` is True.

    Returns:
        Dictionary with evaluation metrics
    """
    # Build randomization config if method_fn provided
    randomization_config = None
    if method_fn is not None:
        randomization_config = {"method_fn": method_fn}

    try:
        # Run evaluation
        metrics = run_evaluation(
            result=result,
            model=model,
            inputs=inputs,
            task_type=task_type,
            evaluation_config=config,
            tokenizer=tokenizer,
            randomization_config=randomization_config,
        )

        # Batch-order stability (opt-in via config["stability"]["batch_order"])
        stability_cfg = config.get("stability") or {}
        if stability_cfg.get("batch_order", False):
            from interpsuite.evaluation.stability import StabilityMetrics
            if batch_order_inputs is None or batch_order_method_fn is None:
                metrics.setdefault("stability", {})["batch_order"] = {
                    "error": (
                        "batch_order=True requires batch_order_inputs and "
                        "batch_order_method_fn to be passed to run_comprehensive_evaluation()."
                    )
                }
            else:
                n_shuffles = stability_cfg.get("batch_order_n_shuffles", 3)
                seed = stability_cfg.get("base_seed", 42)
                try:
                    bo_result = StabilityMetrics.check_batch_order_stability(
                        method_fn=batch_order_method_fn,
                        inputs_list=batch_order_inputs,
                        n_shuffles=n_shuffles,
                        seed=seed,
                    )
                    metrics.setdefault("stability", {})["batch_order"] = bo_result
                except Exception as e:
                    metrics.setdefault("stability", {})["batch_order"] = {
                        "error": f"Batch order stability check failed: {e}"
                    }

        return metrics
        
    except Exception as e:
        error_msg = str(e)
        
        # Handle specific deployment issues
        if "has no attribute 'loo_correlation'" in error_msg:
            print(" LOO correlation method not available in this environment")
            print("   Retrying without LOO correlation...")
            
            # Retry without LOO correlation
            config_no_loo = config.copy()
            if "faithfulness" in config_no_loo:
                config_no_loo["faithfulness"]["loo_correlation"] = False
            if "loo_correlation" in config_no_loo:
                config_no_loo["loo_correlation"]["enabled"] = False
            
            try:
                metrics = run_evaluation(
                    result=result,
                    model=model,
                    inputs=inputs,
                    task_type=task_type,
                    evaluation_config=config_no_loo,
                    tokenizer=tokenizer,
                    randomization_config=randomization_config,
                )
                print("Evaluation completed (LOO correlation skipped)")
                return metrics
                
            except Exception as e2:
                return {"error": f"Evaluation failed: {e2}"}
        
        else:
            return {"error": f"Evaluation failed: {error_msg}"}


def display_evaluation_results(metrics: Dict[str, Any], task_type: str) -> None:
    """
    Display evaluation results in a clean, structured way with comprehensive details.
    
    Args:
        metrics: Metrics dictionary from run_comprehensive_evaluation
        task_type: Task type for context-specific display
    """
    if "error" in metrics:
        print(f"Evaluation Error: {metrics['error']}")
        print("\nTroubleshooting:")
        print("1. Restart runtime and reinstall InterpSuite")
        print("2. Check that model and inputs are on the same device")
        print("3. Verify all dependencies are installed")
        return
    
    # Check if this is sequential attribution
    if "_meta" in metrics and metrics["_meta"].get("evaluation_type") == "sequential_attribution":
        display_sequential_evaluation_results(metrics)
        return
    
    print("\n" + "="*70)
    print("COMPREHENSIVE EVALUATION RESULTS")
    print("="*70)
    
    # Overall status
    overall_status = _get_overall_status(metrics)
    print(f"\nOverall Status: {overall_status}")
    
    # Sanity checks with detailed information
    if "sanity" in metrics:
        _display_sanity_results_detailed(metrics["sanity"])
    
    # Faithfulness metrics
    if "faithfulness" in metrics:
        _display_faithfulness_results(metrics["faithfulness"], task_type)
    else:
        print(f"\nFAITHFULNESS METRICS: Not computed")
        print("   Check evaluation configuration - faithfulness metrics may be disabled")
    
    # Stability analysis
    if "stability" in metrics:
        _display_stability_results(metrics["stability"])
    else:
        print(f"\nSTABILITY ANALYSIS: Not computed")
        print("   Check evaluation configuration - stability analysis may be disabled")
    # Summary
    _display_summary(metrics, task_type)
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE")
    print("="*70)


def _get_overall_status(metrics: Dict[str, Any]) -> str:
    """Determine overall evaluation status."""
    has_errors = False
    has_warnings = False
    
    # Check for errors in any metric
    for category in metrics.values():
        if isinstance(category, dict):
            for metric in category.values():
                if isinstance(metric, dict) and "error" in metric:
                    has_errors = True
    
    # Check sanity failures
    if "sanity" in metrics:
        sanity = metrics["sanity"]
        if "numeric_validity" in sanity and not sanity["numeric_validity"].get("all_valid", True):
            has_errors = True
        # Note: Sensitivity warnings are common for vision tasks due to low variance
        # Only treat as warning if it's a severe failure (all zeros or truly constant)
        if "sensitivity" in sanity and not sanity["sensitivity"].get("passed", True):
            sens = sanity["sensitivity"]
            # Only warn if it's all zeros or truly problematic
            if sens.get("is_all_zeros", False):
                has_warnings = True
            # For vision tasks, low variance is normal - don't warn unless extreme
    
    # Check stability
    if "stability" in metrics:
        stab = metrics["stability"]
        if isinstance(stab, dict) and (stab.get("status") == "failed" or "error" in stab):
            has_errors = True                # stability is stored one level up from the other categories
        # Seed stability
        if "is_stable" in stab and not stab["is_stable"]:
            has_warnings = True
        # Batch-order stability
        bo = stab.get("batch_order", {})
        if isinstance(bo, dict) and "is_stable" in bo and not bo["is_stable"]:
            has_warnings = True
    
    if has_errors:
        return "FAIL"
    elif has_warnings:
        return "WARNING"
    else:
        return "PASS"


def _display_sanity_results_detailed(sanity: Dict[str, Any]) -> None:
    """Display sanity check results with comprehensive details in a structured format."""

    print("\n" + "="*70)
    print("SANITY CHECKS - COMPREHENSIVE ANALYSIS")
    print("="*70)
    
    if "numeric_validity" in sanity:
        print("\n┌─ NUMERIC VALIDITY CHECK")
        print("│")
        nv = sanity["numeric_validity"]
        if _eval_block_ok(nv):
            # Status line with clear indicator
            status = "PASS" if nv.get("all_valid") else "FAIL"
            print(f"│  Status: {status}")
            print("│")
            
            # Comprehensive validity flags
            print("│  Validity Flags:")
            print(f"│    • Has NaN values: {nv.get('has_nan', False)}")
            print(f"│    • Has Inf values: {nv.get('has_inf', False)}")
            print(f"│    • All values valid: {nv.get('all_valid', True)}")
            print("│")
            
            # Complete statistical summary
            print("│  Statistical Summary:")
            print(f"│    • Minimum value: {nv.get('min', 0):.6f}")
            print(f"│    • Maximum value: {nv.get('max', 0):.6f}")
            print(f"│    • Mean value: {nv.get('mean', 0):.6f}")
            print(f"│    • Standard deviation: {nv.get('std', 0):.6f}")
            
            # Additional derived statistics
            value_range = nv.get('max', 0) - nv.get('min', 0)
            print(f"│    • Value range: {value_range:.6f}")
            
            # Interpretation
            print("│")
            print("│  Interpretation:")
            if nv.get('has_nan', False) or nv.get('has_inf', False):
                print("│    Invalid values detected - this indicates a serious problem")
                print("│       Check model implementation and gradient computation")
            else:
                print("│    All values are numerically valid")
                if value_range > 0:
                    print("│       Good dynamic range in attribution values")
                else:
                    print("│       All values are identical (no variation)")
            
        else:
            print(f"│  Error: {nv['error']}")
        
        print("└─")
    
    if "sensitivity" in sanity:
        print("\n┌─ SENSITIVITY CHECK")
        print("│")
        sens = sanity["sensitivity"]
        if _eval_block_ok(sens):
            # Status determination with detailed explanation
            passed = sens.get("passed", True)
            is_all_zeros = sens.get("is_all_zeros", False)
            is_constant = sens.get("is_constant", False)
            is_too_sparse = sens.get("is_too_sparse", False)
            variance = sens.get('variance', 0)
            
            # Status with clear explanation
            if is_all_zeros:
                status = "FAIL"
                explanation = "All attribution values are zero - method not working"
            elif is_constant:
                status = "WARNING"
                explanation = "Attribution values are constant (no variation detected)"
            elif is_too_sparse:
                status = "WARNING"
                explanation = "Attribution is too sparse (most values are zero)"
            elif not passed and variance < 1e-6:
                status = "INFO"
                explanation = "Low variance detected (normal for some vision methods)"
            elif not passed:
                status = "WARNING"
                explanation = "Sensitivity check failed - low attribution variance"
            else:
                status = "PASS"
                explanation = "Attribution shows good sensitivity and variation"
                
            print(f"│  Status: {status}")
            print(f"│  Explanation: {explanation}")
            print("│")
            
            # Complete sensitivity flags breakdown
            print("│  Detailed Sensitivity Flags:")
            print(f"│    • Passed overall check: {passed}")
            print(f"│    • All zeros detected: {is_all_zeros}")
            print(f"│    • Constant values detected: {is_constant}")
            print(f"│    • Too sparse detected: {is_too_sparse}")
            print("│")
            
            # Comprehensive statistical measures
            print("│  Statistical Measures:")
            if variance < 1e-6 and variance > 0:
                print(f"│    • Variance: {variance:.2e} (scientific notation)")
                print(f"│      └─ Very small variance (typical for some vision methods)")
            else:
                print(f"│    • Variance: {variance:.6f}")
                if variance > 1.0:
                    print(f"│      └─ High variance (good attribution diversity)")
                elif variance > 0.1:
                    print(f"│      └─ Moderate variance (reasonable attribution spread)")
                elif variance > 0.01:
                    print(f"│      └─ Low variance (limited attribution variation)")
                else:
                    print(f"│      └─ Very low variance (potential issue)")
                
            non_zero_ratio = sens.get('non_zero_ratio', 0)
            print(f"│    • Non-zero ratio: {non_zero_ratio:.4f}")
            
            # Detailed interpretation of non-zero ratio
            print("│")
            print("│  Attribution Density Analysis:")
            if non_zero_ratio == 1.0:
                print("│    All attribution values are non-zero (dense attribution)")
                print("│       Every feature contributes to the explanation")
            elif non_zero_ratio > 0.9:
                print("│    Nearly all attribution values are non-zero (very dense)")
                print("│       Most features contribute to the explanation")
            elif non_zero_ratio > 0.8:
                print("│    Most attribution values are non-zero (good coverage)")
                print("│       Strong feature coverage in explanations")
            elif non_zero_ratio > 0.5:
                print("│    Moderate sparsity in attributions")
                print("│       About half of features contribute significantly")
            elif non_zero_ratio > 0.1:
                print("│    High sparsity - attributions focus on few features")
                print("│       Only a small subset of features are considered important")
            else:
                print("│    Very sparse attributions - may indicate issues")
                print("│       Very few features have non-zero attributions")
            
            # Additional context
            print("│")
            print("│  Context & Expectations:")
            print("│    • Text tasks: Typically have moderate sparsity (0.3-0.8)")
            print("│    • Vision tasks: Often dense (0.8-1.0) due to pixel-level analysis")
            print("│    • Generation tasks: May vary based on prompt complexity")
                
        else:
            print(f"│  Error: {sens['error']}")
        
        print("└─")
    
    print("\n" + "="*70)


def _display_faithfulness_results(faith: Dict[str, Any], task_type: str) -> None:
    """Display faithfulness metric results with detailed analysis."""
    
    print("\n" + "="*70)
    print("FAITHFULNESS METRICS - DETAILED ANALYSIS")
    print("="*70)
    
    if "deletion_curve" in faith:
        print("\n┌─ DELETION CURVE ANALYSIS")
        print("│")
        dc = faith["deletion_curve"]
        if _eval_block_ok(dc):
            auc = dc.get('auc', 0)
            quality = "Excellent" if auc < 0.3 else "Good" if auc < 0.5 else "Fair" if auc < 0.7 else "Poor"
            comp = dc.get('comprehensiveness_topk', 0)
            
            print(f"│  AUC Score: {auc:.3f}")
            print(f"│  Quality Assessment: {quality}")
            print(f"│  Comprehensiveness (top-k): {comp:.1%}")
            print("│")
            print("│  Interpretation:")
            print("│    • Lower AUC = Better (model confidence drops when important features removed)")
            print("│    • Comprehensiveness: average score drop when ONLY the top 1/5/10/20/50% features are removed")
            print("│      (ERASER definition; higher = better)")
            print("│")
            print("│  Quality Thresholds:")
            print("│    • Excellent: AUC < 0.3 (attributions identify truly important features)")
            print("│    • Good: AUC < 0.5 (reasonable feature identification)")
            print("│    • Fair: AUC < 0.7 (some correlation with importance)")
            print("│    • Poor: AUC ≥ 0.7 (weak correlation with true importance)")
            
        else:
            print(f"│  Error: {dc['error']}")
        
        print("└─")
    
    if "insertion_curve" in faith:
        print("\n┌─ INSERTION CURVE ANALYSIS")
        print("│")
        ic = faith["insertion_curve"]
        if _eval_block_ok(ic):
            auc = ic.get('auc', 0)
            # Vision tasks have different thresholds than text
            # Vision models need many pixels before confident predictions
            if "image" in task_type.lower():
                quality = "Excellent" if auc > 0.3 else "Good" if auc > 0.2 else "Fair" if auc > 0.1 else "Poor"
                print("│  Task Type: Vision (adjusted thresholds)")
            else:
                quality = "Excellent" if auc > 0.7 else "Good" if auc > 0.5 else "Fair" if auc > 0.3 else "Poor"
                print("│  Task Type: Text/NLP")
                
            suff = ic.get('sufficiency_topk', 0)
            
            print(f"│  AUC Score: {auc:.3f}")
            print(f"│  Quality Assessment: {quality}")
            print(f"│  Sufficiency (top-k): {suff:.1%}")
            print("│")
            print("│  Interpretation:")
            print("│    • Higher AUC = Better (model confidence rises when important features added)")
            print("│    • Sufficiency: average score LOST when ONLY the top 1/5/10/20/50% features are kept")
            print("│      (ERASER definition; lower = better)")
            print("│")
            if "image" in task_type.lower():
                print("│  Vision Quality Thresholds:")
                print("│    • Excellent: AUC > 0.3 (good pixel-level importance)")
                print("│    • Good: AUC > 0.2 (reasonable importance detection)")
                print("│    • Fair: AUC > 0.1 (some importance correlation)")
                print("│    • Poor: AUC ≤ 0.1 (weak importance detection)")
            else:
                print("│  Text Quality Thresholds:")
                print("│    • Excellent: AUC > 0.7 (strong token importance)")
                print("│    • Good: AUC > 0.5 (good importance detection)")
                print("│    • Fair: AUC > 0.3 (moderate importance)")
                print("│    • Poor: AUC ≤ 0.3 (weak importance detection)")
            
        else:
            print(f"│  Error: {ic['error']}")
        
        print("└─")
    
    if "loo_correlation" in faith:
        print("\n┌─ LEAVE-ONE-OUT (LOO) CORRELATION ANALYSIS")
        print("│")
        loo = faith["loo_correlation"]
        if _eval_block_ok(loo):
            corr = loo.get('correlation', 0)
            quality = "Excellent" if corr > 0.7 else "Good" if corr > 0.5 else "Fair" if corr > 0.3 else "Poor"
            p_val = loo.get('p_value', 1)
            
            print(f"│  Correlation: {corr:.3f}")
            print(f"│  Quality Assessment: {quality}")
            print(f"│  P-value: {p_val:.3f}")
            
            if p_val < 0.05:
                significance = "Statistically Significant"
                sig_explanation = "Strong evidence that correlation is not due to chance"
            elif p_val < 0.1:
                significance = "Marginally Significant"
                sig_explanation = "Moderate evidence of real correlation"
            else:
                significance = "Not Significant"
                sig_explanation = "Correlation could be due to random chance"
                
            print(f"│  Statistical Significance: {significance}")
            print("│")
            print("│  Interpretation:")
            print("│    • Measures how well attributions match ground-truth feature importance")
            print("│    • Higher correlation = attributions better identify truly important features")
            print(f"│    • {sig_explanation}")
            print("│")
            print("│  Quality Thresholds:")
            print("│    • Excellent: ρ > 0.7 (strong agreement with ground truth)")
            print("│    • Good: ρ > 0.5 (reasonable agreement)")
            print("│    • Fair: ρ > 0.3 (some agreement)")
            print("│    • Poor: ρ ≤ 0.3 (weak agreement with true importance)")
            print("│")
            print("│  Statistical Significance:")
            print("│    • p < 0.05: Strong evidence of real correlation")
            print("│    • p < 0.1: Moderate evidence")
            print("│    • p ≥ 0.1: Correlation may be due to chance")
            
        else:
            print(f"│  Error: {loo['error']}")
        
        print("└─")
    else:
        print("\n┌─ LEAVE-ONE-OUT (LOO) CORRELATION")
        print("│")
        print("│  Status: Not computed")
        print("│  Note: LOO correlation was not included in evaluation configuration")
        print("└─")
    
    print("\n" + "="*70)


def _display_stability_results(stab: Dict[str, Any]) -> None:
    """Display stability analysis results with detailed breakdown."""

    print("\n" + "="*70)
    print("STABILITY ANALYSIS - DETAILED BREAKDOWN")
    print("="*70)

    # ── Seed-stability section ────────────────────────────────────────────────
    # Show seed-stability block only when there is actual seed-stability data
    # (i.e. the dict has is_stable / mean_correlation keys from run_stability_check).
    has_seed_stability = "is_stable" in stab or "mean_correlation" in stab

    if has_seed_stability and _eval_block_ok(stab):
        print("\n┌─ REPRODUCIBILITY ASSESSMENT (Seed Stability)")
        print("│")

        status = "STABLE" if stab.get("is_stable") else "UNSTABLE"
        mean_corr = stab.get('mean_correlation', 0)
        std_corr = stab.get('std_correlation', 0)
        min_corr = stab.get('min_correlation', 0)
        num_seeds = stab.get('num_seeds_tested', 0)
        base_seed = stab.get('base_seed', 42)

        print(f"│  Overall Assessment: {status}")
        print(f"│  Seeds Tested: {num_seeds} (base seed: {base_seed})")
        print("│")

        print("│  Correlation Statistics:")
        print(f"│    • Mean correlation: {mean_corr:.3f}")
        print(f"│    • Standard deviation: {std_corr:.3f}")
        print(f"│    • Minimum correlation: {min_corr:.3f}")

        if "correlations" in stab:
            print("│")
            print("│  Individual Seed Correlations:")
            for i, corr in enumerate(stab["correlations"], 1):
                seed_val = base_seed + i * 100
                print(f"│    • Seed {seed_val}: {corr:.3f}")

        print("│")

        if "mean_jaccard" in stab:
            print("│  Top-K Jaccard Overlap (Feature Agreement):")
            print(f"│    • Mean overlap: {stab.get('mean_jaccard', 0):.3f}")
            print(f"│    • Standard deviation: {stab.get('std_jaccard', 0):.3f}")
            print(f"│    • Minimum overlap: {stab.get('min_jaccard', 0):.3f}")
            print("│")

        print("│  Interpretation:")
        if mean_corr > 0.9:
            print("│    • Excellent stability - attributions are highly reproducible")
        elif mean_corr > 0.8:
            print("│    • Good stability - attributions are mostly consistent")
        elif mean_corr > 0.6:
            print("│    • Moderate stability - some variation across seeds")
        else:
            print("│    • Poor stability - significant variation across seeds")

        print("│")
        print("│  Stability Thresholds:")
        print("│    • Stable: min_correlation > 0.8 AND min_jaccard > 0.7")
        print("│    • Unstable: Below stability thresholds")

        if not stab.get("is_stable"):
            print("│")
            print("│  Recommendations for Unstable Results:")
            print("│    • Check for non-deterministic operations in model/method")
            print("│    • Verify that random seeds are being set properly")
            print("│    • Consider averaging results across multiple runs")
            print("│    • Some instability is normal for complex models")

        print("└─")

    elif "error" in stab and "batch_order" not in stab:
        # Top-level error with no sub-sections
        print("\n┌─ STABILITY ANALYSIS")
        print("│")
        print(f"│  Error: {stab['error']}")
        print("│")
        print("│  Common Issues:")
        print("│    • method_fn not provided in evaluation config")
        print("│    • Model or method doesn't support reproducible execution")
        print("│    • Memory issues during multi-seed testing")
        print("└─")

    elif not has_seed_stability and "batch_order" not in stab:
        # Nothing at all was computed
        print("\n┌─ STABILITY ANALYSIS")
        print("│")
        print("│  Status: Not computed")
        print("│  Reason: Stability analysis was not enabled in configuration")
        print("│")
        print("│  To Enable:")
        print("│    Set 'stability': {'enabled': True, 'num_seeds': 3} in config")
        print("└─")

    # ── Batch-order stability section (always independent) ────────────────────
    if "batch_order" in stab:
        bo = stab["batch_order"]
        print("\n┌─ BATCH ORDER STABILITY")
        print("│")
        if "error" in bo:
            print(f"│  Error: {bo['error']}")
        else:
            status = "STABLE" if bo.get("is_stable") else "SENSITIVE"
            print(f"│  Status: {status}")
            print(f"│  Shuffles tested: {bo.get('n_shuffles_tested', 0)}")
            print(f"│  Mean Spearman ρ: {bo.get('mean_spearman', 0):.3f}")
            print(f"│  Min  Spearman ρ: {bo.get('min_spearman', 0):.3f}")
            print(f"│  Mean Jaccard:    {bo.get('mean_jaccard', 0):.3f}")
            print(f"│  Min  Jaccard:    {bo.get('min_jaccard', 0):.3f}")
            print("│")
            print(f"│  {bo.get('interpretation', '')}")
        print("└─")

    print("\n" + "="*70)


def _display_summary(metrics: Dict[str, Any], task_type: str) -> None:
    """Display comprehensive summary and actionable recommendations."""
    
    print("\n" + "="*70)
    print("COMPREHENSIVE SUMMARY & RECOMMENDATIONS")
    print("="*70)
    
    # Collect all findings
    findings = {
        "excellent": [],
        "good": [],
        "concerns": [],
        "critical": []
    }
    
    # Analyze sanity checks
    if "sanity" in metrics:
        sanity = metrics["sanity"]
        
        if "numeric_validity" in sanity and _eval_block_ok(sanity["numeric_validity"]):
            nv = sanity["numeric_validity"]
            if nv.get("all_valid", True):
                findings["excellent"].append("Numeric validity: All values are valid (no NaN/Inf)")
            else:
                findings["critical"].append("Numeric validity: Invalid values detected (NaN/Inf present)")
        
        if "sensitivity" in sanity and _eval_block_ok(sanity["sensitivity"]):
            sens = sanity["sensitivity"]
            if sens.get("is_all_zeros", False):
                findings["critical"].append("Sensitivity: All attribution values are zero")
            elif sens.get("is_constant", False):
                findings["concerns"].append("Sensitivity: Attribution values are constant (no variation)")
            elif not sens.get("passed", True) and sens.get("variance", 0) < 1e-6:
                findings["good"].append("Sensitivity: Low variance detected (normal for some vision methods)")
            elif sens.get("passed", True):
                findings["excellent"].append("Sensitivity: Good attribution variance and distribution")
    
    # Analyze faithfulness metrics
    if "faithfulness" in metrics:
        faith = metrics["faithfulness"]
        
        if "deletion_curve" in faith and _eval_block_ok(faith["deletion_curve"]):
            dc = faith["deletion_curve"]
            auc = dc.get('auc', 0)
            if auc < 0.3:
                findings["excellent"].append(f"Deletion curve: Excellent (deletion AUC: {auc:.3f})")
            elif auc < 0.5:
                findings["good"].append(f"Deletion curve: Good (deletion AUC: {auc:.3f})")
            elif auc < 0.7:
                findings["concerns"].append(f"Deletion curve: Fair (deletion AUC: {auc:.3f})")
            else:
                findings["critical"].append(f"Deletion curve: Poor (deletion AUC: {auc:.3f})")
        
        if "insertion_curve" in faith and _eval_block_ok(faith["insertion_curve"]):
            ic = faith["insertion_curve"]
            auc = ic.get('auc', 0)
            
            # Different thresholds for vision vs text
            if "image" in task_type.lower():
                if auc > 0.3:
                    findings["excellent"].append(f"Insertion curve: Excellent (insertion AUC: {auc:.3f})")
                elif auc > 0.2:
                    findings["good"].append(f"Insertion curve: Good (insertion AUC: {auc:.3f})")
                elif auc > 0.1:
                    findings["concerns"].append(f"Insertion curve: Fair (insertion AUC: {auc:.3f})")
                else:
                    findings["critical"].append(f"Insertion curve: Poor (insertion AUC: {auc:.3f})")
            else:
                if auc > 0.7:
                    findings["excellent"].append(f"Insertion curve: Excellent (insertion AUC: {auc:.3f})")
                elif auc > 0.5:
                    findings["good"].append(f"Insertion curve: Good (insertion AUC: {auc:.3f})")
                elif auc > 0.3:
                    findings["concerns"].append(f"Insertion curve: Fair (insertion AUC: {auc:.3f})")
                else:
                    findings["critical"].append(f"Insertion curve: Poor (insertion AUC: {auc:.3f})")
        
        # ERASER top-k comprehensiveness / sufficiency. No fixed thresholds exist for these, so the findings only
        # use their sign: removing the top features should lower confidence, and keeping only the top features
        # should lose less confidence than removing them.
        comp_topk = faith.get("deletion_curve", {}).get("comprehensiveness_topk") \
            if _eval_block_ok(faith.get("deletion_curve")) else None
        suff_topk = faith.get("insertion_curve", {}).get("sufficiency_topk") \
            if _eval_block_ok(faith.get("insertion_curve")) else None
        if comp_topk is not None:
            if comp_topk > 0:
                findings["good"].append(
                    f"Comprehensiveness (top-k): removing only the top features lowers confidence by {comp_topk:.3f}")
            else:
                findings["concerns"].append(
                    f"Comprehensiveness (top-k): removing the top features does not lower confidence ({comp_topk:.3f})")
        if comp_topk is not None and suff_topk is not None:
            if suff_topk < comp_topk:
                findings["good"].append(
                    f"Sufficiency (top-k): keeping only the top features loses {suff_topk:.3f}, "
                    f"less than removing them ({comp_topk:.3f})")
            else:
                findings["concerns"].append(
                    f"Sufficiency (top-k): keeping only the top features loses {suff_topk:.3f}, "
                    f"not less than removing them ({comp_topk:.3f})")

        if "loo_correlation" in faith and _eval_block_ok(faith["loo_correlation"]):
            loo = faith["loo_correlation"]
            corr = loo.get('correlation', 0)
            p_val = loo.get('p_value', 1)
            
            if corr < 0:
                findings["critical"].append(f"LOO correlation: Negative correlation ({corr:.3f}) - inverse relationship")
            elif corr > 0.7:
                findings["excellent"].append(f"LOO correlation: Excellent agreement with ground truth ({corr:.3f})")
            elif corr > 0.5:
                findings["good"].append(f"LOO correlation: Good agreement with ground truth ({corr:.3f})")
            elif corr > 0.3:
                findings["concerns"].append(f"LOO correlation: Fair agreement with ground truth ({corr:.3f})")
            else:
                findings["concerns"].append(f"LOO correlation: Weak agreement with ground truth ({corr:.3f})")
            
            if p_val >= 0.05:
                findings["concerns"].append(f"LOO correlation: Not statistically significant (p={p_val:.3f})")
            else:
                findings["good"].append(f"LOO correlation: Statistically significant (p={p_val:.3f})")
    
    # Analyze stability
    if "stability" in metrics and _eval_block_ok(metrics["stability"]):
        stab = metrics["stability"]
        if stab.get("is_stable", True):
            mean_corr = stab.get('mean_correlation', 0)
            findings["excellent"].append(f"Stability: Highly reproducible (mean correlation: {mean_corr:.3f})")
        else:
            min_corr = stab.get('min_correlation', 0)
            findings["concerns"].append(f"Stability: Low reproducibility (min correlation: {min_corr:.3f})")
    
    # Display findings by category
    print("\n┌─ ASSESSMENT BREAKDOWN")
    print("│")
    
    if findings["excellent"]:
        print("│  EXCELLENT RESULTS:")
        for finding in findings["excellent"]:
            print(f"│    • {finding}")
        print("│")
    
    if findings["good"]:
        print("│  GOOD RESULTS:")
        for finding in findings["good"]:
            print(f"│    • {finding}")
        print("│")
    
    if findings["concerns"]:
        print("│  AREAS FOR IMPROVEMENT:")
        for finding in findings["concerns"]:
            print(f"│    • {finding}")
        print("│")
    
    if findings["critical"]:
        print("│  CRITICAL ISSUES:")
        for finding in findings["critical"]:
            print(f"│    • {finding}")
        print("│")
    
    print("└─")
    
    # Overall assessment
    print("\n┌─ OVERALL ASSESSMENT")
    print("│")
    
    if findings["critical"]:
        overall = "NEEDS ATTENTION"
        explanation = "Critical issues detected that should be addressed"
    elif findings["concerns"] and not findings["excellent"] and not findings["good"]:
        overall = "FAIR QUALITY"
        explanation = "Multiple areas need improvement"
    elif findings["concerns"]:
        overall = "GOOD WITH CONCERNS"
        explanation = "Generally good results with some areas for improvement"
    elif findings["good"] or findings["excellent"]:
        overall = "HIGH QUALITY"
        explanation = "Attributions appear to be reliable and meaningful"
    else:
        overall = "INSUFFICIENT DATA"
        explanation = "Not enough metrics computed for assessment"
    
    print(f"│  Status: {overall}")
    print(f"│  Summary: {explanation}")
    print("└─")
    
    # Task-specific guidance
    print("\n┌─ TASK-SPECIFIC GUIDANCE")
    print("│")
    if "generation" in task_type.lower():
        print("│  Task Type: Text Generation")
        print("│  Key Metrics: LOO correlation, stability")
        print("│  Note: Deletion/insertion curves not applicable for generation tasks")
        print("│  Focus: How well do attributions identify input tokens that influence next token prediction?")
    elif "image" in task_type.lower():
        print("│  Task Type: Image Classification")
        print("│  Key Metrics: All faithfulness metrics (deletion, insertion, LOO)")
        print("│  Note: LOO uses patch-level analysis (14×14 patches) for meaningful results")
        print("│  Focus: Do attributions highlight image regions that drive the classification decision?")
    elif "text" in task_type.lower() or "classification" in task_type.lower():
        print("│  Task Type: Text Classification")
        print("│  Key Metrics: All faithfulness metrics (deletion, insertion, LOO)")
        print("│  Note: LOO masks individual tokens to test importance")
        print("│  Focus: Do attributions identify tokens that are crucial for the classification?")
    else:
        print(f"│  Task Type: {task_type}")
        print("│  Refer to task-specific documentation for interpretation guidance")
    
    print("└─")
    
    print("\n" + "="*70)



def display_sequential_evaluation_results(metrics: Dict[str, Any]) -> None:
    """
    Display evaluation results for sequential attribution (multi-token generation).
    
    Args:
        metrics: Metrics dictionary from run_sequential_evaluation
    """
    if "error" in metrics:
        print(f"Evaluation Error: {metrics['error']}")
        return
    
    print("\n" + "="*70)
    print("SEQUENTIAL ATTRIBUTION EVALUATION RESULTS")
    print("="*70)
    
    # Display metadata
    if "_meta" in metrics:
        meta = metrics["_meta"]
        print(f"\nAttribution Matrix: {meta['matrix_shape']}")
        print(f"   Input tokens: {meta['num_input_tokens']}")
        print(f"   Generated tokens: {meta['num_generated_tokens']}")
        print(f"   Generated text: '{meta['generated_text']}'")
    
    # Sanity checks
    if "sanity" in metrics:
        _display_sequential_sanity_results(metrics["sanity"])
    
    # Faithfulness metrics
    if "faithfulness" in metrics:
        _display_sequential_faithfulness_results(metrics["faithfulness"])
    
    # Attribution dynamics (how patterns evolve during generation)
    if "dynamics" in metrics:
        _display_sequential_dynamics_results(metrics["dynamics"])
    
    # Stability
    if "stability" in metrics:
        _display_sequential_stability_results(metrics["stability"])
    
    print("\n" + "="*70)
    print("SEQUENTIAL EVALUATION COMPLETE")
    print("="*70)


def _display_sequential_faithfulness_results(faithfulness: Dict[str, Any]) -> None:
    """Display faithfulness results for sequential attribution."""
    
    print("\n" + "="*70)
    print("FAITHFULNESS METRICS - SEQUENTIAL ATTRIBUTION")
    print("="*70)
    
    # LOO correlation (if computed)
    if "loo_correlation" in faithfulness:
        print("\n┌─ LEAVE-ONE-OUT (LOO) CORRELATION")
        print("│")
        loo = faithfulness["loo_correlation"]
        if _eval_block_ok(loo):
            # Handle per-token LOO results
            if "aggregate" in loo:
                agg = loo["aggregate"]
                if _eval_block_ok(agg):
                    mean_corr = agg.get("mean_correlation", 0)
                    num_valid = agg.get("num_valid_tokens", 0)
                    num_failed = agg.get("num_failed_tokens", 0)
                    
                    quality = "Excellent" if mean_corr > 0.7 else "Good" if mean_corr > 0.5 else "Fair" if mean_corr > 0.3 else "Poor"
                    
                    print(f"│  Mean correlation: {mean_corr:.3f}")
                    print(f"│  Quality assessment: {quality}")
                    print(f"│  Valid tokens: {num_valid}")
                    if num_failed > 0:
                        print(f"│  Failed tokens: {num_failed}")
                    
                    print("│")
                    print("│  Interpretation:")
                    print("│    • Measures agreement between attributions and ground-truth importance")
                    print("│    • Higher correlation = better faithfulness")
                    print("│    • Computed per generated token, then aggregated")
                else:
                    print(f"│  Error: {agg['error']}")
            else:
                print(f"│  Error: {loo.get('error', 'Unknown error')}")
        else:
            print(f"│  Error: {loo['error']}")
        print("└─")
    
    # Note about inapplicable metrics
    if "_note" in faithfulness:
        print("\n┌─ INAPPLICABLE METRICS")
        print("│")
        print(f"│  Note: {faithfulness['_note']}")
        print("│")
        print("│  Why deletion/insertion curves don't apply:")
        print("│    • Sequential attribution explains each generated token independently")
        print("│    • Perturbing input tokens would change the generation trajectory")
        print("│    • This would invalidate the attribution matrix structure")
        print("│    • Use attribution dynamics and LOO correlation instead")
        print("└─")
    
    print("\n" + "="*70)


def _display_sequential_sanity_results(sanity: Dict[str, Any]) -> None:
    """Display sanity check results for sequential attribution."""
    
    print("\n" + "="*70)
    print("SANITY CHECKS - PER-TOKEN AND AGGREGATE")
    print("="*70)
    
    if "error" in sanity:
        print(f"\nError: {sanity['error']}")
        return
    
    aggregate = sanity.get("aggregate", {})
    per_token = sanity.get("per_token", [])
    
    # Aggregate summary
    print("\n┌─ AGGREGATE SUMMARY (Across All Generated Tokens)")
    print("│")
    
    if "numeric_validity" in aggregate:
        nv = aggregate["numeric_validity"]
        status = "PASS" if nv.get("all_tokens_valid") else "FAIL"
        print(f"│  Numeric Validity: {status}")
        print(f"│    Valid tokens: {nv.get('num_valid_tokens', 0)}/{len(per_token)}")
        if nv.get("num_invalid_tokens", 0) > 0:
            print(f"│    {nv['num_invalid_tokens']} tokens have NaN/Inf values")
    
    if "sensitivity" in aggregate:
        sens = aggregate["sensitivity"]
        status = "PASS" if sens.get("all_tokens_sensitive") else "WARNING"
        print(f"│  Sensitivity: {status}")
        print(f"│    Sensitive tokens: {sens.get('num_sensitive_tokens', 0)}/{len(per_token)}")
        print(f"│    Mean variance: {sens.get('mean_variance', 0):.6f}")
        if sens.get("num_insensitive_tokens", 0) > 0:
            print(f"│    {sens['num_insensitive_tokens']} tokens have low variance")
    
    if "conservation" in aggregate:
        cons = aggregate["conservation"]
        # Check if conservation is applicable (has target scalars)
        # applicable=False means no target scalars available (e.g., DLBacktrace)
        if cons.get("applicable") is False:
            # Explicitly not applicable
            print(f"│  Conservation: N/A")
            print(f"│    {cons.get('note', 'Not applicable for this method')}")
        elif "mean_error" in cons and "max_error" in cons:
            # Conservation metrics are available
            print(f"│  Conservation:")
            mean_error = cons.get('mean_error')
            max_error = cons.get('max_error')
            num_passed = cons.get('num_passed', 0)
            
            if mean_error is not None and max_error is not None:
                print(f"│    Mean error: {mean_error:.4%}")
                print(f"│    Max error: {max_error:.4%}")
                print(f"│    Passed tokens: {num_passed}/{len(per_token)}")
            else:
                # Shouldn't happen, but handle gracefully
                print(f"│    N/A (no target scalar available)")
        else:
            # No conservation data at all
            print(f"│  Conservation: Not computed")
    
    print("└─")
    
    # Per-token details (show first 3 and last 1 if many tokens)
    if per_token:
        print("\n┌─ PER-TOKEN DETAILS")
        print("│")
        
        tokens_to_show = per_token[:3] if len(per_token) > 4 else per_token
        
        for token_result in tokens_to_show:
            idx = token_result["token_index"]
            token_text = token_result.get("token_text", "?")
            
            print(f"│  Token {idx}: '{token_text}'")
            
            # Numeric validity
            nv = token_result.get("numeric_validity", {})
            if nv.get("all_valid"):
                print(f"│    Numeric validity: PASS")
            else:
                print(f"│    Numeric validity: FAIL (NaN={nv.get('has_nan')}, Inf={nv.get('has_inf')})")
            
            # Sensitivity
            sens = token_result.get("sensitivity", {})
            if sens.get("passed"):
                print(f"│    Sensitivity: PASS (variance={sens.get('variance', 0):.6f})")
            else:
                print(f"│    Sensitivity: WARNING (variance={sens.get('variance', 0):.6f})")
            
            # Conservation
            cons = token_result.get("conservation", {})
            if cons.get("relative_error") is not None:
                print(f"│    Conservation: {cons['relative_error']:.4%} error")
            else:
                print(f"│    Conservation: N/A (no target scalar)")
            
            print("│")
        
        if len(per_token) > 4:
            print(f"│  ... ({len(per_token) - 4} more tokens)")
            print("│")
            
            # Show last token
            last_token = per_token[-1]
            idx = last_token["token_index"]
            token_text = last_token.get("token_text", "?")
            print(f"│  Token {idx}: '{token_text}' (last)")
            
            nv = last_token.get("numeric_validity", {})
            sens = last_token.get("sensitivity", {})
            cons = last_token.get("conservation", {})
            
            cons_display = f"{cons['relative_error']:.4%}" if cons.get('relative_error') is not None else "N/A"
            
            print(f"│    Numeric: {'PASS' if nv.get('all_valid') else 'FAIL'}, "
                  f"Sensitivity: {'PASS' if sens.get('passed') else 'WARNING'}, "
                  f"Conservation: {cons_display}")
            print("│")
        
        print("└─")
    
    print("\n" + "="*70)


def _display_sequential_dynamics_results(dynamics: Dict[str, Any]) -> None:
    """Display attribution dynamics results for sequential attribution."""
    
    print("\n" + "="*70)
    print("ATTRIBUTION DYNAMICS - PATTERN EVOLUTION")
    print("="*70)
    
    if "attribution_dynamics" in dynamics:
        _display_attribution_dynamics(dynamics["attribution_dynamics"])
    
    print("\n" + "="*70)


def _display_attribution_dynamics(dynamics: Dict[str, Any]) -> None:
    """Display attribution dynamics results."""
    
    print("\n┌─ HOW ATTRIBUTION PATTERNS EVOLVE DURING GENERATION")
    print("│")
    
    if "error" in dynamics:
        print(f"│  Error: {dynamics['error']}")
        print("└─")
        return
    
    if not dynamics.get("applicable", False):
        print(f"│  Not applicable: {dynamics.get('reason', 'Unknown')}")
        print("└─")
        return
    
    print("│  What This Measures:")
    print("│     This shows how attribution patterns change when generating different tokens.")
    print("│     Changes are EXPECTED and NORMAL - different tokens naturally have different")
    print("│     importance patterns. This is descriptive, not a quality metric.")
    print("│")
    
    mean_corr = dynamics.get("mean_correlation", 0)
    std_corr = dynamics.get("std_correlation", 0)
    min_corr = dynamics.get("min_correlation", 0)
    max_corr = dynamics.get("max_correlation", 0)
    
    print("│  Pattern Similarity Statistics:")
    print(f"│    Mean correlation: {mean_corr:.3f}")
    print(f"│    Std correlation: {std_corr:.3f}")
    print(f"│    Range: [{min_corr:.3f}, {max_corr:.3f}]")
    print("│")
    print(f"│  Pattern Description: {dynamics.get('interpretation', 'N/A')}")
    print("│")
    
    # Show individual step correlations
    correlations = dynamics.get("correlations", [])
    if correlations:
        print("│  Step-to-Step Pattern Correlations:")
        for i, corr in enumerate(correlations):
            print(f"│    Step {i} → {i+1}: {corr:.3f}")
        print("│")
    
    print("│  Understanding the Values:")
    print("│    • High correlation (>0.8): Similar importance patterns across tokens")
    print("│    • Moderate correlation (0.4-0.8): Some variation in patterns")
    print("│    • Low correlation (<0.4): Diverse patterns (normal for diverse tokens)")
    print("│")
    print("│  Important Note:")
    print("│     Low correlation is NOT a problem - it just means different tokens")
    print("│     rely on different input features, which is expected behavior.")
    
    print("└─")


def _display_sequential_stability_results(stability: Dict[str, Any]) -> None:
    """Display stability results for sequential attribution."""
    
    print("\n" + "="*70)
    print("STABILITY ANALYSIS - SEQUENTIAL ATTRIBUTION")
    print("="*70)
    
    if "error" in stability:
        print(f"\nError: {stability['error']}")
        return
    
    aggregate = stability.get("aggregate", {})
    per_token = stability.get("per_token", [])
    
    if not aggregate:
        print("\nNo stability data available")
        return
    
    print("\n┌─ AGGREGATE STABILITY (Across All Generated Tokens)")
    print("│")
    
    status = "STABLE" if aggregate.get("is_stable") else "UNSTABLE"
    mean_corr = aggregate.get("mean_correlation", 0)
    min_corr = aggregate.get("min_correlation", 0)
    mean_jaccard = aggregate.get("mean_jaccard", 0)
    min_jaccard = aggregate.get("min_jaccard", 0)
    num_seeds = stability.get("num_seeds_tested", 0)  # Fix: Get from top level, not aggregate
    
    print(f"│  Overall Status: {status}")
    print(f"│  Seeds tested: {num_seeds}")
    print("│")
    print("│  Correlation Statistics:")
    print(f"│    Mean: {mean_corr:.3f}")
    print(f"│    Min: {min_corr:.3f}")
    print("│")
    print("│  Jaccard Overlap (Top-5 Tokens):")
    print(f"│    Mean: {mean_jaccard:.3f}")
    print(f"│    Min: {min_jaccard:.3f}")
    print("│")
    print(f"│  Stable tokens: {aggregate.get('num_stable_tokens', 0)}/{len(per_token)}")
    if aggregate.get("num_unstable_tokens", 0) > 0:
        print(f"│  Unstable tokens: {aggregate['num_unstable_tokens']}")
    
    print("└─")
    
    # Per-token stability (show all tokens for sequential attribution)
    if per_token:
        print("\n┌─ PER-TOKEN STABILITY DETAILS")
        print("│")
        
        # For sequential attribution, show all tokens (not just first 3)
        for token_stab in per_token:
            idx = token_stab["token_index"]
            is_stable = token_stab["is_stable"]
            mean_corr = token_stab["mean_correlation"]
            mean_jaccard = token_stab["mean_jaccard"]
            
            status_icon = "STABLE" if is_stable else "UNSTABLE"
            print(f"│  Token {idx}: {status_icon} "
                  f"(corr={mean_corr:.3f}, jaccard={mean_jaccard:.3f})")
        
        print("└─")
    
    print("\n" + "="*70)
