# Evaluation API

Run and report sanity, faithfulness, and stability checks against any result.

---

## run_comprehensive_evaluation

The main entry point: runs the configured checks with clean error handling.

::: interpsuite.evaluation.evaluator.run_comprehensive_evaluation
    options:
      show_root_heading: false

---

## display_evaluation_results

Prints a structured report. Auto-routes to sequential display for sequential attribution.

::: interpsuite.evaluation.evaluator.display_evaluation_results
    options:
      show_root_heading: false

---

## display_sequential_evaluation_results

::: interpsuite.evaluation.evaluator.display_sequential_evaluation_results
    options:
      show_root_heading: false

---

## run_evaluation

The lower-level function that `run_comprehensive_evaluation` wraps.

::: interpsuite.evaluation.run_metrics.run_evaluation
    options:
      show_root_heading: false

---

## Metric Classes

For building custom evaluation panels.

::: interpsuite.evaluation.faithfulness.FaithfulnessMetrics
    options:
      members:
        - deletion_curve
        - insertion_curve
        - loo_correlation

::: interpsuite.evaluation.sanity.SanityMetrics
    options:
      members:
        - check_numeric_validity
        - check_sensitivity
        - check_randomization

::: interpsuite.evaluation.stability.StabilityMetrics
    options:
      members:
        - compare_runs
        - check_batch_order_stability

---

## Agreement Helpers

Compare two canonical attributions directly.

::: interpsuite.evaluation.agreement.compare_canonical_attributions

::: interpsuite.evaluation.agreement.compare_token_attributions

Flatten canonical outputs to aligned 1D numpy vectors, for your own correlation or overlap code:

::: interpsuite.utils.canonical_values.canonical_to_flat_numpy

::: interpsuite.utils.canonical_values.compare_canonical_flat_shape

---

## Task Policy Helpers

Task-aware defaults used by the CLI and the experiment scripts.

::: interpsuite.evaluation.task_policy.allowed_faithfulness_keys

::: interpsuite.evaluation.task_policy.default_evaluation_config

::: interpsuite.evaluation.task_policy.recommended_method_order
