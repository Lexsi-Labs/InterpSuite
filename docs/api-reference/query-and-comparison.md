# Query & Comparison API

The orchestration layer: fluent multi-method queries, cross-method bundles, consensus, method ranking, dataset calibration, and cross-model sweeps.

---

## InterpQuery

Fluent builder that runs several methods and aligns them into a `MultiMethodBundle`.

::: interpsuite.query.selector.InterpQuery
    options:
      show_root_heading: false
      members:
        - methods
        - target
        - task
        - layers
        - rows
        - neurons
        - scale
        - shape
        - run

---

## MultiMethodBundle

Aligns per-method neuron scores and computes agreement / disagreement.

::: interpsuite.multi.bundle.MultiMethodBundle
    options:
      show_root_heading: false
      members:
        - agreement
        - disagreement_zones
        - neuron_score
        - common_layers
        - to_dataframe

---

## consensus

Rank-based consensus aggregation over a bundle.

::: interpsuite.multi.consensus.consensus
    options:
      show_root_heading: false

---

## MethodRecommender

Runs candidate methods, evaluates each, gates on sanity, and returns a ranked list.

::: interpsuite.multi.recommender.MethodRecommender
    options:
      show_root_heading: false
      members:
        - __init__
        - rank

::: interpsuite.multi.recommender.MethodRanking

---

## CalibrationRunner

Aggregates one method's per-neuron scores across a dataset.

::: interpsuite.calibration.runner.CalibrationRunner
    options:
      show_root_heading: false
      members:
        - __init__
        - run

::: interpsuite.calibration.runner.CalibrationResult

---

## ModelSweep

Runs one method across several models and reduces each to a `ModelSummary`.

::: interpsuite.sweep.sweep.ModelSweep
    options:
      show_root_heading: false
      members:
        - run

::: interpsuite.sweep.sweep.compare_summaries

::: interpsuite.sweep.sweep.summaries_to_dataframe

::: interpsuite.sweep.sweep.fingerprint_matrix

::: interpsuite.sweep.summary.ModelSummary

---

## Scaling & Reshaping

Normalize and reshape per-layer score tensors.

::: interpsuite.scaling.scalers.scale

::: interpsuite.query.reshape.reduce_layer_tensor

::: interpsuite.query.reshape.split_by_heads

::: interpsuite.query.reshape.per_head_scores

---

## Aggregators

Top-k, threshold, percentile, and rank filters over `{layer: Tensor}` dicts.

::: interpsuite.query.aggregators.topk

::: interpsuite.query.aggregators.threshold

::: interpsuite.query.aggregators.percentile_filter

::: interpsuite.query.aggregators.rank
