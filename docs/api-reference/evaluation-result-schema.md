# Evaluation result schema (`run_evaluation`)

`interpsuite.evaluation.run_metrics.run_evaluation` returns a nested JSON-serializable dict for `RunManifest.metrics` and CLI output.

## Top-level keys

- `sanity`: optional; sub-keys depend on `evaluation_config.sanity_checks`.
- `faithfulness`: optional; deletion/insertion, LOO, sequential notes.
- `dynamics`: optional; sequential attribution only.
- `stability`: optional; seed / sequential stability.
- `_meta`: sequential runs only; matrix shape and decoded text summary.

## Per-metric envelope (non-sequential and sequential leaves)

Each enabled metric is a dict that includes:

| Field | Meaning |
|-------|--------|
| `status` | `"ok"` \| `"failed"` \| `"skipped"` |
| (payload) | When `status` is `ok`, all keys from the underlying metric (e.g. `has_nan`, `auc`, `interpretation`) are merged alongside `status`. |
| `error` | When `status` is `failed`, human-readable message. |
| `reason` | When `status` is `skipped`, why the metric was not run. |

### Examples

```json
{
  "sanity": {
    "numeric_validity": {
      "status": "ok",
      "has_nan": false,
      "all_valid": true
    }
  },
  "faithfulness": {
    "deletion_curve": {
      "status": "failed",
      "error": "..."
    }
  }
}
```

Sequential `sanity` uses the same `status: ok` envelope; keys from `SequentialMetrics.compute_sanity_checks` (`per_token`, `aggregate`, etc.) are merged alongside `status`.

## Sequential layer-wise degradation

During multi-step generation, if layer-wise relevance collection fails for a single step, `ExplanationRun` emits a runtime warning and continues without layer-wise data for that step. The run still returns a valid attribution matrix where configured; interpretability of layer traces for that step is degraded, not aborted.

## Canonical tensor extraction

Faithfulness and sanity use `canonical_values_for_evaluation()` so DLBacktrace list-of-dicts and tensor canonicals are handled consistently. See `interpsuite.utils.canonical_values`.
