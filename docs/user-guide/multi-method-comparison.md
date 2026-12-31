# Multi-Method Comparison

When two methods disagree, you want to know where and by how much. InterpSuite's comparison layer runs several methods on the same input, aligns them on a shared layer grid, and quantifies their agreement, disagreement, and consensus.

<figure markdown>
  ![Downstream consumers and multi-method comparison pipeline](../assets/fig-consumers.png)
  <figcaption><code>InterpQuery</code> reads the same <code>RawOutput</code> and <code>CanonicalOutput</code> contract to build reconciled <code>MultiMethodBundle</code> comparisons, consensus rankings, and recommendations.</figcaption>
</figure>

---

## InterpQuery

`InterpQuery` is a fluent builder that runs several methods and aligns them into a `MultiMethodBundle`. It composes existing primitives (`ExplanationRun`, layer filters, scalers, aggregators) and adds no new attribution math.

```python
from interpsuite import InterpQuery, consensus, LogitTarget

bundle = (
    InterpQuery(model, inputs)
    .methods(["LRP", "IntegratedGradients"])
    .target(LogitTarget(class_idx=1))
    .task("text-classification")
    .layers(kind="mlp")           # filter to MLP layers
    .neurons(topk=64)             # keep top-64 neurons per layer
    .run()
)
```

### Builder methods

| Method | Purpose |
|---|---|
| `.methods([...])` | Which methods to run (names or aliases) |
| `.target(spec)` | The shared target specification |
| `.task(task_type, tokenizer=None)` | Task type (and tokenizer for generation) |
| `.layers(kind=, pattern=, explicit=)` | Filter layers by semantic kind, name pattern, or explicit list |
| `.rows(batch_idx=, seq=)` | Slice batch / sequence positions before reducing |
| `.neurons(topk=, threshold=, by=, aggregate=)` | Neuron-level filtering |
| `.shape(mode, signed=)` | Output shape contract (default: full tensor, signs preserved) |
| `.scale(fn, mode=)` | Apply a scaler (minmax, zscore, …) |
| `.run(seed=42)` | Execute and return a `MultiMethodBundle` |

Layer kinds include `mlp`, `attention`, `norm`, `conv`, `embedding`, `linear`, `pool`, `activation`, and `all`.

---

## MultiMethodBundle

The bundle aligns per-method neuron scores on the layers present in every method, and exposes agreement and disagreement queries.

```python
# Pairwise agreement between methods (Spearman, Pearson, rank overlap, Jaccard)
agreement_df = bundle.agreement(metric="spearman")

# Layers where methods fundamentally disagree (mean pairwise correlation < threshold)
flagged_layers = bundle.disagreement_zones(threshold=0.3)
```

`agreement` returns a pandas DataFrame indexed by method name. `per="layer"` (default) reduces each layer to a scalar and correlates the per-layer vectors; `per="neuron"` correlates full per-neuron vectors per layer and averages across layers.

!!! note "Methods without neuron data"
    Saliency and Gradient×Input do not produce layer-wise neuron data and are excluded from bundle alignment and consensus (the bundle warns once). They can still be run through `ExplanationRun` for attributions and evaluated through the evaluation pipeline.

---

## Consensus

`consensus` combines per-method neuron scores into a single consensus score per layer, using rank-based aggregation (more robust than raw-magnitude averaging, which is dominated by high-magnitude methods):

```python
from interpsuite import consensus

consensus_scores = consensus(bundle, strategy="rank_mean")
# {layer_name: Tensor[neurons]}
```

| Strategy | Description |
|---|---|
| `"rank_mean"` (default) | Mean of per-method ranks per neuron, mapped to `(0, 1]` (higher = better) |
| `"borda"` | Borda count: each method votes `(N - rank + 1)` points per neuron, summed |
| `"score_mean"` | Arithmetic mean of L1-normalized scores across methods |
| `"veto"` | The **best** normalized rank any method gives the neuron: one method ranking it high is enough |
| `"strict"` | The **worst** normalized rank: a neuron counts as important only if every method ranks it high |

You choose the strategy on each call; the default is `"rank_mean"`.

### When methods disagree: `veto` and `strict`

Averaging hides disagreement. With three neurons and two methods (normalized ranks, 1 = most important):

| Neuron | LRP | IG | `rank_mean` | `veto` | `strict` |
|---|---|---|---|---|---|
| A | 1.00 | 0.33 | 0.67 | **1.00** | 0.33 |
| B | 0.67 | 1.00 | 0.83 | 1.00 | **0.67** |
| C | 0.33 | 0.67 | 0.50 | 0.67 | 0.33 |

LRP ranks A first and IG ranks it last. `rank_mean` puts A in the middle; `veto` keeps it at the top (one method is enough); `strict` puts it at the bottom (not every method agrees).

- **`veto`** suits pruning: removing the lowest scores removes only neurons that *every* method ranks low. Every method has the same veto power, so there is no "leading" method to choose. Pruning a fixed fraction removes the same number of neurons as with any other strategy.
- **`strict`** suits the opposite question: which neurons do *all* methods agree are important (e.g. a small set to inspect or edit)?

```python
keep_scores = consensus(bundle, strategy="veto")     # prune the lowest of these
core_scores = consensus(bundle, strategy="strict")   # inspect the highest of these
```

### Ranking within a layer or across the model: `rank_scope`

By default (`rank_scope="layer"`) neurons are ranked within their own layer, so a score says how a neuron compares with the rest of *its* layer. For decisions across the whole model, such as pruning a fixed fraction of all neurons, rank all layers together:

```python
global_scores = consensus(bundle, strategy="veto", rank_scope="global")
```

With `rank_scope="global"`, all neurons of all common layers are ranked together (on |score|), so scores are comparable across layers. It works with `rank_mean`, `borda`, `veto` and `strict`; `score_mean` ignores it.

---

## MethodRecommender

To pick a method by faithfulness rather than by hand, `MethodRecommender` runs candidate methods, evaluates each on a multi-metric panel, gates out methods that fail sanity checks, and returns a ranked list. It never silently picks a winner.

```python
from interpsuite import MethodRecommender, LogitTarget

rec = MethodRecommender(candidates=["LRP", "IntegratedGradients", "Saliency"])
rankings = rec.rank(model, inputs, LogitTarget(class_idx=1),
                    task_type="text-classification")

for r in rankings:
    print(r.method, r.composite_score, r.criterion_scores)
```

Each `MethodRanking` records the method's criterion scores, composite score, whether it passed sanity, and a failure reason if not. The default composite weights LOO Spearman (0.5), deletion AUC (0.3), and insertion AUC (0.2). A disagreement warning is emitted when the top-1 method varies by criterion.

---

## CalibrationRunner

For dataset-level aggregation of a single method (rather than comparing methods on one input), use `CalibrationRunner`:

```python
from interpsuite import CalibrationRunner, LogitTarget

runner = CalibrationRunner(
    method_name="LRP",
    target_spec=LogitTarget(class_idx=1),
    task_type="text-classification",
    reduce="mean",            # mean | median | sum | topk_freq across samples
    shape_mode="neuron_1d",
    signed=False,
)
result = runner.run(model, batches, layer_kind="mlp")
# result.neuron_importance: {layer_name: Tensor[neurons]}
```

`CalibrationRunner` is the primitive behind [`ModelSweep`](cross-model-comparison.md).

---

## Next Steps

- [Cross-Model Comparison](cross-model-comparison.md): compare attribution profiles across architectures
- [Evaluation](evaluation.md): the metrics behind `MethodRecommender`
