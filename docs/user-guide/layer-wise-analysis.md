# Layer-wise Analysis

Input attribution shows which tokens mattered; **layer-wise analysis** shows which parts of the model did the work. Enable it with `return_layer_wise=True` for LRP and Integrated Gradients; for DLBacktrace, per-layer neuron scores are resolved from the FX graph via `get_output_neuron_scores()`.

All of these methods live on `RawOutput` (the method-native object).

---

## Display

```python
raw = results["raw"]

raw.print_layer_wise_info_compact()   # signed sum per layer, one line each
raw.print_layer_wise_summary()        # top-10 layers, type breakdown, data access guide
```

`print_layer_wise_info_compact` prints each layer with its shape and signed contribution (`+` pushes toward the prediction, `-` pushes away). `print_layer_wise_summary` ranks the top layers by absolute contribution and breaks down layers by type.

---

## Per-neuron Scores

`get_neuron_scores` aggregates layer-wise neuron relevance across the batch and sequence/spatial dimensions, producing one score per neuron/filter per layer:

```python
# All tracked layers: Linear, Conv, Embedding, ReLU, RMSNorm, GELU, ...
neuron_scores = raw.get_neuron_scores(aggregate="mean")
# {layer_name: Tensor[neurons]}
```

| `aggregate` | Effect |
|---|---|
| `"sum"`, `"mean"`, `"max"` | Reduce **absolute** relevance (magnitude of participation) |
| `"signed_sum"`, `"signed_mean"`, `"signed_max"` | Keep the **sign**: positive means the neuron pushes the target up, negative means down |

The signed variants preserve attribution direction:

```python
signed_scores = raw.get_neuron_scores(aggregate="signed_mean")
# positive score → neuron pushes toward prediction; negative → pushes away
```

The reduction is shape-aware: for transformers `[batch, seq, hidden]` it keeps the hidden dim; for CNNs `[batch, channels, H, W]` it keeps the channel dim.

---

## Prunable Neuron Scores

For structural pruning, you usually want only weight-bearing layers:

```python
# Linear, Conv1d/2d/3d, Conv1D (GPT-2 style), Embedding only
prunable = raw.get_prunable_neuron_scores(aggregate="mean")
# {layer_name: Tensor[neurons]}  ← pass directly to your pruning library
```

Non-parametric layers (ReLU, LayerNorm, Dropout, pooling) are excluded because they cannot be structurally pruned. This works for all three layer-wise methods (LRP, IG, DLBacktrace) and all three tasks (DLBacktrace: GPU only, see [its requirements](../methods/dlbacktrace.md#requirements)).

---

## Per-layer Scalar Scores

To rank layers rather than neurons:

```python
layer_scores = raw.get_layer_scores(aggregate="sum")
# {layer_name: float}
top5 = sorted(layer_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
```

---

## Raw Neuron Tensors

The full per-neuron tensors are in metadata:

```python
tensors = raw.metadata["layer_wise_neuron_relevance"]
# {layer_name: Tensor[batch, seq_len, hidden_dim]}
q_proj  = tensors["model.layers.0.self_attn.q_proj"]
```

You can also access individual layers by name with `raw.get_layer_relevance(layer_name)` and list all tracked layers with `raw.list_layers()`.

---

## Attention-head Decomposition

`per_head_scores` reduces an attention layer's relevance to one score per head, which decomposes attributions to the attention-head level for circuit-style analysis:

```python
from interpsuite import per_head_scores, split_by_heads

q_proj = raw.metadata["layer_wise_neuron_relevance"]["model.layers.0.self_attn.q_proj"]

# One scalar per head
head_scores = per_head_scores(q_proj, n_heads=32)        # Tensor[32]

# Or reshape the hidden dim into (n_heads, d_head)
per_head = split_by_heads(q_proj, n_heads=32)            # [..., 32, d_head]
```

---

## Sequential Layer-wise Access

For sequential attribution, layer-wise data is accessible per generation step:

```python
seq_lw = raw.metadata["sequential_layer_wise"]

# Input tokens only at step 0
input_only = raw.get_layer_wise_input_only(step_idx=0)

# Generated tokens only at step 1
generated_only = raw.get_layer_wise_generated_only(step_idx=1)

# Full context at any step
full_context = raw.get_layer_wise_full_context(step_idx=2)
```

`print_layer_wise_info_compact` and `print_layer_wise_summary` automatically detect sequential data and aggregate across steps.

---

## DLBacktrace Output Neuron Scores

DLBacktrace stores relevance for the data inputs of each FX node, not outputs. To get output-channel scores for pruning, use `get_output_neuron_scores`, which resolves outputs via FX graph traversal:

```python
scores = raw.get_output_neuron_scores(
    aggregate="sum",
    model=model,            # for output-channel verification via weight.shape[0]
    layer_filter="prunable" # "prunable" (Linear/Conv*/Embedding) or "all"
)
```

For LRP and IG, `get_output_neuron_scores` delegates to `get_prunable_neuron_scores` / `get_neuron_scores`, since they store output activations directly. For DLBacktrace it performs a BFS through the FX graph children to find the matching output channels. `"all"` additionally includes shape-preserving leaf layers (SiLU, ReLU, GELU, …) that map cleanly 1:1 to an FX node.

---

## Next Steps

- [Neuron Importance Scoring](neuron-importance.md): aggregate these scores over a dataset
- [Multi-Method Comparison](multi-method-comparison.md): compare layer-wise scores across methods
