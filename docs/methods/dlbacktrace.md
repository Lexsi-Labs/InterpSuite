# DLBacktrace

DLBacktrace propagates relevance through the model's FX computation graph and follows its structure, including residual connections and attention. InterpSuite wraps the [DLBacktrace](https://github.com/Lexsi-Labs/DLBacktrace) library and adds an output-channel resolution layer for pruning.


## Overview

Unlike gradient-based methods, DLBacktrace traces the model into an FX graph and propagates relevance node by node, storing relevance for the data inputs of each node. This makes it graph-aware: a layer's output feeding into multiple children is handled correctly, even in DAG architectures (residual streams, skip connections).

### Key Features

- **Graph-structured**: relevance follows the actual FX computation graph
- **Task-level semantics**: explains task behavior, not a user-defined scalar
- **Output-channel resolution**: FX graph BFS resolves output scores for pruning
- **No patching**: re-traces the graph per call instead of monkey-patching


## Target Semantics

DLBacktrace does not optimize a scalar target. It explains task-level behavior via its own `run_task`. This is made explicit with `GenerationTarget` for generation, and the `TargetSpec` is metadata-only for classification:

```python
from interpsuite import DLBacktraceMethod, GenerationTarget, LogitTarget

# Classification — target is metadata-only
method = DLBacktraceMethod(config={"dl_task": "text-classification"})

# Generation — must use GenerationTarget
method = DLBacktraceMethod(config={
    "dl_task": "generation",
    "tokenizer": tokenizer,
    "max_new_tokens": 5,
})
```

`raw.target_scalar_value` is `None` for DLBacktrace, and the run records `target_semantics_applied = False`.

### Configuration

| Key | Type | Description |
|---|---|---|
| `dl_task` | str | `text-classification`, `image-classification`, or `generation`. Must match `task_type` |
| `tokenizer` | tokenizer | Required when `dl_task="generation"` |
| `max_new_tokens` | int | Tokens to generate (multi-token generation) |
| `attention_implementation` | str | `"auto"` (default): for a generation run the mask step that `dl-backtrace` mis-executes is neutralised (unpadded inputs), the run is checked against the model's logits, and it is repeated with eager attention if it does not reproduce them. `"loaded"` switches this off and keeps the loaded implementation |
| `allow_mismatch` | bool | A run that still does not reproduce the model raises a `RuntimeError`; `True` returns the scores with a warning instead |

Generation runs record the comparison in `results["raw"].metadata["first_token_check"]` (`reproduces_model`, `largest_logit_difference`, and the two predicted tokens).

!!! warning "dl_task must match task_type"
    InterpSuite enforces that `dl_task` equals the run's `task_type`. A mismatch raises a `RuntimeError`.


## Requirements

### GPU, CUDA toolkit, and versions

Check whether DLBacktrace can run on the current machine before calling it:

```python
import interpsuite

status = interpsuite.dlbacktrace_status()
print(status)  # {"available": True, "reason": None}
```

- **NVIDIA GPU + CUDA toolkit required.** `dl-backtrace` 0.1.13 compiles a CUDA kernel on import, so it needs `nvcc`, a C++ compiler, and `setuptools`. When unavailable, `status["reason"]` and `DLBacktraceMethod`'s `ImportError` state the exact cause (missing package, `setuptools`/`ninja`, or CUDA toolkit). Every other method works on CPU.
- **Supported GPUs.** Pinned `torch==2.6.0` supports CUDA compute capability ≤ 9.0 (T4, A100, L4, H100, RTX 6000 Ada). Newer Blackwell cards (RTX 50 series, RTX PRO 6000) fail with `Unknown CUDA arch (12.0)`. Using the `torch==2.7.1+cu128` override on the [installation page](../getting-started/installation.md) lets `dl-backtrace` 0.1.13 build and run on Blackwell (outside the pinned stack).
- **Pinned versions.** `dl-backtrace` 0.1.13 pins `torch==2.6.0` and `transformers==4.52.3` (and installs `tensorflow`). It cannot be imported with `transformers` 5.
- **`float32` required.** Relevance propagation calls `.numpy()` internally, so `bfloat16` breaks FX tracing. `ImportanceScorer` casts per sample automatically; for manual runs, cast the model to `float32` first.
- **Fresh instance per sequence length.** DLBacktrace re-traces the FX graph when input shape changes, so create a fresh `DLBacktraceMethod` per sample in dataset loops.

### Outputs and recovered token scores

- **Generation:** `raw.values["relevance_trace"]` holds one dict per generated token mapping each FX node to its relevance (per-token scores under `"input_ids"`). `canonical.values` is a 1D per-token vector for single-token generation, or an `[n_input × n_generated]` matrix for multi-token generation.
- **Text classification (BERT / DistilBERT / RoBERTa):** `dl-backtrace` leaves `"input_ids"` at zero and stops at the embedding-addition node. InterpSuite recovers token scores from that node (summed over the hidden axis), warns, and logs the node in `raw.metadata["token_relevance_source"]`.
- **Weak evidence on classifiers:** in an SST-2 deletion check (40 sentences, top 20% masked), recovered scores lowered predicted probability by 0.12 (DistilBERT), 0.15 (BERT), and 0.02 (RoBERTa), vs. 0.07 / 0.05 / 0.03 for random tokens and 0.27–0.32 for IG. Only BERT was clearly above random (2.5 SE).

### Causal mask safeguard (generation on GPU)

On CUDA with default fused (`sdpa`) attention, `dl-backtrace` 0.1.13 mis-executes `torch.all(dim=-1, keepdim=True)` inside `AttentionMaskConverter._unmask_unattended`, zeroing the causal mask silently.

For unpadded inputs, that step is a no-op, so InterpSuite replaces it with the identity while DLBacktrace runs, checks the first-token logits against the real model, and retries with eager attention if they differ (`config={"attention_implementation": "loaded"}` disables this). Checked on an RTX 6000 Ada (29 Dec 2026):

| Model | Before (vs. real model logits) | With safeguard |
|---|---|---|
| `GPT-2` | off by up to 69; same top token on 9/40 prompts | exact match on 12/12 prompts (max diff `0.0000`) |
| `Qwen3-0.6B` | off by up to 26; same top token on 1/12 | exact match on 12/12 (`0.0000`) |
| `Llama-3.2-1B` | off by up to 6.8; same top token on 21/40 | exact match on 12/12 (`0.0000`) |
| `Gemma-3-1B` | export fails ("All export strategies failed") | unsupported (no result) |

Key behavior and limits of the safeguard:

- **Audit fields:** every greedy generation run logs `raw.metadata["first_token_check"]`, `["attention_implementation"]`, and `["causal_mask_step_replaced"]`.
- **Mismatch handling:** if logits still differ by > 0.05 (ignoring prompt tokens affected by repetition penalty), the run raises `RuntimeError`. Pass `config={"allow_mismatch": True}` to downgrade to a `RuntimeWarning`.
- **Padded prompts:** left-padded inputs cannot use the identity replacement, so InterpSuite tries eager attention first and refuses unchecked padded modes (multi-prompt batches, sampling, beams) with `ValueError`.
- **Thread safety:** the mask patch is process-global during a run; do not run other models concurrently in other threads. `ImportanceScorer` goes through the same safeguard.

With the forward pass fixed, deletion scores improve sharply (40 prompts, top 20% tokens replaced): next-token log-prob dropped by **8.66** on Llama-3.2-1B (vs. 2.11 random, 2.97 without the fix, 3.79 IG, 12.17 LRP), **16.46** on Qwen3-0.6B (vs. 4.05 random), and **6.27** on GPT-2 (vs. 2.99 random).

<figure markdown>
  ![LRP, Integrated Gradients and DLBacktrace scores for the next token of Qwen3-0.6B](../assets/example-dlbacktrace-generation.png)
  <figcaption>One next token on <code>Qwen/Qwen3-0.6B</code> (float32): prompt "The Eiffel Tower is located in the city of", next token "Paris". DLBacktrace's first-token check matched the model (same token, largest logit difference 0.0). On this prompt it spreads relevance over every token, while LRP and Integrated Gradients concentrate on a few, with opposite signs on "The" and "of". Each row is divided by its largest absolute score. Drawn by <a href="https://github.com/Lexsi-Labs/InterpSuite/blob/main/docs/assets/make_figures.py">docs/assets/make_figures.py</a>.</figcaption>
</figure>

### Restored global state

Importing or running `dl-backtrace` disables Python warnings process-wide, sets `requires_grad=False` on all model parameters, and mutates default dtype, cuDNN/TF32 flags, determinism, and grad mode. InterpSuite restores all of these after import and after every run.


## Output-channel Resolution for Pruning

Because DLBacktrace stores relevance for node inputs, getting output-channel scores for pruning requires resolving the relevance that a layer's children attributed back to it. `get_output_neuron_scores` does this via a BFS through the FX graph:

```python
scores = raw.get_output_neuron_scores(
    aggregate="sum",
    model=model,             # for output-channel verification via weight.shape[0]
    layer_filter="prunable", # "prunable" (Linear/Conv*/Embedding) or "all"
)
```

- **Prunable layers** (Linear, Conv*, Embedding): BFS finds the child whose `all_wt` slice matches `weight.shape[0]`, summing across all matching children, as DLBacktrace's own evaluation loop does.
- **Shape-preserving leaves** (SiLU, ReLU, GELU, …): input shape equals output shape, so the node's relevance is used directly. Included only with `layer_filter="all"`.
- **Container types** (e.g. attention/decoder layers, RMSNorm with multiple FX nodes) are excluded: they have no single meaningful output tensor.

This graph-based resolution is what makes DLBacktrace usable for neuron-level pruning of DAG architectures, where a naive linear index shift would fail.


## Sequential Generation

For multi-token generation, set `max_new_tokens > 1`. The run produces a per-step `relevance_trace` in `raw.values["relevance_trace"]`, and `canonical.values` is the same `[n_input × n_generated]` matrix as LRP/IG sequential. See [Sequential Attribution](../user-guide/sequential-attribution.md#dlbacktrace-generation).


## Best Practices

- **Use `ImportanceScorer` for dataset-level pruning**: it handles float32 casting and per-sample re-tracing automatically.
- **Cap sequence length** (e.g. `max_length=256`): re-tracing per length is the main cost.
- **Use `layer_filter="all"`** if you want activation-layer scores in addition to weight-bearing layers.


## Common Issues

### FX tracing fails

Usually a dtype issue: ensure the model is float32. If a specific architecture cannot be traced, DLBacktrace is not supported for it (e.g. Gemma3 is not supported for DLBacktrace; see [Supported Models](../supported-models.md)).

### `visualize_dlbacktrace()` fails: Graphviz is missing

`raw.visualize_dlbacktrace()` draws the relevance graph with the Graphviz program `dot`, which is a system program, not
a Python package. Colab has it; elsewhere install it first (`apt-get install graphviz`, `conda install graphviz` or
`brew install graphviz`). Without it the call raises a `RuntimeError` that says so. The attribution itself does not
need Graphviz.

### Slow on long inputs

DLBacktrace re-traces per sequence length. Truncate inputs and process shorter sequences where possible.


## References

- [DLBacktrace](https://github.com/Lexsi-Labs/DLBacktrace): FX graph-based relevance propagation


## Next Steps

- [Neuron Importance Scoring](../user-guide/neuron-importance.md): DLBacktrace over a dataset
- [Layer-wise Analysis](../user-guide/layer-wise-analysis.md#dlbacktrace-output-neuron-scores): output-channel scores
