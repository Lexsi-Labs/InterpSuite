# Sequential Attribution

Single-token attribution explains one prediction; **sequential attribution** explains an entire generated sequence. Pass a `GenerationConfig` and `ExplanationRun` runs the generation loop, attributes each new token independently, and stacks the results into an `[n_input × n_generated]` matrix showing which prompt tokens drove each generated token.

---

## Basic Usage

```python
from interpsuite import ExplanationRun, MaxLogitTarget, LRPMethod, GenerationConfig

run = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=MaxLogitTarget(),
    method=LRPMethod(config={"return_layer_wise": True}),
    task_type="generation",
    tokenizer=tokenizer,                              # required for sequential mode
    generation_config=GenerationConfig(max_new_tokens=5),
    seed=42,
)

results = run.execute()

attr_matrix = results["canonical"].values             # Tensor[n_input, 5]
raw         = results["raw"]

print(f"Generated:  '{raw.metadata['generated_text']}'")
print(f"Matrix:     {attr_matrix.shape}")             # e.g. torch.Size([6, 5])
```

The model generates greedily, one token at a time. At each step the current context is attributed, the input-token columns are extracted, and the columns are stacked into the final matrix.

---

## Per-step Metadata

Each generation step records its token and target scalar:

```python
for step in raw.metadata["step_metadata"]:
    print(f"  Step {step['step']}: '{step['token_text']}'  "
          f"target logit: {step['target_scalar_value']:.4f}")
```

---

## Per-step Layer-wise Data

When `return_layer_wise=True`, layer-wise relevance is collected per step:

```python
seq_lw = raw.metadata.get("sequential_layer_wise")
if seq_lw:
    step0_neurons = seq_lw[0]["layer_wise_neuron_relevance"]
    # {layer_name: Tensor[batch, context_len, hidden_dim]}
```

The tensor shapes grow with context: step 0 has `n_input` positions, step 1 has `n_input + 1`, and so on. This is expected and correct for autoregressive generation.

You can also slice each step into input-only, generated-only, or full-context views:

```python
input_only     = raw.get_layer_wise_input_only(step_idx=0)
generated_only = raw.get_layer_wise_generated_only(step_idx=1)
full_context   = raw.get_layer_wise_full_context(step_idx=2)
```

See [Layer-wise Analysis](layer-wise-analysis.md#sequential-layer-wise-access) for details.

---

## DLBacktrace Generation

Saliency, Gradient x Input, Integrated Gradients, KernelSHAP, LRP and Value Zeroing (with `MaxLogitTarget`) and Attention Weights (with `GenerationTarget`) use `GenerationConfig` for sequential attribution; all seven were run for three tokens on GPT-2 and Llama-3.2-3B. DLBacktrace supports multi-token generation via `max_new_tokens` in its method config instead:

```python
from interpsuite import DLBacktraceMethod, GenerationTarget

method = DLBacktraceMethod(config={
    "dl_task": "generation",
    "tokenizer": tokenizer,
    "max_new_tokens": 5,
})

run = ExplanationRun(
    model=model, inputs=inputs,
    target_spec=GenerationTarget(),   # DLBacktrace uses GenerationTarget, not MaxLogitTarget
    method=method, task_type="generation",
)
```

DLBacktrace needs an NVIDIA GPU machine with the CUDA toolkit. A generation run compares DLBacktrace's first-token logits with the model's: check `results["raw"].metadata["first_token_check"]["reproduces_model"]` before using the scores. Which models it reproduces is on the [DLBacktrace page](../methods/dlbacktrace.md#requirements).

For multi-step DLBacktrace runs, `canonical.values` is the same `[n_input × n_generated]` attribution matrix as LRP/IG sequential, and the raw per-step trace is available in `raw.values["relevance_trace"]`.

---

## Memory Note

Sequential attribution stores per-step tensors. `GenerationConfig` emits a warning when `max_new_tokens > 50`, since memory grows with both the number of steps and the growing context length. Start small (e.g. 3–5 tokens) to verify your pipeline, then scale up.

---

## Evaluation

For sequential attribution, `display_evaluation_results` automatically routes to per-token sanity checks and attribution-dynamics analysis. Deletion/insertion curves are not applicable, because perturbing input tokens would change the generation trajectory. See [Evaluation](evaluation.md#sequential-evaluation).

---

## Next Steps

- [Layer-wise Analysis](layer-wise-analysis.md): decompose each step
- [Evaluation](evaluation.md): evaluate sequential runs
