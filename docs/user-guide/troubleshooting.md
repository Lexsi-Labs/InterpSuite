# Troubleshooting

Common issues and their fixes when using InterpSuite.

---

## Installation

### LXT or DLBacktrace patching fails

**Cause**: version mismatch. LXT's transformer patching and DLBacktrace's FX tracing depend on exact versions.

**Fix**: ensure the pinned versions are installed (`torch==2.6.0`, `transformers>=4.52.3`, `lxt==2.1.0`, `dl-backtrace==0.1.13`) and install with the CUDA index URL:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
    git+https://github.com/Lexsi-Labs/interpsuite.git@main
```

---

## Targets and Tasks

### "X target is only valid for {tasks}, not Y"

**Cause**: the target does not match the task. For example, `MaxLogitTarget` is generation-only; `ContrastiveTarget` is classification-only.

**Fix**: pick a target valid for your `task_type`. See [Target Specifications](target-specifications.md).

### "Generation tasks must use GenerationTarget"

**Cause**: a scalar target (e.g. `LogitTarget`) was used with DLBacktrace on a generation task. DLBacktrace does not optimize a scalar.

**Fix**: use `GenerationTarget()` for DLBacktrace generation. Use `MaxLogitTarget()` for LRP/IG generation.

### "Semantic mismatch: task_type != dl_task"

**Cause**: the DLBacktrace `dl_task` config does not match the run's `task_type`.

**Fix**: make them identical, e.g. `task_type="generation"` and `config={"dl_task": "generation"}`.

---

## Sequential Attribution

### "Sequential attribution requires 'tokenizer'"

**Cause**: a `generation_config` was passed without a tokenizer.

**Fix**: pass `tokenizer=` to `ExplanationRun` when using `GenerationConfig`.

### High memory during sequential runs

**Cause**: per-step tensors are stored, and context length grows each step. `GenerationConfig` warns when `max_new_tokens > 50`.

**Fix**: start with a small `max_new_tokens` (3–5) to validate, then scale. Use [chunked storage](artifact-storage.md#chunked-layer-wise-storage) to keep saved artifacts small.

---

## Layer-wise Analysis

### "Layer-wise information not available"

**Cause**: the method was run without `return_layer_wise=True`, or the method does not support it.

**Fix**: set `return_layer_wise=True` in the method config (LRP/IG). Saliency and Gradient×Input do not emit layer-wise neuron data.

### Empty `MultiMethodBundle` / consensus

**Cause**: all bundled methods lack neuron data (e.g. only Saliency / Gradient×Input).

**Fix**: include at least one of LRP, Integrated Gradients, or DLBacktrace.

---

## GPU

### `RuntimeError: InterpSuite cannot run on this GPU: ...`

**Cause**: the model is on a GPU that the installed torch was not built for. The pinned `torch==2.6.0` supports CUDA compute capabilities 5.0 to 9.0. An RTX 50 series or RTX PRO 6000 Blackwell card has capability 12.0. torch itself only warns there, and an attribution run then stalls with the GPU idle, so `ExplanationRun.execute()` and `GenerationAttributor.explain()` stop before the first forward pass. The message names the card and the torch build.

**Fix**: move the model and the inputs to the CPU (`model.to("cpu")`), or use a GPU with compute capability 9.0 or lower (for example T4, L4, A100, H100, RTX 6000 Ada), or install the torch 2.7.1 build given under [GPUs newer than torch 2.6.0](../getting-started/installation.md), which was checked on a Blackwell card. To check a machine without running anything:

```python
import interpsuite
print(interpsuite.unsupported_gpu_reason("cuda:0"))   # None when torch can use the card
```

---

## DLBacktrace

### `ImportError: DLBacktraceMethod cannot run: ...`

**Cause**: `dl-backtrace` could not be imported. The message gives the reason: the package is not installed, `setuptools` is missing, or its import-time CUDA kernel build failed because the machine has no CUDA toolkit.

**Fix**: follow the message. `interpsuite.dlbacktrace_status()` returns the same reason without running anything. On a CPU-only machine use `LRPMethod` instead.

One reason needs no action since this release: `Ninja is required to load C++ extensions`. torch builds the kernel with `ninja` and looks for it on `PATH`. When Python is started by its full path without activating the environment (a Jupyter kernel, a service, an IDE), the environment's own `ninja` is not on `PATH`. InterpSuite now adds the environment's scripts directory to `PATH` before the import when `ninja` is there. If the message still appears, `ninja` is not installed: `pip install ninja`.

### FX tracing fails on bfloat16

**Cause**: DLBacktrace's relevance propagation calls `.numpy()` internally and requires float32.

**Fix**: when using `ImportanceScorer`, this is handled automatically (the model is cast to float32 per sample). For manual runs, cast the model to float32 first.

### DLBacktrace slow on long sequences

**Cause**: DLBacktrace re-traces the FX graph for each new sequence length.

**Fix**: cap sequence length (e.g. `max_length=256`), especially for C4. This is why the built-in C4 loader always truncates.

---

## Evaluation

### Stability check reports "requires method_fn"

**Cause**: stability and randomization checks re-run the attribution, which needs a callable.

**Fix**: pass a `method_fn(model, inputs) -> CanonicalOutput` to `run_comprehensive_evaluation`.

### Deletion/insertion not computed for generation

**Cause**: these curves are not applicable to generation, because perturbing inputs changes the generation trajectory.

**Fix**: this is expected. Rely on LOO correlation and stability for generation tasks.

---

## Reproducibility

### Results differ between runs

**Cause**: missing or `None` seed, or non-deterministic model ops.

**Fix**: pass `seed=` to `ExplanationRun`. The seed-stability check intentionally uses different seeds to measure variation.

---

## Still stuck?

Open an issue at [github.com/Lexsi-Labs/interpsuite/issues](https://github.com/Lexsi-Labs/interpsuite/issues) with the model, task type, method, and the full traceback.
