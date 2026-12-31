# Attention Weights and Value Zeroing

Two methods written for text generation that also work on classifiers. Neither needs gradients, and both take one
input at a time. They share the `ExplanationRun` / `InterpQuery` interface with the other six methods.

| Registry name | Class | Aliases | What a token's score is |
|---|---|---|---|
| `AttentionWeights` | `AttentionAttribution` | `attention`, `attn`, `attention_weights` | The attention from the query position to that token, averaged over layers and heads |
| `ValueZeroing` | `ValueZeroingAttribution` | `value_zeroing`, `vz` | How much the target drops when that token's embedding is zeroed (occlusion) |

---

## Attention Weights

The score of each input token is the attention *from* the position where the model makes its prediction *to* that
token, averaged over every layer and head. The query position (config `query_position`) is:

- `"auto"` (default): the first token (`[CLS]` / `<s>`) for encoder classifiers such as BERT, DistilBERT and
  RoBERTa, whose classification head reads it; the last non-padding token for generators and GPT-style classifiers;
- `"first"`, `"last"`, or an integer position.

The position used, and why, is recorded in `results["raw"].metadata["query_position"]`.

```python
from interpsuite import ExplanationRun, LogitTarget, AttentionAttribution
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

name = "textattack/bert-base-uncased-SST-2"
tokenizer = AutoTokenizer.from_pretrained(name)
# "eager" attention returns the attention weights; SDPA and FlashAttention do not.
model = AutoModelForSequenceClassification.from_pretrained(name, attn_implementation="eager").eval()
inputs = tokenizer("This movie is great!", return_tensors="pt")

with torch.no_grad():
    pred_class = model(**inputs).logits.argmax(dim=-1).item()

results = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),   # recorded; attention itself does not depend on it
    method=AttentionAttribution(),                   # config={"query_position": "first"} to choose the position
    task_type="text-classification",
    seed=42,
    tokenizer=tokenizer,
).execute()

print(results["canonical"].values)                  # one score per token
print(results["raw"].metadata["query_position"])
```

Load the model with `attn_implementation="eager"`. A model that returns no attention weights makes a single
prediction raise a `ValueError`; inside `GenerationAttributor` (below) it gives a warning and uniform scores, and the
result records `metadata["attention_fallback"]`.

Attention weights show where the model *looks*, not what changes its output. Use them alongside a method with a
target, not instead of one.

---

## Value Zeroing (occlusion)

For each input position, Value Zeroing sets that token's embedding to zero (the position and segment embeddings and
the attention mask are kept) and records the drop in the target:

`score(token) = target(original input) - target(input with that token zeroed)`

It works on classifiers (logits `[batch, classes]`) and generators (logits `[batch, seq, vocab]`). The target comes
from the `target_spec` (`LogitTarget`, `ContrastiveTarget`, `MaxLogitTarget`, `LogProbTarget`); argmax-type targets
are frozen to the prediction on the unchanged input.

```python
from interpsuite import ExplanationRun, LogitTarget, ValueZeroingAttribution

results = ExplanationRun(
    model=model,
    inputs=inputs,
    target_spec=LogitTarget(class_idx=pred_class),
    method=ValueZeroingAttribution(),
    task_type="text-classification",
    seed=42,
).execute()

print(results["canonical"].values)                  # drop in the logit when each token is removed
```

!!! note "The name"
    Despite its registry name, this is occlusion (leave-one-out), not Value Zeroing as published by Mohebbi et al.
    (EACL 2023), which zeroes a token's value vector inside every attention layer. The name is kept for
    compatibility with saved results.

It costs one forward pass per input token.

---

## Attributing generated text: GenerationAttributor

`GenerationAttributor` generates `max_new_tokens` tokens greedily and runs one attribution per generated token. The
result is a `[src_len, tgt_len]` matrix: column `j` holds the scores of the prompt tokens for the `j`-th generated
token.

```python
from interpsuite import GenerationAttributor, get_attribution_matrix, GENERATION_METHODS
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").eval()

print(sorted(GENERATION_METHODS))
# ['attention', 'input_x_gradient', 'integrated_gradients', 'saliency', 'value_zeroing']

attr = GenerationAttributor(model, tokenizer, method="saliency", max_new_tokens=5)
raw = attr.explain("The capital of France is")
matrix = get_attribution_matrix(raw)                 # Tensor[src_len, 5]
print(matrix.shape)
```

- `GENERATION_METHODS` is the set of method names `GenerationAttributor` accepts.
- `method_config` is passed to the underlying method, e.g. `{"n_steps": 20}` for `"integrated_gradients"`.
- `explain(prompt, target_class_idx=None)`: by default each step explains its own top token (`MaxLogitTarget`);
  `target_class_idx` makes every step explain that token instead.
- `get_attribution_matrix(raw)` returns the matrix from any sequential-attribution `RawOutput` and raises a
  `ValueError` for any other output. `inseq_src_tgt(raw)` is a deprecated alias for it and will be removed.

See [Sequential Attribution](../user-guide/sequential-attribution.md) for `ExplanationRun` with
`task_type="generation"`.
