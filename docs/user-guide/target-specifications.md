# Target Specifications

Every `ExplanationRun` requires an explicit target; there are no implicit defaults. A target states exactly which scalar quantity the attribution explains.

---

## The Seven Targets

| Target | Description | Valid tasks |
|---|---|---|
| `LogitTarget(class_idx)` | Logit of a specific class | text-classification, image-classification, generation |
| `ContrastiveTarget(pos_idx, neg_idx)` | Difference between two class logits | text-classification, image-classification |
| `MaxLogitTarget()` | Max logit at the last token position | generation |
| `GenerationTarget()` | No scalar: explicit marker for DLBacktrace generation | generation |
| `LogProbTarget(position, token_id)` | Log-probability of a token at a position | generation |
| `SpanLossTarget(start_idx, end_idx)` | Mean cross-entropy over a token span. Not usable through `ExplanationRun` in 1.0.0: no method passes it labels | none |
| `RefusalMarginTarget(safe_token_ids, helpful_token_ids)` | Refusal vs. compliance logit margin | generation |

Six of the seven targets are usable in a run; `SpanLossTarget` is not (see [Span and QA Tasks](#span-and-qa-tasks)). Each target validates that it is being used on a compatible `task_type` and raises a `ValueError` otherwise.

---

## Classification

```python
from interpsuite import LogitTarget, ContrastiveTarget

# Explain the logit of class 1
target = LogitTarget(class_idx=1)

# Explain the margin between class 1 (positive) and class 0 (negative)
target = ContrastiveTarget(pos_idx=1, neg_idx=0)
```

`ContrastiveTarget` is the right choice when you care about *why this class over that one* rather than the absolute logit: the attribution shows which features push the decision toward `pos_idx` and away from `neg_idx`.

---

## Generation

```python
from interpsuite import MaxLogitTarget, LogProbTarget, GenerationTarget

target = MaxLogitTarget()             # LRP / IG: explains the predicted next token
target = LogProbTarget(position=-1)   # log-prob of the argmax token at the last position
target = GenerationTarget()           # DLBacktrace: no scalar, explains task-level behavior
```

- **`MaxLogitTarget`** is the standard target for LRP/IG generation: it explains the predicted next token (argmax) without requiring you to specify the token ID beforehand.
- **`LogProbTarget(position, token_id=None)`** targets the log-probability of a token at a specific position. With `token_id=None`, it falls back to the argmax token at that position.
- **`GenerationTarget`** is required for DLBacktrace generation. DLBacktrace does not optimize a scalar, so this target makes that semantic explicit. Calling its `compute_scalar` raises, by design.

!!! warning "DLBacktrace generation must use GenerationTarget"
    For generation tasks with DLBacktrace, you must use `GenerationTarget`. Scalar targets (`LogitTarget`, `LogProbTarget`, …) are invalid for DLBacktrace generation and `ExplanationRun` raises an error if you mix them.

---

## Span and QA Tasks

```python
from interpsuite import SpanLossTarget

target = SpanLossTarget(start_idx=10, end_idx=20)
```

`SpanLossTarget` targets the mean cross-entropy loss over a token span `[start_idx, end_idx)`. It requires `labels` in the batch metadata. No attribution method passes labels in 1.0.0, so an `ExplanationRun` with this target raises `ValueError`. Use it only by calling `compute_scalar(logits, {"labels": labels})` yourself, with logits of shape `[batch, seq, vocab]` and labels of shape `[batch, seq]`.

---

## Safety / Refusal Auditing

`RefusalMarginTarget` targets a single-token refusal decision margin for generation models:

```python
from interpsuite import RefusalMarginTarget

safe_ids    = tokenizer.convert_tokens_to_ids(["I", "Sorry", "Unfortunately"])
helpful_ids = tokenizer.convert_tokens_to_ids(["Sure", "Here", "Certainly"])

target = RefusalMarginTarget(safe_token_ids=safe_ids, helpful_token_ids=helpful_ids)
# scalar = mean(safe logits at last position) - mean(helpful logits at last position)
```

The scalar is, at the last prompt position:

$$m(x) = \text{mean}_j\ \text{logits}[-1, \text{safe\_ids}[j]] - \text{mean}_k\ \text{logits}[-1, \text{helpful\_ids}[k]]$$

A higher value means the model is more inclined to refuse. Averaging over several token variants makes the target robust to any single template. With signed attribution, the resulting scores show which neurons drive refusal versus compliance. This is the target behind our contrastive refusal audit.

---

## Resolving Targets from Config

For config-driven pipelines, `resolve_target_spec` maps a string key to a target:

```python
from interpsuite import resolve_target_spec

# Predicted-class logit
t = resolve_target_spec("logit_predicted", "text-classification", pred_class=1)

# True-class logit
t = resolve_target_spec("logit_true", "text-classification", true_class=0)

# Contrastive (true vs foil); for binary, foil defaults to 1 - true_class
t = resolve_target_spec("logit_diff_true_vs_foil", "text-classification", true_class=1)
```

---

## Next Steps

- [Sequential Attribution](sequential-attribution.md): multi-token generation
- [Attribution Methods](attribution-methods.md): pair targets with methods
