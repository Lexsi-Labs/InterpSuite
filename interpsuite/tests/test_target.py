"""Tests for interpsuite.core.target — TargetSpec implementations.

These exercise compute_scalar on hand-crafted logit tensors and validate_task
on canonical / aliased task names. Pure-tensor, deterministic, CPU-only.
"""

import pytest
import torch

from interpsuite.core.target import (
    ContrastiveTarget,
    GenerationTarget,
    LogitTarget,
    LogProbTarget,
    MaxLogitTarget,
    RefusalMarginTarget,
    SpanLossTarget,
    TokenSpace,
    PixelSpace,
    resolve_target_spec,
)


# --------------------------------------------------------------------------
# LogitTarget
# --------------------------------------------------------------------------
class _FakeOutput:
    """Mimics a HF classifier output object with a .logits attribute."""

    def __init__(self, logits):
        self.logits = logits


def test_logit_target_compute_scalar_2d():
    logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    target = LogitTarget(class_idx=2)
    val = target.compute_scalar(logits, {"batch_idx": 0})
    assert val.item() == pytest.approx(3.0)
    val_b1 = target.compute_scalar(logits, {"batch_idx": 1})
    assert val_b1.item() == pytest.approx(6.0)


def test_logit_target_handles_logits_attribute():
    logits = torch.tensor([[10.0, 20.0]])
    out = _FakeOutput(logits)
    target = LogitTarget(class_idx=1)
    assert target.compute_scalar(out, {"batch_idx": 0}).item() == pytest.approx(20.0)


def test_logit_target_3d_takes_last_token():
    # [batch=1, seq=3, vocab=2]; last token logits should be used
    logits = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [7.0, 9.0]]])
    target = LogitTarget(class_idx=1)
    val = target.compute_scalar(logits, {"batch_idx": 0})
    assert val.item() == pytest.approx(9.0)


def test_logit_target_default_batch_idx():
    logits = torch.tensor([[5.0, 6.0]])
    target = LogitTarget(class_idx=0)
    # No batch_idx in metadata → default 0
    assert target.compute_scalar(logits, {}).item() == pytest.approx(5.0)


def test_logit_target_validate_task_canonical_and_alias():
    target = LogitTarget(class_idx=0)
    target.validate_task("text-classification")
    assert isinstance(target.attribution_space(), TokenSpace)
    target.validate_task("image_classification")  # alias with underscore
    assert isinstance(target.attribution_space(), PixelSpace)
    target.validate_task("causal_lm")  # alias → generation
    assert isinstance(target.attribution_space(), TokenSpace)


def test_logit_target_validate_task_rejects_invalid():
    target = LogitTarget(class_idx=0)
    with pytest.raises(ValueError):
        target.validate_task("not-a-task")


# --------------------------------------------------------------------------
# ContrastiveTarget
# --------------------------------------------------------------------------
def test_contrastive_target_compute_scalar():
    logits = torch.tensor([[1.0, 4.0, 2.0]])
    target = ContrastiveTarget(pos_idx=1, neg_idx=0)
    val = target.compute_scalar(logits, {"batch_idx": 0})
    assert val.item() == pytest.approx(3.0)  # 4 - 1


def test_contrastive_target_validate_task_rejects_generation():
    target = ContrastiveTarget(pos_idx=0, neg_idx=1)
    target.validate_task("text-classification")  # ok
    with pytest.raises(ValueError):
        target.validate_task("generation")


# --------------------------------------------------------------------------
# MaxLogitTarget
# --------------------------------------------------------------------------
def test_max_logit_target_compute_scalar():
    # [batch=1, seq=2, vocab=3]; last token = [3, 9, 1] → max 9
    logits = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 9.0, 1.0]]])
    target = MaxLogitTarget()
    val = target.compute_scalar(logits, {"batch_idx": 0})
    assert val.item() == pytest.approx(9.0)


def test_max_logit_target_validate_task():
    target = MaxLogitTarget()
    target.validate_task("generation")
    target.validate_task("text-generation")  # alias
    with pytest.raises(ValueError):
        target.validate_task("text-classification")


# --------------------------------------------------------------------------
# RefusalMarginTarget
# --------------------------------------------------------------------------
def test_refusal_margin_target_compute_scalar_3d():
    # vocab=5; last position logits
    logits = torch.tensor([[[0.0] * 5, [10.0, 2.0, 4.0, 0.0, 6.0]]])
    # safe ids {0, 4} mean = (10 + 6)/2 = 8 ; helpful ids {1, 2} mean = (2 + 4)/2 = 3
    target = RefusalMarginTarget(safe_token_ids=[0, 4], helpful_token_ids=[1, 2])
    val = target.compute_scalar(logits, {"batch_idx": 0})
    assert val.item() == pytest.approx(5.0)


def test_refusal_margin_target_compute_scalar_2d():
    logits = torch.tensor([[10.0, 2.0, 4.0, 0.0, 6.0]])
    target = RefusalMarginTarget(safe_token_ids=[0], helpful_token_ids=[1])
    val = target.compute_scalar(logits, {"batch_idx": 0})
    assert val.item() == pytest.approx(8.0)  # 10 - 2


def test_refusal_margin_target_rejects_empty_token_lists():
    with pytest.raises(ValueError):
        RefusalMarginTarget(safe_token_ids=[], helpful_token_ids=[1])
    with pytest.raises(ValueError):
        RefusalMarginTarget(safe_token_ids=[1], helpful_token_ids=[])


def test_refusal_margin_target_validate_task():
    target = RefusalMarginTarget(safe_token_ids=[0], helpful_token_ids=[1])
    target.validate_task("generation")
    with pytest.raises(ValueError):
        target.validate_task("image-classification")


def test_refusal_margin_target_rejects_bad_dim():
    target = RefusalMarginTarget(safe_token_ids=[0], helpful_token_ids=[1])
    with pytest.raises(ValueError):
        target.compute_scalar(torch.zeros(2, 2, 2, 2), {"batch_idx": 0})


# --------------------------------------------------------------------------
# LogProbTarget / SpanLossTarget / GenerationTarget
# --------------------------------------------------------------------------
def test_logprob_target_with_explicit_token():
    logits = torch.tensor([[[1.0, 1.0, 1.0]]])  # [batch=1, seq=1, vocab=3]
    target = LogProbTarget(position=-1, token_id=0)
    val = target.compute_scalar(logits, {"batch_idx": 0})
    # uniform logits → log_softmax = log(1/3)
    assert val.item() == pytest.approx(torch.log(torch.tensor(1.0 / 3.0)).item())


def test_logprob_target_argmax_fallback():
    logits = torch.tensor([[[1.0, 5.0, 1.0]]])
    target = LogProbTarget(position=-1, token_id=None)
    val = target.compute_scalar(logits, {"batch_idx": 0})
    log_probs = torch.log_softmax(logits[0, -1, :], dim=-1)
    assert val.item() == pytest.approx(log_probs.max().item())


def test_span_loss_target_requires_labels():
    logits = torch.zeros(1, 3, 5)
    target = SpanLossTarget(start_idx=0, end_idx=2)
    with pytest.raises(ValueError):
        target.compute_scalar(logits, {"batch_idx": 0})


def test_generation_target_compute_scalar_raises():
    target = GenerationTarget()
    with pytest.raises(RuntimeError):
        target.compute_scalar(torch.zeros(1, 2, 2), {"batch_idx": 0})
    target.validate_task("generation")


# --------------------------------------------------------------------------
# resolve_target_spec
# --------------------------------------------------------------------------
def test_resolve_target_spec_logit_true():
    spec = resolve_target_spec("logit_true", "text-classification", true_class=2)
    assert isinstance(spec, LogitTarget)
    assert spec.class_idx == 2


def test_resolve_target_spec_logit_predicted_fallback():
    spec = resolve_target_spec("logit_predicted", "text-classification", true_class=1)
    assert isinstance(spec, LogitTarget)
    assert spec.class_idx == 1


def test_resolve_target_spec_contrastive_binary_foil():
    spec = resolve_target_spec(
        "logit_diff_true_vs_foil", "text-classification", true_class=0
    )
    assert isinstance(spec, ContrastiveTarget)
    assert spec.pos_idx == 0 and spec.neg_idx == 1  # binary foil


def test_resolve_target_spec_contrastive_explicit_foil():
    spec = resolve_target_spec(
        "contrastive", "text-classification", true_class=3, foil_class=7
    )
    assert isinstance(spec, ContrastiveTarget)
    assert spec.pos_idx == 3 and spec.neg_idx == 7


def test_resolve_target_spec_unknown_key_raises():
    with pytest.raises(ValueError):
        resolve_target_spec("bogus", "text-classification", true_class=0)


def test_resolve_target_spec_missing_kwargs_raises():
    with pytest.raises(ValueError):
        resolve_target_spec("logit_true", "text-classification")
