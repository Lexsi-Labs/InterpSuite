"""Tests for interpsuite.evaluation — faithfulness, sanity, stability, agreement.

Uses a tiny synthetic CPU classifier (no pretrained / gated models, no network).
Faithfulness metrics are tested for structural correctness (curve shape, keys,
AUC bounds) rather than exact numeric values, since the synthetic model is
deterministic but arbitrary.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from interpsuite.core.output import CanonicalOutput
from interpsuite.evaluation.agreement import (
    compare_canonical_attributions,
    compare_token_attributions,
)
from interpsuite.evaluation.faithfulness import FaithfulnessMetrics
from interpsuite.evaluation.sanity import SanityMetrics
from interpsuite.evaluation.stability import StabilityMetrics
from interpsuite.evaluation.task_policy import (
    allowed_faithfulness_keys,
    default_evaluation_config,
    recommended_method_order,
)


# --------------------------------------------------------------------------
# Tiny synthetic text classifier (embedding-bag style; deterministic, CPU)
# --------------------------------------------------------------------------
class _TinyTextClassifier(nn.Module):
    """Maps token ids → 2-class logits. Token 0 (PAD) contributes nothing."""

    def __init__(self, vocab_size=20, num_classes=2):
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(vocab_size, 8, padding_idx=0)
        self.fc = nn.Linear(8, num_classes)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        emb = self.embed(input_ids)  # [B, T, 8]
        if attention_mask is not None:
            emb = emb * attention_mask.unsqueeze(-1)
        pooled = emb.mean(dim=1)  # [B, 8]
        return self.fc(pooled)


def _text_inputs():
    return {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
        "attention_mask": torch.ones(1, 5, dtype=torch.long),
    }


# --------------------------------------------------------------------------
# FaithfulnessMetrics.deletion_curve
# --------------------------------------------------------------------------
def test_deletion_curve_structure():
    model = _TinyTextClassifier()
    inputs = _text_inputs()
    relevance = torch.tensor([5.0, 1.0, 3.0, 0.5, 2.0])
    result = FaithfulnessMetrics.deletion_curve(
        model, inputs, relevance, steps=5, seed=42
    )
    assert set(["deletion_fractions", "confidences", "auc", "comprehensiveness"]).issubset(
        result.keys()
    )
    # steps+1 points (includes the 0.0 baseline)
    assert len(result["confidences"]) == 6
    assert len(result["deletion_fractions"]) == 6
    assert result["deletion_fractions"][0] == 0.0
    assert result["deletion_fractions"][-1] == pytest.approx(1.0)
    # confidences are valid probabilities
    assert all(0.0 <= c <= 1.0 for c in result["confidences"])


def test_deletion_curve_rejects_generation_inputs():
    model = _TinyTextClassifier()
    bad_inputs = {"input_ids": torch.tensor([[1, 2]]), "generated_ids": torch.tensor([[3]])}
    with pytest.raises(RuntimeError):
        FaithfulnessMetrics.deletion_curve(model, bad_inputs, torch.tensor([1.0, 2.0]))


def test_insertion_curve_structure():
    model = _TinyTextClassifier()
    inputs = _text_inputs()
    relevance = torch.tensor([5.0, 1.0, 3.0, 0.5, 2.0])
    result = FaithfulnessMetrics.insertion_curve(
        model, inputs, relevance, steps=4, seed=42
    )
    assert set(["insertion_fractions", "confidences", "auc", "sufficiency"]).issubset(
        result.keys()
    )
    assert len(result["confidences"]) == 5
    assert all(0.0 <= c <= 1.0 for c in result["confidences"])


def test_faithfulness_deterministic_with_seed():
    model = _TinyTextClassifier()
    inputs = _text_inputs()
    relevance = torch.tensor([5.0, 1.0, 3.0, 0.5, 2.0])
    r1 = FaithfulnessMetrics.deletion_curve(model, inputs, relevance, steps=5, seed=42)
    r2 = FaithfulnessMetrics.deletion_curve(model, inputs, relevance, steps=5, seed=42)
    assert r1["auc"] == pytest.approx(r2["auc"])
    assert r1["confidences"] == r2["confidences"]


# --------------------------------------------------------------------------
# SanityMetrics
# --------------------------------------------------------------------------
def test_check_numeric_validity_clean():
    rel = torch.tensor([1.0, 2.0, 3.0])
    result = SanityMetrics.check_numeric_validity(rel)
    assert result["has_nan"] is False
    assert result["has_inf"] is False
    assert result["all_valid"] is True
    assert result["min"] == pytest.approx(1.0)
    assert result["max"] == pytest.approx(3.0)


def test_check_numeric_validity_detects_nan():
    rel = torch.tensor([1.0, float("nan"), 3.0])
    result = SanityMetrics.check_numeric_validity(rel)
    assert result["has_nan"] is True
    assert result["all_valid"] is False


def test_check_numeric_validity_detects_inf():
    rel = np.array([1.0, np.inf, 3.0])
    result = SanityMetrics.check_numeric_validity(rel)
    assert result["has_inf"] is True
    assert result["all_valid"] is False


def test_check_numeric_validity_all_nan():
    rel = np.array([np.nan, np.nan])
    result = SanityMetrics.check_numeric_validity(rel)
    assert result["all_valid"] is False
    assert np.isnan(result["mean"])


def test_check_sensitivity_passes_for_varied():
    rel = torch.tensor([1.0, 5.0, -3.0, 8.0, 2.0])
    result = SanityMetrics.check_sensitivity(rel)
    assert result["passed"] is True
    assert result["is_all_zeros"] is False
    assert result["is_constant"] is False


def test_check_sensitivity_rejects_all_zeros():
    rel = torch.zeros(10)
    result = SanityMetrics.check_sensitivity(rel)
    assert result["passed"] is False
    assert result["is_all_zeros"] is True


def test_check_sensitivity_rejects_constant():
    rel = torch.full((10,), 3.0)
    result = SanityMetrics.check_sensitivity(rel)
    assert result["passed"] is False
    assert result["is_constant"] is True


# --------------------------------------------------------------------------
# StabilityMetrics
# --------------------------------------------------------------------------
def test_compare_runs_identical():
    co = CanonicalOutput(values=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), feature_space="token")
    result = StabilityMetrics.compare_runs(co, co)
    assert result["pearson_correlation"] == pytest.approx(1.0)
    assert result["spearman_rank_correlation"] == pytest.approx(1.0)
    assert result["top_k_jaccard_overlap"] == pytest.approx(1.0)


def test_compare_runs_anticorrelated():
    a = CanonicalOutput(values=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), feature_space="token")
    b = CanonicalOutput(values=torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0]), feature_space="token")
    result = StabilityMetrics.compare_runs(a, b)
    assert result["pearson_correlation"] == pytest.approx(-1.0)


def test_check_batch_order_stability_single_example():
    result = StabilityMetrics.check_batch_order_stability(
        lambda x: {"l0": torch.ones(4)}, inputs_list=[{"a": 1}]
    )
    assert result["is_stable"] is True
    assert result["n_shuffles_tested"] == 0


def test_check_batch_order_stability_order_invariant():
    # method_fn returns a fixed result regardless of order → perfectly stable
    def method_fn(inputs_list):
        return {"l0": torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])}

    inputs = [{"id": i} for i in range(5)]
    result = StabilityMetrics.check_batch_order_stability(
        method_fn, inputs_list=inputs, n_shuffles=3, seed=0
    )
    assert result["is_stable"] is True
    assert result["min_spearman"] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# agreement
# --------------------------------------------------------------------------
def test_compare_token_attributions_identical():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = compare_token_attributions(a, a, topk_sizes=(2,))
    assert result["pearson"] == pytest.approx(1.0)
    assert result["spearman"] == pytest.approx(1.0)
    assert result["top_k_jaccard"] == pytest.approx(1.0)
    assert result["n"] == 5


def test_compare_token_attributions_length_mismatch_raises():
    with pytest.raises(ValueError):
        compare_token_attributions(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))


def test_compare_token_attributions_empty():
    result = compare_token_attributions(np.array([]), np.array([]))
    assert result["n"] == 0
    assert np.isnan(result["pearson"])


def test_compare_canonical_attributions():
    a = CanonicalOutput(values=torch.tensor([1.0, 2.0, 3.0, 4.0]), feature_space="token")
    b = CanonicalOutput(values=torch.tensor([1.0, 2.0, 3.0, 4.0]), feature_space="token")
    result = compare_canonical_attributions(a, b)
    assert result["spearman"] == pytest.approx(1.0)
    assert result["aligned"]["length_mismatch"] is False


# --------------------------------------------------------------------------
# task_policy
# --------------------------------------------------------------------------
def test_allowed_faithfulness_keys_generation():
    keys = allowed_faithfulness_keys("generation")
    assert "deletion_curve" not in keys
    assert "loo_correlation" in keys


def test_allowed_faithfulness_keys_classification():
    keys = allowed_faithfulness_keys("text-classification")
    assert "deletion_curve" in keys
    assert "insertion_curve" in keys


def test_default_evaluation_config_classification():
    cfg = default_evaluation_config("text-classification")
    assert "sanity_checks" in cfg
    assert "faithfulness" in cfg
    assert "deletion_curve" in cfg["faithfulness"]


def test_default_evaluation_config_generation_has_dynamics():
    cfg = default_evaluation_config("generation")
    assert "dynamics" in cfg


def test_recommended_method_order():
    order = recommended_method_order()
    assert "LRP" in order
    assert "DLBacktrace" in order
    assert len(order) == len(set(order))


def test_resource_monitor_samples_memory_when_it_stops(monkeypatch):
    """stop() used to switch the monitor off before its last sample, so the peak was the starting value."""
    from interpsuite.core.monitor import ResourceMonitor
    readings = iter([1.0, 3.0, 3.0, 3.0])
    monitor = ResourceMonitor()
    monkeypatch.setattr(monitor, "_get_cpu_memory", lambda: next(readings))
    monitor.start()
    monitor.stop()
    assert monitor.peak_cpu_ram == 3.0


def test_requested_metrics_are_marked_failed_when_the_scores_cannot_be_read(monkeypatch):
    """A metric that was asked for must not vanish from the report when the canonical values are unreadable."""
    import torch
    from interpsuite.evaluation import run_metrics

    def _unreadable(*args, **kwargs):
        raise ValueError("no values")

    monkeypatch.setattr(run_metrics, "canonical_values_for_evaluation", _unreadable)
    config = {"sanity_checks": {"numeric_validity": True, "sensitivity": True},
              "faithfulness": {"deletion_curve": True, "insertion_curve": True},
              "stability": {"enabled": True}}
    result = {"canonical": object(), "raw": type("Raw", (), {"metadata": {}})()}
    metrics = run_metrics.run_evaluation(result, torch.nn.Linear(2, 2), {"input_ids": torch.zeros(1, 2)},
                                         "text-classification", config)
    assert metrics["sanity"]["numeric_validity"]["status"] == "failed"
    assert metrics["sanity"]["sensitivity"]["status"] == "failed"
    assert metrics["faithfulness"]["deletion_curve"]["status"] == "failed"
    assert metrics["faithfulness"]["insertion_curve"]["status"] == "failed"
    assert metrics["stability"]["status"] == "failed"


def test_requested_metrics_are_marked_failed_when_the_output_has_no_values():
    """The reader returns None for an empty output (it does not raise); the metrics must still be reported."""
    import torch
    from interpsuite.evaluation import run_metrics
    from interpsuite.evaluation.evaluator import _get_overall_status
    result = {"canonical": type("Canonical", (), {"values": []})(), "raw": type("Raw", (), {"metadata": {}})()}
    config = {"sanity_checks": {"numeric_validity": True}, "stability": {"enabled": True}}
    metrics = run_metrics.run_evaluation(result, torch.nn.Linear(2, 2), {"input_ids": torch.zeros(1, 2)},
                                         "text-classification", config)
    assert metrics["sanity"]["numeric_validity"]["status"] == "failed"
    assert metrics["stability"]["status"] == "failed"
    assert _get_overall_status(metrics) == "FAIL"            # a failed stability check is not a PASS
