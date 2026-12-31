"""Tests for interpsuite.query — aggregators, reshape, selector validation.

Pure-tensor tests on synthetic neuron-score dicts. CPU-only, deterministic.
"""

import pytest
import torch

from interpsuite.query.aggregators import percentile_filter, rank, threshold, topk
from interpsuite.query.reshape import (
    per_head_scores,
    reduce_layer_tensor,
    reduce_layer_tensors,
    split_by_heads,
)
from interpsuite.query.selector import InterpQuery


# --------------------------------------------------------------------------
# aggregators.topk
# --------------------------------------------------------------------------
def test_topk_per_layer_keeps_largest():
    scores = {"l0": torch.tensor([1.0, 5.0, 2.0, 4.0])}
    out = topk(scores, k=2, per_layer=True)
    # keeps 5.0 and 4.0; others zeroed
    assert torch.allclose(out["l0"], torch.tensor([0.0, 5.0, 0.0, 4.0]))


def test_topk_absolute_vs_signed():
    scores = {"l0": torch.tensor([-9.0, 1.0, 2.0])}
    abs_out = topk(scores, k=1, by="absolute")
    assert torch.allclose(abs_out["l0"], torch.tensor([-9.0, 0.0, 0.0]))
    signed_out = topk(scores, k=1, by="signed")
    assert torch.allclose(signed_out["l0"], torch.tensor([0.0, 0.0, 2.0]))


def test_topk_global():
    scores = {"a": torch.tensor([1.0, 8.0]), "b": torch.tensor([9.0, 2.0])}
    out = topk(scores, k=2, per_layer=False)
    # global top-2 = 9.0 (b) and 8.0 (a)
    assert torch.allclose(out["a"], torch.tensor([0.0, 8.0]))
    assert torch.allclose(out["b"], torch.tensor([9.0, 0.0]))


def test_topk_k_larger_than_layer_keeps_all():
    scores = {"l0": torch.tensor([1.0, 2.0])}
    out = topk(scores, k=10, per_layer=True)
    assert torch.allclose(out["l0"], torch.tensor([1.0, 2.0]))


def test_topk_invalid_k_raises():
    with pytest.raises(ValueError):
        topk({"l0": torch.tensor([1.0])}, k=0)


def test_topk_empty_dict():
    assert topk({}, k=3) == {}


# --------------------------------------------------------------------------
# aggregators.threshold
# --------------------------------------------------------------------------
def test_threshold_filters_below_value():
    scores = {"l0": torch.tensor([0.1, 5.0, 0.2, 3.0])}
    out = threshold(scores, value=1.0)
    assert torch.allclose(out["l0"], torch.tensor([0.0, 5.0, 0.0, 3.0]))


def test_threshold_signed():
    scores = {"l0": torch.tensor([-5.0, 2.0, 0.5])}
    out = threshold(scores, value=1.0, by="signed")
    # only 2.0 > 1.0 (signed comparison)
    assert torch.allclose(out["l0"], torch.tensor([0.0, 2.0, 0.0]))


# --------------------------------------------------------------------------
# aggregators.percentile_filter
# --------------------------------------------------------------------------
def test_percentile_filter_keeps_top_fraction():
    scores = {"l0": torch.arange(10, dtype=torch.float32)}
    out = percentile_filter(scores, p=80.0, per_layer=True)
    # values >= 80th percentile survive; small values zeroed
    survivors = (out["l0"] != 0).sum().item()
    assert 1 <= survivors <= 3
    assert out["l0"][-1].item() == pytest.approx(9.0)


def test_percentile_filter_invalid_p_raises():
    with pytest.raises(ValueError):
        percentile_filter({"l0": torch.tensor([1.0])}, p=100.0)


# --------------------------------------------------------------------------
# aggregators.rank
# --------------------------------------------------------------------------
def test_rank_descending_per_layer():
    scores = {"l0": torch.tensor([3.0, 1.0, 2.0])}
    ranks = rank(scores, descending=True, per_layer=True)
    # highest value (3.0) → rank 0
    assert ranks["l0"].tolist() == [0, 2, 1]
    assert ranks["l0"].dtype == torch.long


def test_rank_global_covers_all_positions():
    scores = {"a": torch.tensor([10.0]), "b": torch.tensor([5.0, 20.0])}
    ranks = rank(scores, per_layer=False)
    flat = torch.cat([ranks["a"], ranks["b"]])
    assert sorted(flat.tolist()) == [0, 1, 2]


# --------------------------------------------------------------------------
# reshape.reduce_layer_tensor
# --------------------------------------------------------------------------
def test_reduce_full_returns_unchanged():
    t = torch.randn(1, 4, 8)
    out = reduce_layer_tensor(t, "full")
    assert torch.equal(out, t)


def test_reduce_neuron_1d_transformer():
    # [batch=1, seq=2, hidden=3]
    t = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    out = reduce_layer_tensor(t, "neuron_1d", signed=True, aggregate="sum")
    # reduce batch+seq → [5, 7, 9]
    assert out.shape == (3,)
    assert torch.allclose(out, torch.tensor([5.0, 7.0, 9.0]))


def test_reduce_neuron_1d_conv_keeps_channels():
    t = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    out = reduce_layer_tensor(t, "neuron_1d", signed=True, aggregate="sum")
    assert out.shape == (2,)
    assert torch.allclose(out, torch.tensor([6.0, 22.0]))


def test_reduce_position_1d_transformer():
    t = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    out = reduce_layer_tensor(t, "position_1d", signed=True, aggregate="sum")
    # keep seq → [6, 15]
    assert out.shape == (2,)
    assert torch.allclose(out, torch.tensor([6.0, 15.0]))


def test_reduce_position_neuron_2d():
    t = torch.randn(1, 5, 7)
    out = reduce_layer_tensor(t, "position_neuron_2d", signed=True)
    assert out.shape == (5, 7)


def test_reduce_scalar():
    t = torch.ones(1, 3, 4)
    out = reduce_layer_tensor(t, "scalar", signed=True, aggregate="sum")
    assert out.shape == ()
    assert out.item() == pytest.approx(12.0)


def test_reduce_signed_neuron_1d_keeps_sign():
    t = torch.tensor([[[-1.0, -2.0], [-3.0, -4.0]]])
    out = reduce_layer_tensor(t, "signed_neuron_1d", aggregate="sum")
    assert torch.all(out < 0)


def test_reduce_unsigned_takes_abs():
    t = torch.tensor([[[-1.0, -2.0], [-3.0, -4.0]]])
    out = reduce_layer_tensor(t, "neuron_1d", signed=False, aggregate="sum")
    assert torch.all(out > 0)


def test_reduce_layer_tensors_dict():
    tensors = {"a": torch.ones(1, 2, 3), "b": torch.ones(1, 2, 3)}
    out = reduce_layer_tensors(tensors, "neuron_1d", signed=True)
    assert set(out.keys()) == {"a", "b"}
    assert out["a"].shape == (3,)


def test_reduce_layer_tensors_invalid_mode_raises():
    with pytest.raises(ValueError):
        reduce_layer_tensors({"a": torch.ones(1, 2)}, "nonsense")


# --------------------------------------------------------------------------
# reshape.split_by_heads / per_head_scores
# --------------------------------------------------------------------------
def test_split_by_heads():
    t = torch.randn(2, 3, 8)
    out = split_by_heads(t, n_heads=4)
    assert out.shape == (2, 3, 4, 2)


def test_split_by_heads_non_divisible_raises():
    with pytest.raises(ValueError):
        split_by_heads(torch.randn(2, 3, 7), n_heads=4)


def test_split_by_heads_invalid_n_heads_raises():
    with pytest.raises(ValueError):
        split_by_heads(torch.randn(2, 8), n_heads=0)


def test_per_head_scores_shape():
    t = torch.randn(1, 4, 16)
    out = per_head_scores(t, n_heads=8, aggregate="sum")
    assert out.shape == (8,)


# --------------------------------------------------------------------------
# selector.InterpQuery — validation (no model execution)
# --------------------------------------------------------------------------
def _query():
    return InterpQuery(model=torch.nn.Linear(2, 2), inputs={"input_ids": torch.zeros(1, 2)})


def test_query_layers_invalid_kind_raises():
    with pytest.raises(ValueError):
        _query().layers(kind="not-a-kind")


def test_query_neurons_invalid_by_raises():
    with pytest.raises(ValueError):
        _query().neurons(by="weird")


def test_query_neurons_invalid_aggregate_raises():
    with pytest.raises(ValueError):
        _query().neurons(aggregate="median")


def test_query_shape_invalid_mode_raises():
    with pytest.raises(ValueError):
        _query().shape(mode="nonexistent")


def test_query_rows_invalid_seq_raises():
    with pytest.raises(ValueError):
        _query().rows(seq=(1, 2, 3))


def test_query_run_without_methods_raises():
    with pytest.raises(ValueError):
        _query().run()


def test_query_fluent_chaining_returns_self():
    q = _query()
    assert q.methods(["lrp"]) is q
    assert q.layers(kind="mlp") is q
    assert q.scale("minmax") is q
