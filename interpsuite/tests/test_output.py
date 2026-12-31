"""Tests for interpsuite.core.output — RawOutput / CanonicalOutput.

Exercises neuron-score aggregation, layer-score reduction, layer access, and
canonical->numpy conversion on synthetic relevance tensors. CPU-only.
"""

import numpy as np
import pytest
import torch

from interpsuite.core.output import CanonicalOutput, RawOutput


def _raw_with_layerwise():
    """RawOutput carrying synthetic layer_wise_(neuron_)relevance metadata."""
    # Transformer-style layer [batch=1, seq=2, hidden=3]
    transformer_layer = torch.tensor([[[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]]])
    # Conv-style layer [batch=1, channels=2, H=2, W=2]
    conv_layer = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
    layer_wise_neuron = {"enc.layer.0": transformer_layer, "features.0": conv_layer}
    layer_wise = {
        "enc.layer.0": transformer_layer,
        "features.0": conv_layer,
    }
    layer_type_map = {"enc.layer.0": "Linear", "features.0": "Conv2d"}
    return RawOutput(
        values={"input_ids": torch.tensor([[1, 2]])},
        method_name="LRP",
        target_scalar_value=1.0,
        metadata={
            "layer_wise_neuron_relevance": layer_wise_neuron,
            "layer_wise_relevance": layer_wise,
            "layer_type_map": layer_type_map,
        },
    )


# --------------------------------------------------------------------------
# get_neuron_scores
# --------------------------------------------------------------------------
def test_get_neuron_scores_transformer_abs_sum():
    raw = _raw_with_layerwise()
    scores = raw.get_neuron_scores(aggregate="sum")
    # transformer: reduce batch+seq, keep hidden(3). abs values:
    # hidden0 = |1|+|4| = 5 ; hidden1 = |-2|+|5| = 7 ; hidden2 = |3|+|-6| = 9
    assert torch.allclose(scores["enc.layer.0"], torch.tensor([5.0, 7.0, 9.0]))
    assert scores["enc.layer.0"].shape == (3,)


def test_get_neuron_scores_conv_keeps_channels():
    raw = _raw_with_layerwise()
    scores = raw.get_neuron_scores(aggregate="sum")
    # conv: [1,2,2,2], reduce batch+spatial → keep 2 channels
    assert scores["features.0"].shape == (2,)
    # channel 0 = sum 0..3 = 6 ; channel 1 = sum 4..7 = 22
    assert torch.allclose(scores["features.0"], torch.tensor([6.0, 22.0]))


def test_get_neuron_scores_signed_preserves_sign():
    raw = _raw_with_layerwise()
    signed = raw.get_neuron_scores(aggregate="signed_sum")
    # hidden0 = 1+4 = 5 ; hidden1 = -2+5 = 3 ; hidden2 = 3-6 = -3
    assert torch.allclose(signed["enc.layer.0"], torch.tensor([5.0, 3.0, -3.0]))


def test_get_neuron_scores_unknown_aggregate_raises():
    raw = _raw_with_layerwise()
    with pytest.raises(ValueError):
        raw.get_neuron_scores(aggregate="median")


def test_get_neuron_scores_missing_metadata_raises():
    raw = RawOutput(values=None, method_name="LRP", target_scalar_value=None, metadata={})
    with pytest.raises(AttributeError):
        raw.get_neuron_scores()


# --------------------------------------------------------------------------
# get_prunable_neuron_scores
# --------------------------------------------------------------------------
def test_get_prunable_neuron_scores_filters_by_type():
    raw = _raw_with_layerwise()
    prunable = raw.get_prunable_neuron_scores()
    # Both Linear and Conv2d are prunable types
    assert set(prunable.keys()) == {"enc.layer.0", "features.0"}


def test_get_prunable_neuron_scores_excludes_non_prunable():
    raw = _raw_with_layerwise()
    raw.metadata["layer_type_map"]["enc.layer.0"] = "ReLU"
    prunable = raw.get_prunable_neuron_scores()
    assert "enc.layer.0" not in prunable
    assert "features.0" in prunable


# --------------------------------------------------------------------------
# get_layer_scores
# --------------------------------------------------------------------------
def test_get_layer_scores_sum():
    raw = _raw_with_layerwise()
    scores = raw.get_layer_scores(aggregate="sum")
    # enc.layer.0 abs sum = 1+2+3+4+5+6 = 21
    assert scores["enc.layer.0"] == pytest.approx(21.0)
    # features.0 abs sum = 0+1+...+7 = 28
    assert scores["features.0"] == pytest.approx(28.0)


def test_get_layer_scores_unknown_aggregate_raises():
    raw = _raw_with_layerwise()
    with pytest.raises(ValueError):
        raw.get_layer_scores(aggregate="bogus")


# --------------------------------------------------------------------------
# get_layer_relevance / list_layers
# --------------------------------------------------------------------------
def test_list_layers():
    raw = _raw_with_layerwise()
    layers = raw.list_layers()
    assert set(layers) == {"enc.layer.0", "features.0"}


def test_get_layer_relevance_known_layer():
    raw = _raw_with_layerwise()
    t = raw.get_layer_relevance("enc.layer.0")
    assert t.shape == (1, 2, 3)


def test_get_layer_relevance_unknown_layer_raises():
    raw = _raw_with_layerwise()
    with pytest.raises(KeyError):
        raw.get_layer_relevance("does.not.exist")


# --------------------------------------------------------------------------
# backward-compat aliases
# --------------------------------------------------------------------------
def test_pruning_scores_alias_matches_neuron_scores():
    raw = _raw_with_layerwise()
    a = raw.get_pruning_scores(aggregate="sum")
    b = raw.get_neuron_scores(aggregate="sum")
    assert a.keys() == b.keys()
    for k in a:
        assert torch.allclose(a[k], b[k])


def test_quantization_scores_alias_matches_layer_scores():
    raw = _raw_with_layerwise()
    assert raw.get_quantization_scores() == raw.get_layer_scores()


# --------------------------------------------------------------------------
# print_all_relevance_info guard
# --------------------------------------------------------------------------
def test_print_all_relevance_info_rejects_non_dlbacktrace():
    raw = _raw_with_layerwise()  # method LRP
    with pytest.raises(AttributeError):
        raw.print_all_relevance_info()


# --------------------------------------------------------------------------
# CanonicalOutput.to_numpy
# --------------------------------------------------------------------------
def test_canonical_to_numpy_tensor():
    co = CanonicalOutput(values=torch.tensor([1.0, 2.0, 3.0]), feature_space="token")
    arr = co.to_numpy()
    assert isinstance(arr, np.ndarray)
    np.testing.assert_allclose(arr, [1.0, 2.0, 3.0])


def test_canonical_to_numpy_non_tensor_raises():
    co = CanonicalOutput(values=[{"step": 0}], feature_space="token")
    with pytest.raises(TypeError):
        co.to_numpy()


def test_canonical_output_is_frozen():
    co = CanonicalOutput(values=torch.zeros(2), feature_space="token")
    with pytest.raises(Exception):
        co.feature_space = "pixel"


def test_visualize_dlbacktrace_without_graphviz_says_what_is_missing(monkeypatch):
    """Without the Graphviz program `dot` the call stops with a clear error before dl-backtrace draws anything."""
    import shutil
    calls = []
    context = type("ctx", (), {"visualize_dlbacktrace": lambda self, **kw: calls.append(kw)})()
    raw = RawOutput(values={"input_ids": torch.tensor([[0.1, 0.2]])}, method_name="DLBacktrace",
                    target_scalar_value=None, metadata={"dlbacktrace_context": context})
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="Graphviz"):
        raw.visualize_dlbacktrace(output_path="g")
    assert calls == []
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/dot")
    raw.visualize_dlbacktrace(output_path="g")
    assert calls == [{"output_path": "g"}]
