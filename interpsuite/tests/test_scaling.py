"""Tests for interpsuite.scaling.scalers — neuron-score normalizers.

Pure-tensor tests on synthetic score dicts. CPU-only.
"""

import pytest
import torch

from interpsuite.scaling.scalers import (
    absolute,
    minmax,
    percentile,
    scale,
    signed_log,
    zscore,
)


# --------------------------------------------------------------------------
# minmax
# --------------------------------------------------------------------------
def test_minmax_per_layer_maps_to_unit_range():
    scores = {"l0": torch.tensor([2.0, 4.0, 6.0])}
    out = minmax(scores, mode="per_layer")
    assert out["l0"].min().item() == pytest.approx(0.0)
    assert out["l0"].max().item() == pytest.approx(1.0)
    assert torch.allclose(out["l0"], torch.tensor([0.0, 0.5, 1.0]))


def test_minmax_global():
    scores = {"a": torch.tensor([0.0, 5.0]), "b": torch.tensor([10.0, 2.5])}
    out = minmax(scores, mode="global")
    # global min 0, max 10
    assert out["a"][0].item() == pytest.approx(0.0)
    assert out["b"][0].item() == pytest.approx(1.0)


def test_minmax_per_layer_constant_layer_stable():
    scores = {"l0": torch.tensor([3.0, 3.0, 3.0])}
    out = minmax(scores, mode="per_layer")
    # zero range → eps clamp; no NaN/Inf
    assert torch.isfinite(out["l0"]).all()


def test_minmax_per_neuron_requires_equal_width():
    scores = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([3.0])}
    with pytest.raises(ValueError):
        minmax(scores, mode="per_neuron")


def test_minmax_per_neuron_normalizes_across_layers():
    scores = {"a": torch.tensor([0.0, 0.0]), "b": torch.tensor([10.0, 10.0])}
    out = minmax(scores, mode="per_neuron")
    assert torch.allclose(out["a"], torch.zeros(2))
    assert torch.allclose(out["b"], torch.ones(2))


# --------------------------------------------------------------------------
# zscore
# --------------------------------------------------------------------------
def test_zscore_per_layer_zero_mean_unit_std():
    scores = {"l0": torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])}
    out = zscore(scores, mode="per_layer")
    assert out["l0"].mean().item() == pytest.approx(0.0, abs=1e-5)
    assert out["l0"].std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------
# absolute / signed_log
# --------------------------------------------------------------------------
def test_absolute_removes_sign():
    scores = {"l0": torch.tensor([-1.0, 2.0, -3.0])}
    out = absolute(scores)
    assert torch.allclose(out["l0"], torch.tensor([1.0, 2.0, 3.0]))


def test_signed_log_preserves_sign():
    scores = {"l0": torch.tensor([-100.0, 0.0, 100.0])}
    out = signed_log(scores)
    assert out["l0"][0].item() < 0
    assert out["l0"][1].item() == pytest.approx(0.0, abs=1e-5)
    assert out["l0"][2].item() > 0
    # compression: log1p(100) << 100
    assert abs(out["l0"][2].item()) < 100.0


# --------------------------------------------------------------------------
# percentile
# --------------------------------------------------------------------------
def test_percentile_clips_outliers():
    scores = {"l0": torch.tensor([1.0, 2.0, 3.0, 1000.0])}
    out = percentile(scores, p=75.0, mode="per_layer")
    assert torch.isfinite(out["l0"]).all()
    assert out["l0"].max().item() == pytest.approx(1.0)


def test_percentile_invalid_p_raises():
    with pytest.raises(ValueError):
        percentile({"l0": torch.tensor([1.0])}, p=0.0)


# --------------------------------------------------------------------------
# scale dispatch
# --------------------------------------------------------------------------
def test_scale_dispatch_minmax():
    scores = {"l0": torch.tensor([0.0, 10.0])}
    out = scale(scores, fn="minmax")
    assert torch.allclose(out["l0"], torch.tensor([0.0, 1.0]))


def test_scale_unknown_fn_raises():
    with pytest.raises(ValueError):
        scale({"l0": torch.tensor([1.0])}, fn="bogus")


def test_scale_empty_dict_returns_empty():
    assert scale({}, fn="minmax") == {}


def test_scale_preserves_keys():
    scores = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([3.0, 4.0])}
    out = scale(scores, fn="zscore")
    assert set(out.keys()) == {"a", "b"}
