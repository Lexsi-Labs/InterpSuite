"""Tests for interpsuite.multi — MultiMethodBundle and consensus aggregation.

Builds bundles directly from synthetic RawOutputs and neuron-score dicts
(no model execution). CPU-only.
"""

import pytest
import torch

from interpsuite.core.output import RawOutput
from interpsuite.multi.bundle import MultiMethodBundle
from interpsuite.multi.consensus import consensus


def _raw(method_name, layer_type_map=None):
    return RawOutput(
        values=None,
        method_name=method_name,
        target_scalar_value=None,
        metadata={"layer_type_map": layer_type_map or {}},
    )


def _bundle_two_methods():
    """Two methods with identical layer grid; LRP and IG."""
    scores_a = {"l0": torch.tensor([3.0, 1.0, 2.0]), "l1": torch.tensor([1.0, 1.0])}
    scores_b = {"l0": torch.tensor([3.0, 1.0, 2.0]), "l1": torch.tensor([2.0, 0.5])}
    return MultiMethodBundle(
        raw_outputs=[_raw("LRP"), _raw("IG")],
        neuron_scores_per_method=[scores_a, scores_b],
        method_names=["LRP", "IG"],
    )


# --------------------------------------------------------------------------
# MultiMethodBundle construction
# --------------------------------------------------------------------------
def test_bundle_common_layers():
    bundle = _bundle_two_methods()
    assert set(bundle.common_layers()) == {"l0", "l1"}


def test_bundle_length_mismatch_raises():
    with pytest.raises(ValueError):
        MultiMethodBundle(
            raw_outputs=[_raw("LRP")],
            neuron_scores_per_method=[{}, {}],
            method_names=["LRP", "IG"],
        )


def test_bundle_method_index():
    bundle = _bundle_two_methods()
    assert bundle.method_index("LRP") == 0
    assert bundle.method_index("IG") == 1


def test_bundle_method_index_unknown_raises():
    bundle = _bundle_two_methods()
    with pytest.raises(KeyError):
        bundle.method_index("DLBacktrace")


def test_bundle_neuron_score_access():
    bundle = _bundle_two_methods()
    t = bundle.neuron_score("LRP", "l0")
    assert torch.allclose(t, torch.tensor([3.0, 1.0, 2.0]))


def test_bundle_neuron_score_unknown_layer_raises():
    bundle = _bundle_two_methods()
    with pytest.raises(KeyError):
        bundle.neuron_score("LRP", "missing")


def test_bundle_common_layers_intersection():
    scores_a = {"shared": torch.ones(3), "only_a": torch.ones(2)}
    scores_b = {"shared": torch.ones(3), "only_b": torch.ones(2)}
    bundle = MultiMethodBundle(
        raw_outputs=[_raw("LRP"), _raw("IG")],
        neuron_scores_per_method=[scores_a, scores_b],
        method_names=["LRP", "IG"],
    )
    assert bundle.common_layers() == ["shared"]


# --------------------------------------------------------------------------
# agreement
# --------------------------------------------------------------------------
def test_bundle_agreement_per_layer_diagonal_is_one():
    bundle = _bundle_two_methods()
    df = bundle.agreement(metric="spearman", per="layer")
    assert df.loc["LRP", "LRP"] == pytest.approx(1.0)
    assert df.loc["IG", "IG"] == pytest.approx(1.0)


def test_bundle_agreement_per_neuron_identical_layer():
    # l0 is identical across both methods → perfect per-neuron correlation there
    bundle = _bundle_two_methods()
    df = bundle.agreement(metric="pearson", per="neuron")
    # off-diagonal is a finite correlation
    assert df.loc["LRP", "IG"] == df.loc["IG", "LRP"]


def test_bundle_agreement_unknown_metric_raises():
    bundle = _bundle_two_methods()
    with pytest.raises(ValueError):
        bundle.agreement(metric="cosine")


def test_bundle_repr():
    bundle = _bundle_two_methods()
    r = repr(bundle)
    assert "MultiMethodBundle" in r
    assert "LRP" in r


# --------------------------------------------------------------------------
# consensus
# --------------------------------------------------------------------------
def test_consensus_rank_mean_keys():
    bundle = _bundle_two_methods()
    result = consensus(bundle, strategy="rank_mean")
    assert set(result.keys()) == {"l0", "l1"}
    # rank_mean output mapped to [0, 1]
    for layer, t in result.items():
        assert (t >= 0).all() and (t <= 1).all()


def test_consensus_borda_shapes():
    bundle = _bundle_two_methods()
    result = consensus(bundle, strategy="borda")
    assert result["l0"].shape == (3,)
    assert result["l1"].shape == (2,)


def test_consensus_score_mean():
    bundle = _bundle_two_methods()
    result = consensus(bundle, strategy="score_mean", normalize_first=True)
    assert set(result.keys()) == {"l0", "l1"}


def test_consensus_unknown_strategy_raises():
    bundle = _bundle_two_methods()
    with pytest.raises(ValueError):
        consensus(bundle, strategy="bogus")


def test_consensus_per_layer_not_supported():
    bundle = _bundle_two_methods()
    with pytest.raises(NotImplementedError):
        consensus(bundle, per="layer")


def test_consensus_rank_mean_highest_score_best():
    # l0 = [3, 1, 2] for both methods → neuron 0 has highest score → highest consensus
    bundle = _bundle_two_methods()
    result = consensus(bundle, strategy="rank_mean")
    l0 = result["l0"]
    assert l0[0] > l0[2] > l0[1]
