"""
KernelSHAP on images must return the Shapley values of the image segments (patches or user-given segments).

Checks against the textbook Shapley formula (every subset of patches, filled in by hand) on a small nonlinear CNN,
and against the known answer for a linear model: patch j's Shapley value = sum over its pixels of w * (x - fill).
"""
import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from interpsuite import ExplanationRun, KernelSHAP
from interpsuite.core.methods.perturbation import gaussian_blur, grid_segments
from interpsuite.core.target import LogitTarget, MaxLogitTarget


class TinyCNN(nn.Module):
    """Nonlinear: conv -> ReLU -> 2x2 pooling -> linear, so patches interact."""
    def __init__(self, n_classes=3):
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.fc = nn.Linear(16, n_classes)

    def forward(self, pixel_values):
        h = torch.relu(self.conv(pixel_values))
        return self.fc(self.pool(h).flatten(1)) ** 2          # squared: more interaction between patches


class Linear(nn.Module):
    def __init__(self, C=3, H=8, W=8, n_classes=2):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.w = nn.Parameter(torch.randn(n_classes, C, H, W, generator=g))

    def forward(self, pixel_values):
        return torch.einsum("bchw,kchw->bk", pixel_values, self.w)


def _image(C=3, H=8, W=8, seed=2):
    return torch.randn(1, C, H, W, generator=torch.Generator().manual_seed(seed))


def brute_force_shapley(model, x, seg, fill, cls):
    """Textbook Shapley formula over every subset of segments, each image composed by hand."""
    M = int(seg.max()) + 1
    v = {}
    with torch.no_grad():
        for r in range(M + 1):
            for S in itertools.combinations(range(M), r):
                keep = torch.zeros(seg.shape, dtype=torch.bool)
                for j in S:
                    keep |= seg == j
                v[S] = model(torch.where(keep, x, fill))[0, cls].item()
    phi = np.zeros(M)
    for i in range(M):
        rest = [j for j in range(M) if j != i]
        for k in range(M):
            wt = math.factorial(k) * math.factorial(M - k - 1) / math.factorial(M)
            for S in itertools.combinations(rest, k):
                phi[i] += wt * (v[tuple(sorted(S + (i,)))] - v[S])
    return phi


@pytest.mark.parametrize("H,patch", [(8, 4), (9, 3)])          # 4 patches; 9 patches (still exact: 510 coalitions)
def test_exact_mode_equals_brute_force_shapley(H, patch):
    model, x = TinyCNN().eval(), _image(H=H, W=H)
    raw = KernelSHAP(config={"patch_size": patch}).explain(model, {"pixel_values": x}, LogitTarget(class_idx=1))
    md = raw.metadata
    assert md["exact"] is True and md["n_features"] == (H // patch) ** 2
    expected = brute_force_shapley(model, x, grid_segments(H, H, patch, patch), torch.zeros_like(x), 1)
    np.testing.assert_allclose(md["segment_values"], expected, atol=1e-4)


def test_map_spreads_each_value_over_its_patch_and_adds_up():
    model, x = TinyCNN().eval(), _image(H=10, W=10)                 # patch 4 on 10 px: edge patches are smaller
    raw = KernelSHAP(config={"patch_size": 4}).explain(model, {"pixel_values": x}, LogitTarget(class_idx=0))
    md, m = raw.metadata, raw.values[0]
    assert raw.values.shape == (1, 10, 10)
    assert md["segment_sizes"] == [16, 16, 8, 16, 16, 8, 8, 8, 4]
    seg = grid_segments(10, 10, 4, 4)
    for j, (val, size) in enumerate(zip(md["segment_values"], md["segment_sizes"])):
        np.testing.assert_allclose(m[seg == j].numpy(), val / size, rtol=1e-5, atol=1e-7)
    delta = md["full_value"] - md["base_value"]
    assert m.sum().item() == pytest.approx(delta, abs=1e-4)
    assert sum(md["segment_values"]) == pytest.approx(delta, abs=1e-6)


@pytest.mark.parametrize("fill", ["zero", 0.7, "mean", "blur"])
def test_linear_model_gives_the_known_answer_in_sampled_mode(fill):
    model, x = Linear(H=16, W=16).eval(), _image(H=16, W=16)       # 64 patches of 2x2: sampled, not exact
    method = KernelSHAP(config={"patch_size": 2, "n_samples": 300, "image_fill": fill, "blur_sigma": 2.0})
    raw = method.explain(model, {"pixel_values": x}, LogitTarget(class_idx=1))
    assert raw.metadata["exact"] is False
    f = {"zero": torch.zeros_like(x), 0.7: torch.full_like(x, 0.7),
         "mean": x.mean(dim=(2, 3), keepdim=True).expand_as(x), "blur": gaussian_blur(x, 2.0)}[fill]
    contrib = (model.w[1:2] * (x - f)).sum(1)[0].detach()           # (H, W): w * (x - fill), summed over channels
    seg = grid_segments(16, 16, 2, 2)
    expected = [contrib[seg == j].sum().item() for j in range(64)]
    np.testing.assert_allclose(raw.metadata["segment_values"], expected, atol=1e-3)


def test_blur_of_a_flat_image_is_the_same_image():
    x = torch.full((1, 3, 12, 12), 0.25)
    torch.testing.assert_close(gaussian_blur(x, 3.0), x)


def test_custom_segments_negative_ids_are_kept_and_score_zero():
    model, x = TinyCNN().eval(), _image()
    seg = torch.full((8, 8), -1, dtype=torch.long)
    seg[:4, :4], seg[:4, 4:], seg[4:, :] = 10, 20, 30               # 3 segments, ids need not be 0..M-1
    seg[4:, 6:] = -1                                                # this corner is never removed
    raw = KernelSHAP().explain(model, {"pixel_values": x}, LogitTarget(class_idx=2), segments=seg)
    md = raw.metadata
    assert md["n_features"] == 3 and md["exact"] is True and md["segments"] == "custom segments"
    assert md["segment_sizes"] == [16, 16, 24]
    assert (raw.values[0][4:, 6:] == 0).all()
    # same result through config, and the per-call segments win over the config
    cfg = KernelSHAP(config={"segments": seg}).explain(model, {"pixel_values": x}, LogitTarget(class_idx=2))
    torch.testing.assert_close(cfg.values, raw.values)
    other = KernelSHAP(config={"segments": grid_segments(8, 8, 2, 2)})
    torch.testing.assert_close(other.explain(model, {"pixel_values": x}, LogitTarget(class_idx=2),
                                             segments=seg).values, raw.values)


def test_runs_through_explanation_run_and_keeps_signs():
    model, x = TinyCNN().eval(), _image()
    out = ExplanationRun(model, {"pixel_values": x}, target_spec=LogitTarget(class_idx=1),
                         method=KernelSHAP(config={"patch_size": 2}), task_type="image-classification",
                         seed=0).execute()
    v = out["canonical"].values
    assert v.shape == (8, 8)
    torch.testing.assert_close(v, out["raw"].values[0])              # signed map, not |.|
    assert (v < 0).any() and (v > 0).any()
    assert out["canonical"].feature_space == "pixel"


def test_max_logit_target_freezes_the_predicted_class():
    model, x = TinyCNN().eval(), _image()
    raw = KernelSHAP().explain(model, {"pixel_values": x}, MaxLogitTarget())
    with torch.no_grad():
        assert raw.metadata["frozen_class_idx"] == int(model(x).argmax())


def test_bad_inputs_and_config_are_rejected():
    model = TinyCNN().eval()
    with pytest.raises(ValueError):
        KernelSHAP().explain(model, {"pixel_values": torch.zeros(2, 3, 8, 8)}, LogitTarget(class_idx=0))
    with pytest.raises(ValueError):
        KernelSHAP().explain(model, {"pixel_values": _image()}, LogitTarget(class_idx=0),
                             segments=torch.zeros(4, 4, dtype=torch.long))
    with pytest.raises(NotImplementedError):
        KernelSHAP().explain(model, {"pixel_values": _image(), "input_ids": torch.ones(1, 3, dtype=torch.long)},
                             LogitTarget(class_idx=0))
    for bad in ({"patch_size": 0}, {"patch_size": (4,)}, {"patch_size": 2.5}, {"image_fill": "grey"},
                {"image_fill": True}, {"blur_sigma": 0}):
        with pytest.raises(ValueError):
            KernelSHAP(config=bad)
