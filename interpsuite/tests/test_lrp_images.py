"""
LRP on images.

* The relevance keeps the image's shape: a (1, 3, H, W) image gives a (1, 3, H, W) relevance and an (H, W)
  canonical map (summed over the colour channels).
* LXT's ViT rules are written for torchvision's VisionTransformer (they patch torch.nn.GELU / LayerNorm /
  MultiheadAttention); only the LayerNorm rule reaches a Hugging Face ViT, so it is labelled 'lxt_partial'.
  torchvision's ViT gets the full rules; its forward(x) takes the image positionally.
"""
import pytest
import torch
import torch.nn as nn

from interpsuite import ExplanationRun
from interpsuite.core.methods.gradient import Saliency
from interpsuite.core.methods.relevance import LRPMethod
from interpsuite.core.target import LogitTarget


def _image(H=32, seed=0):
    return torch.randn(1, 3, H, H, generator=torch.Generator().manual_seed(seed))


def _hf_vit():
    from transformers import ViTConfig, ViTForImageClassification
    torch.manual_seed(0)
    cfg = ViTConfig(image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                    intermediate_size=64, num_labels=3)
    return ViTForImageClassification(cfg).eval()


def _tv_vit():
    from torchvision.models.vision_transformer import VisionTransformer
    torch.manual_seed(0)
    return VisionTransformer(image_size=32, patch_size=8, num_layers=2, num_heads=2, hidden_dim=32, mlp_dim=64,
                             num_classes=3).eval()


def _run(model, x, method, cls=1):
    return ExplanationRun(model, {"pixel_values": x.clone()}, target_spec=LogitTarget(class_idx=cls), method=method,
                          task_type="image-classification", seed=0).execute()


def test_hf_vit_lrp_gives_a_pixel_map_and_is_labelled_partial():
    model, x = _hf_vit(), _image()
    out = _run(model, x, LRPMethod())
    raw = out["raw"]
    assert tuple(raw.values.shape) == (1, 3, 32, 32)                 # not summed over any image axis
    assert tuple(out["canonical"].values.shape) == (32, 32)
    assert raw.metadata["backend"] == "lxt_partial" and raw.metadata["lrp_rules"] == "LayerNorm only"
    torch.testing.assert_close(out["canonical"].values, raw.values[0].sum(0))   # signed sum over channels


def test_hf_vit_lrp_differs_from_plain_gradient_x_input_through_layernorm_only():
    model, x = _hf_vit(), _image()
    lrp = _run(model, x, LRPMethod())["raw"].values
    xi = x.clone().requires_grad_(True)
    model(pixel_values=xi).logits[0, 1].backward()
    gxi = (xi * xi.grad).detach()
    assert not torch.allclose(lrp, gxi, atol=1e-6)                   # the LayerNorm rule does reach the model


def test_torchvision_vit_lrp_runs_with_full_rules_and_conserves():
    model, x = _tv_vit(), _image()
    out = _run(model, x, LRPMethod())
    raw = out["raw"]
    assert tuple(raw.values.shape) == (1, 3, 32, 32)
    assert raw.metadata["backend"] == "lxt" and raw.metadata["lrp_rules"] == "full"
    # LRP's defining property: input relevance adds up to (about) the explained logit
    assert raw.values.sum().item() == pytest.approx(raw.target_scalar_value, rel=0.25, abs=0.05)


class _PixelValues(nn.Module):
    """forward(pixel_values=...) for a torchvision model: how the repo runs gradient methods on them
    (examples/colab/COMPARISON_LRP_IG_DLB_ImageClassification_colab.py, VGGWrapper)."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values=None, **kwargs):
        return self.m(pixel_values)


@pytest.mark.parametrize("make", [_hf_vit, _tv_vit])
def test_image_lrp_leaves_no_trace(make):
    model, x = make(), _image(seed=3)
    grad_model = model if make is _hf_vit else _PixelValues(model)
    before = _run(grad_model, x, Saliency())["raw"].values
    _run(model, x, LRPMethod())                     # LXT patches torch.nn.LayerNorm & co. for the whole process
    after = _run(grad_model, x, Saliency())["raw"].values
    torch.testing.assert_close(before, after)


class _TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Linear(4 * 16 * 16, 3)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def test_cnn_lrp_zennit_gives_a_pixel_map():
    out = _run(_TinyCNN().eval(), _image(), LRPMethod(config={"low": -3.0, "high": 3.0}))
    assert out["raw"].metadata["backend"] == "zennit"
    assert tuple(out["raw"].values.shape) == (1, 3, 32, 32)
    assert tuple(out["canonical"].values.shape) == (32, 32)


class _TinyBNCNN(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1, bias=False), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Linear(4 * 16 * 16, 3)
        with torch.no_grad():               # a negative scale: folding it into the conv flips that channel's weights
            self.features[1].weight.copy_(torch.tensor([0.5, -2.0, 1.5, 0.7]))
            self.features[1].running_mean.copy_(torch.tensor([0.1, -0.2, 0.3, 0.0]))

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def _warned(caught, text):
    return any(issubclass(w.category, RuntimeWarning) and text in str(w.message) for w in caught)


def test_cnn_lrp_warns_when_the_input_is_outside_the_zbox_range():
    import warnings
    image = _image()                         # values outside 0..1
    assert float(image.min()) < 0.0 or float(image.max()) > 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = _run(_TinyCNN().eval(), image, LRPMethod())
    assert _warned(caught, "outside the ZBox range")
    assert out["raw"].metadata["zbox_range_covers_input"] is False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = _run(_TinyCNN().eval(), image, LRPMethod(config={"low": -10.0, "high": 10.0}))
    assert not _warned(caught, "outside the ZBox range")
    assert out["raw"].metadata["zbox_range_covers_input"] is True


def test_cnn_lrp_canonizers_reach_zennit_and_batchnorm_without_one_warns():
    import warnings
    from zennit.canonizers import SequentialMergeBatchNorm
    cfg = {"low": -10.0, "high": 10.0}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plain = _run(_TinyBNCNN().eval(), _image(), LRPMethod(config=cfg))
    assert _warned(caught, "no canonizer was given")
    assert plain["raw"].metadata["canonizers"] == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        merged = _run(_TinyBNCNN().eval(), _image(), LRPMethod(config={**cfg, "canonizers": [SequentialMergeBatchNorm()]}))
    assert not _warned(caught, "no canonizer was given")
    assert merged["raw"].metadata["canonizers"] == ["SequentialMergeBatchNorm"]
    assert not torch.allclose(plain["raw"].values, merged["raw"].values)


def test_cnn_lrp_with_a_canonizer_leaves_the_model_as_it_was():
    # Zennit 1.0.0 leaves merged weights and an extra bias in state_dict() after its batch-norm canonizer.
    from zennit.canonizers import SequentialMergeBatchNorm
    model, x = _TinyBNCNN().eval(), _image()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        logits = model(x)
    _run(model, x, LRPMethod(config={"low": -10.0, "high": 10.0, "canonizers": [SequentialMergeBatchNorm()]}))
    after = model.state_dict()
    assert list(after) == list(before)
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert not {"weight", "bias"} & set(model.features[0].__dict__)
    with torch.no_grad():
        torch.testing.assert_close(model(x), logits)


def test_cnn_lrp_accepts_per_channel_zbox_bounds():
    # Zennit expands bounds shaped [1, C] to [1, C, 1, 1]; the range check must expand them the same way.
    out = _run(_TinyCNN().eval(), _image(), LRPMethod(config={"low": torch.full((1, 3), -10.0),
                                                              "high": torch.full((1, 3), 10.0)}))
    assert out["raw"].metadata["zbox_range_covers_input"] is True


def test_cnn_lrp_restores_the_model_when_a_canonizer_fails():
    from zennit.canonizers import Canonizer

    class _Breaks(Canonizer):
        def apply(self, root_module):
            for m in root_module.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 0.0                                   # what the batch-norm merge does
                    object.__setattr__(m, "forward", lambda x: x)   # overwrite an override that was already there
                    reached.append(m)
            root_module.add_module("left_behind", nn.Identity())
            raise RuntimeError("canonizer failed half-way")

        def register(self, *args, **kwargs):
            pass

        def remove(self):
            pass

    reached = []
    model, x = _TinyBNCNN().eval(), _image()
    bn = model.features[1]
    mine = bn.forward.__func__.__get__(bn)                # an instance-level override of forward, as a tool might set
    object.__setattr__(bn, "forward", mine)
    bn.calls_seen = 7                                     # the module's own bookkeeping: must not be reset
    eps, before = bn.eps, {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(RuntimeError, match="canonizer failed half-way"):
        _run(model, x, LRPMethod(config={"low": -10.0, "high": 10.0, "canonizers": [_Breaks()],
                                         "return_layer_wise": True}))
    assert reached == [bn]                                # the canonizer did change the model before it failed
    assert bn.eps == eps and bn.__dict__["forward"] is mine and bn.calls_seen == 7
    assert all("left_behind" not in dict(m.named_children()) for m in model.modules())
    assert sum(len(m._forward_hooks) for m in model.modules()) == 0      # the layer hooks are gone too
    after = model.state_dict()
    assert list(after) == list(before) and all(torch.equal(before[k], after[k]) for k in before)


def test_cnn_lrp_removes_its_hooks_when_the_composite_cannot_be_built():
    model = _TinyCNN().eval()
    with pytest.raises(Exception):
        _run(model, _image(), LRPMethod(config={"composite": "EpsilonAllLayers", "epsilon": "bad",
                                                "return_layer_wise": True}))
    assert sum(len(m._forward_hooks) for m in model.modules()) == 0


def test_cnn_lrp_with_a_canonizer_keeps_what_a_module_changes_in_its_own_forward():
    from zennit.canonizers import SequentialMergeBatchNorm

    class _Counts(_TinyBNCNN):
        def forward(self, x):
            self.last_size = x.shape[-1]                  # state the module keeps for itself
            return super().forward(x)

    model = _Counts().eval()
    model.last_size = 0                                   # set before the run; the forward pass updates it
    _run(model, _image(H=32), LRPMethod(config={"low": -10.0, "high": 10.0, "canonizers": [SequentialMergeBatchNorm()]}))
    assert model.last_size == 32
