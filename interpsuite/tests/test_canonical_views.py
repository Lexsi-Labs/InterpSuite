"""
Signed and magnitude views of CanonicalOutput.

The default canonical map (`values`) depends on the method NAME and the input type: IG and Grad x Input are signed on
text but |.| on images (the name contains "grad" / "integrated"), LRP and KernelSHAP are signed everywhere, Saliency
is |.| everywhere. Comparing such maps across methods would compare profit-or-loss with turnover, so every token /
pixel output also carries both views, labelled in provenance.
"""
import pytest
import torch
import torch.nn as nn

from interpsuite import ExplanationRun
from interpsuite.core.methods.gradient import GradientXInput, IntegratedGradients, Saliency
from interpsuite.core.output import CanonicalOutput, RawOutput
from interpsuite.core.projection import CanonicalProjector
from interpsuite.core.target import LogitTarget
from interpsuite.utils.canonical_values import (canonical_to_flat_numpy, canonical_values_for_evaluation,
                                                compare_canonical_flat_shape)


class LinearImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(2, 3, 6, 6, generator=torch.Generator().manual_seed(1)))

    def forward(self, pixel_values):
        return torch.einsum("bchw,kchw->bk", pixel_values, self.w)


class TinyText(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(20, 4)
        self.fc = nn.Linear(4, 2)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask=None):
        return self.fc(self.emb(input_ids)).sum(1)


def _img():
    return torch.randn(1, 3, 6, 6, generator=torch.Generator().manual_seed(2))


def _run(model, inputs, method, task):
    return ExplanationRun(model, inputs, target_spec=LogitTarget(class_idx=1), method=method, task_type=task,
                          seed=0).execute()


def _raw(values, name):
    return RawOutput(values=values, method_name=name, target_scalar_value=0.0, metadata={})


@pytest.mark.parametrize("method", [GradientXInput(), IntegratedGradients(config={"n_steps": 8})],
                         ids=["GradientXInput", "IntegratedGradients"])
def test_images_keep_the_old_default_and_gain_a_signed_view(method):
    model, x = LinearImage().eval(), _img()
    out = _run(model, {"pixel_values": x}, method, "image-classification")
    raw = out["raw"].values[0].detach().float()                        # (3, H, W)
    c = out["canonical"]
    torch.testing.assert_close(c.values, raw.abs().sum(0))            # default view: |.| over channels
    torch.testing.assert_close(c.view("magnitude"), raw.abs().sum(0))
    torch.testing.assert_close(c.view("signed"), raw.sum(0))
    assert (c.view("signed") < 0).any()                                # the sign the default view throws away
    assert c.provenance["default_view"] == "magnitude" and c.provenance["signed_available"]
    if isinstance(method, GradientXInput):                             # linear model: Grad x Input = x * w exactly
        torch.testing.assert_close(c.view("signed"), (x[0] * model.w[1]).detach().sum(0), atol=1e-5, rtol=1e-5)


def test_text_gradient_x_input_is_signed_by_default_with_a_magnitude_view():
    ids = torch.tensor([[1, 5, 7, 2, 9]])
    c = _run(TinyText().eval(), {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, GradientXInput(),
             "text-classification")["canonical"]
    assert c.values.shape == (5,) and c.provenance["default_view"] == "signed"
    torch.testing.assert_close(c.view("signed"), c.values)
    torch.testing.assert_close(c.view("magnitude"), c.values.abs())
    assert "magnitude_note" in c.provenance                           # |sum|: the method already summed the embedding


@pytest.mark.parametrize("task,model,inputs", [
    ("image-classification", LinearImage, lambda: {"pixel_values": _img()}),
    ("text-classification", TinyText, lambda: {"input_ids": torch.tensor([[3, 4, 5]])}),
], ids=["image", "text"])
def test_saliency_has_no_signed_view(task, model, inputs):
    c = _run(model().eval(), inputs(), Saliency(), task)["canonical"]
    assert c.signed_values is None and c.provenance["signed_available"] is False
    assert c.provenance["default_view"] == "magnitude"
    torch.testing.assert_close(c.view("magnitude"), c.values)
    with pytest.raises(ValueError, match="sensitivity"):
        c.view("signed")


def test_relevance_shap_and_attention_outputs():
    g = torch.Generator().manual_seed(3)
    rel = torch.randn(1, 3, 4, 4, generator=g)
    c = CanonicalProjector.project(_raw(rel, "LRP"), "image-classification")
    torch.testing.assert_close(c.values, rel[0].sum(0))
    torch.testing.assert_close(c.view("signed"), c.values)
    torch.testing.assert_close(c.view("magnitude"), rel[0].abs().sum(0))
    assert c.provenance["default_view"] == "signed"

    tok = torch.randn(1, 5, 4, generator=g)
    c = CanonicalProjector.project(_raw(tok, "LRP"), "text-classification")
    torch.testing.assert_close(c.view("signed"), tok[0].sum(-1))
    torch.testing.assert_close(c.view("magnitude"), tok[0].abs().sum(-1))

    shap = torch.randn(1, 4, 4, generator=g)                          # KernelSHAP: already one value per pixel
    c = CanonicalProjector.project(_raw(shap, "KernelSHAP"), "image-classification")
    torch.testing.assert_close(c.values, shap[0])
    torch.testing.assert_close(c.view("signed"), shap[0])
    torch.testing.assert_close(c.view("magnitude"), shap[0].abs())
    assert c.provenance["default_view"] == "signed"

    att = torch.rand(1, 6, generator=g)
    c = CanonicalProjector.project(_raw(att, "AttentionWeights"), "text-classification")
    assert torch.equal(c.values, att[0]) and c.signed_values is None
    assert c.provenance["default_view"] == "magnitude"


def test_evaluation_helpers_take_a_view():
    model, x = LinearImage().eval(), _img()
    out = _run(model, {"pixel_values": x}, GradientXInput(), "image-classification")
    c, raw = out["canonical"], out["raw"].values[0].detach().float()
    torch.testing.assert_close(canonical_values_for_evaluation(c), raw.abs().sum(0))
    torch.testing.assert_close(canonical_values_for_evaluation(c, view="signed"), raw.sum(0))
    assert canonical_to_flat_numpy(c, view="magnitude").shape == (36,)
    a, b, meta = compare_canonical_flat_shape(c, c, view="signed")
    assert (a == b).all() and meta["n_compared"] == 36 and (a < 0).any()
    with pytest.raises(ValueError):
        canonical_values_for_evaluation(c, view="sideways")


def test_outputs_made_or_saved_without_views_still_work(tmp_path):
    c = CanonicalOutput(values=torch.tensor([1.0, -2.0]), feature_space="token",
                        provenance={"original_method": "LRP"})
    assert c.signed_values is None and c.magnitude_values is None
    assert torch.equal(c.view(), c.values)
    with pytest.raises(ValueError, match="not computed"):
        c.view("magnitude")
    # a pickled object without the view attributes still loads; the class defaults fill in
    object.__delattr__(c, "signed_values")
    object.__delattr__(c, "magnitude_values")
    torch.save(c, tmp_path / "c.pt")
    d = torch.load(tmp_path / "c.pt", weights_only=False)
    assert d.signed_values is None and torch.equal(d.view(), c.values)
