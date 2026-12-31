"""
Gradient methods on vision models whose forward takes the image positionally (torchvision models, nn.Sequential).

This is the "Verify Installation" example of docs/getting-started/installation.md: Saliency on a tiny nn.Sequential
CNN. Saliency, Gradient x Input and Integrated Gradients used to call model(pixel_values=...), which such models
reject with "forward() got an unexpected keyword argument 'pixel_values'". They now pass the image positionally,
as the LRP backend already did, and models that take pixel_values by name are called as before.

Also: the layer-wise loops read .grad on hooked layer outputs; on a non-leaf output without retain_grad() that only
warned and gave None. They now check first, so a layer-wise run no longer prints PyTorch's non-leaf .grad warning.
"""
import warnings

import pytest
import torch
import torch.nn as nn

from interpsuite import ExplanationRun, GradientXInput, IntegratedGradients, LogitTarget, Saliency


def _tiny_cnn():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(8, 2)).eval()


class _NamedPixels(nn.Module):
    """The same network, with a forward that takes pixel_values by name (as Hugging Face vision models do)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, pixel_values):
        return self.net(pixel_values)


METHODS = {
    "Saliency": lambda: Saliency(),
    "GradientXInput": lambda: GradientXInput(),
    "IntegratedGradients": lambda: IntegratedGradients(config={"n_steps": 16}),
}


def _run(model, x, method):
    return ExplanationRun(model=model, inputs={"pixel_values": x.clone()}, target_spec=LogitTarget(class_idx=0),
                          method=method, task_type="image-classification", seed=42).execute()


def test_the_install_page_example_runs():
    model = _tiny_cnn()
    inputs = {"pixel_values": torch.randn(1, 3, 16, 16)}
    run = ExplanationRun(model=model, inputs=inputs, target_spec=LogitTarget(class_idx=0),
                         method=Saliency(), task_type="image-classification", seed=42)
    values = run.execute()["canonical"].values
    assert values.shape[-2:] == (16, 16)
    assert torch.isfinite(values).all()


@pytest.mark.parametrize("name", list(METHODS))
def test_gradient_methods_give_the_same_scores_positionally_and_by_name(name):
    net = _tiny_cnn()
    torch.manual_seed(1)
    x = torch.randn(1, 3, 16, 16)
    positional = _run(net, x, METHODS[name]())
    by_name = _run(_NamedPixels(net).eval(), x, METHODS[name]())
    assert torch.allclose(positional["raw"].values, by_name["raw"].values, atol=1e-6)
    assert positional["canonical"].values.shape[-2:] == (16, 16)


def test_saliency_on_a_positional_model_is_the_input_gradient():
    net = _tiny_cnn()
    torch.manual_seed(2)
    x = torch.randn(1, 3, 16, 16)
    xg = x.clone().requires_grad_(True)
    net(xg)[0, 0].backward()
    raw = _run(net, x, Saliency())["raw"].values
    assert torch.allclose(raw, xg.grad, atol=1e-6)


def _tiny_gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=32, n_positions=64, vocab_size=100)).eval()


@pytest.mark.parametrize("method", ["LRP", "IntegratedGradients"])
def test_layer_wise_runs_do_not_warn_about_non_leaf_grads(method):
    from interpsuite.pruning_integration import get_neuron_importance

    def data():
        g = torch.Generator().manual_seed(0)
        for L in (7, 5):
            ids = torch.randint(0, 100, (1, L), generator=g)
            yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, 0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        imp = get_neuron_importance(_tiny_gpt2(), data(), method=method, task_type="generation",
                                    layer_filter="prunable", n_steps=4)
    assert imp, "no neuron scores came back"
    non_leaf = [str(w.message)[:120] for w in caught if "not a leaf Tensor" in str(w.message)]
    assert not non_leaf, non_leaf
