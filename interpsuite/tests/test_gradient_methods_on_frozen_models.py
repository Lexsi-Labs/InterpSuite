"""Saliency and Gradient x Input work on a model whose parameters do not require grad, and inside no_grad.

ExplanationRun switches requires_grad on for gradient methods; GenerationAttributor and direct callers use
method.explain() as it is, which is the path tested here."""
import pytest
import torch
import transformers

from interpsuite import GenerationAttributor, GradientXInput, MaxLogitTarget, Saliency


def _model():
    torch.manual_seed(0)
    return transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2,
                                                                n_positions=16)).eval()


@pytest.mark.parametrize("method_cls", [Saliency, GradientXInput])
def test_frozen_model_and_no_grad_give_the_same_scores(method_cls):
    model = _model()
    inputs = {"input_ids": torch.tensor([[3, 4, 5, 6]]), "attention_mask": torch.ones(1, 4, dtype=torch.long)}
    explain = lambda: torch.as_tensor(method_cls().explain(model, inputs, MaxLogitTarget(), task_type="generation").values).float()
    reference = explain()
    model.requires_grad_(False)                       # a model loaded for inference, or one dl-backtrace has touched
    frozen = explain()
    with torch.no_grad():
        inside_no_grad = explain()
    assert torch.allclose(frozen, reference, atol=1e-6)
    assert torch.allclose(inside_no_grad, reference, atol=1e-6)
    assert not any(p.requires_grad for p in model.parameters())      # the model is left as it was given


def test_generation_attributor_saliency_on_a_frozen_model():
    """The failure seen on a GPU after a DLBacktrace run: element 0 of tensors does not require grad."""
    name = "sshleifer/tiny-gpt2"
    tok = transformers.AutoTokenizer.from_pretrained(name)
    model = transformers.AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    model.requires_grad_(False)
    for method in ("saliency", "input_x_gradient"):
        matrix = GenerationAttributor(model, tok, method=method, max_new_tokens=2).explain("The capital of France is")
        m = torch.as_tensor(matrix.values["attribution_matrix"]).float()
        assert m.shape[1] == 2 and torch.isfinite(m).all() and (m != 0).any()
