"""
Neuron scores for Hugging Face Conv1D layers (GPT-2 family).

A GPT-2 Conv1D is a Linear layer despite its name: its output is [batch, seq, neurons], so get_neuron_scores() must
give one score per NEURON, not per token position (as a real convolution's channel dim would suggest), and
get_neuron_importance() must use every sample whatever its length, and raise if the score sizes really differ.
"""
import pytest
import torch
import torch.nn as nn

from interpsuite.core.output import RawOutput
from interpsuite.pruning_integration import get_neuron_importance


def _tiny_gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=32, n_positions=64, vocab_size=100)).eval()


def _data(lengths, seed=0):
    g = torch.Generator().manual_seed(seed)
    for L in lengths:
        ids = torch.randint(0, 100, (1, L), generator=g)
        yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, 0


@pytest.mark.parametrize("method", ["IntegratedGradients", "LRP"])
def test_gpt2_neuron_scores_have_one_value_per_neuron(method):
    imp = get_neuron_importance(_tiny_gpt2(), _data((7, 9, 5)), method=method, task_type="generation",
                                layer_filter="prunable", n_steps=4)
    shapes = {k.split("h.0.")[-1]: tuple(v.shape) for k, v in imp.items() if "h.0." in k}
    assert shapes == {"attn.c_attn": (96,), "attn.c_proj": (32,), "mlp.c_fc": (128,), "mlp.c_proj": (32,)}


def test_hf_conv1d_and_torch_conv1d_reduce_the_right_axis():
    raw = RawOutput(values=None, method_name="LRP", target_scalar_value=0.0, metadata={
        "layer_wise_neuron_relevance": {"gpt2_mlp": torch.ones(1, 5, 8),      # HF Conv1D: [batch, seq, neurons]
                                        "audio_cnn": torch.ones(1, 8, 5)},    # nn.Conv1d: [batch, channels, length]
        "layer_type_map": {"gpt2_mlp": "Conv1D", "audio_cnn": "Conv1d"}})
    s = raw.get_neuron_scores(aggregate="mean")
    assert s["gpt2_mlp"].shape == (8,) and s["audio_cnn"].shape == (8,)


def test_a_real_conv1d_model_still_scores_channels():
    class CNN1d(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.conv = nn.Conv1d(3, 6, 3, padding=1)
            self.fc = nn.Linear(6, 2)

        def forward(self, pixel_values=None, **kw):
            return self.fc(torch.relu(self.conv(pixel_values)).mean(-1))

    def data():
        for L in (10, 10):
            yield {"pixel_values": torch.randn(1, 3, L)}, 0
    imp = get_neuron_importance(CNN1d().eval(), data(), method="IntegratedGradients",
                                task_type="image-classification", layer_filter="prunable", n_steps=4)
    assert tuple(imp["conv"].shape) == (6,)


def test_the_scorers_pass_the_ig_start_on(monkeypatch):
    """ig_baseline reaches IntegratedGradients, so a zero-start (or any other) run can be made through the scorers."""
    from interpsuite.core.methods import gradient
    from interpsuite import ImportanceScorer
    seen = []
    original = gradient.IntegratedGradients.__init__

    def recording(self, config=None, *args, **kwargs):
        seen.append(dict(config or {}))
        original(self, config, *args, **kwargs)

    monkeypatch.setattr(gradient.IntegratedGradients, "__init__", recording)
    get_neuron_importance(_tiny_gpt2(), _data((5,)), method="IntegratedGradients", task_type="generation",
                          layer_filter="prunable", n_steps=2, ig_baseline="zero")
    assert seen and all(c["baseline"] == "zero" for c in seen)
    seen.clear()
    get_neuron_importance(_tiny_gpt2(), _data((5,)), method="IntegratedGradients", task_type="generation",
                          layer_filter="prunable", n_steps=2)
    assert seen and all(c["baseline"] == "auto" for c in seen)
    scorer = ImportanceScorer(_tiny_gpt2(), method="IntegratedGradients", batches=list(_data((5,))),
                              task_type="generation", n_steps=2, ig_baseline="zero")
    assert scorer.ig_baseline == "zero"
