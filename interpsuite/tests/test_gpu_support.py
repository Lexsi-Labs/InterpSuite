"""A GPU that the installed torch was not built for gives a clear error before anything runs."""
import pytest
import torch
import transformers

import interpsuite
from interpsuite import ExplanationRun, MaxLogitTarget, Saliency
from interpsuite.utils import device as device_utils

OLD_BUILD = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]


def _fake_card(monkeypatch, capability, name="NVIDIA RTX PRO 6000 Blackwell"):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=None: capability)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: OLD_BUILD)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=None: name)


def test_a_newer_card_is_named_as_unsupported(monkeypatch):
    _fake_card(monkeypatch, (12, 0))
    reason = interpsuite.unsupported_gpu_reason("cuda:0")
    assert "compute capability 12.0" in reason and "sm_90" in reason and "CPU" in reason
    assert "torch==2.7.1" in reason   # the install that was checked on such a card


@pytest.mark.parametrize("capability", [(8, 9), (9, 0), (7, 5)])
def test_supported_cards_pass(monkeypatch, capability):
    _fake_card(monkeypatch, capability, name="NVIDIA RTX 6000 Ada Generation")
    assert interpsuite.unsupported_gpu_reason("cuda:0") is None


def test_cpu_is_never_checked(monkeypatch):
    _fake_card(monkeypatch, (12, 0))
    assert interpsuite.unsupported_gpu_reason("cpu") is None


def test_a_run_stops_before_the_method_is_called(monkeypatch):
    _fake_card(monkeypatch, (12, 0))
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2,
                                                                 n_positions=16)).eval()

    class OnGpu:
        device = torch.device("cuda:0")

    monkeypatch.setattr(model, "parameters", lambda: iter([OnGpu()]))
    method = Saliency()
    monkeypatch.setattr(method, "explain", lambda *a, **k: pytest.fail("the method must not run"))
    inputs = {"input_ids": torch.tensor([[3, 4, 5]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    with pytest.raises(RuntimeError, match="cannot run on this GPU"):
        ExplanationRun(model=model, inputs=inputs, target_spec=MaxLogitTarget(), method=method,
                       task_type="generation", seed=0).execute()
    assert device_utils.unsupported_gpu_reason("cuda:0") is not None


def test_the_mechanistic_tools_stop_too(monkeypatch):
    """logit_lens, activation_patching and sae_quality run the model themselves, through one decorator."""
    from interpsuite.mechanistic.lens import logit_lens
    _fake_card(monkeypatch, (12, 0))
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2,
                                                                 n_positions=16)).eval()

    class OnGpu:
        device = torch.device("cuda:0")

    monkeypatch.setattr(model, "parameters", lambda: iter([OnGpu()]))
    with pytest.raises(RuntimeError, match="cannot run on this GPU"):
        logit_lens(model, {"input_ids": torch.tensor([[3, 4, 5]])})
