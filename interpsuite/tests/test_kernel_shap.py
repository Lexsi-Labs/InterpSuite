"""
KernelSHAP must return Shapley values.

Toy "bag of words" classifier with one 3-way interaction: class-1 logit = sum of per-token weights of the tokens
that are present, + 2.0 if the tokens at positions 1, 3 AND 4 are all present. Known answer: each token's Shapley
value is its own weight, and the interaction's 2.0 is split equally between positions 1, 3 and 4 (+2/3 each).
(A 2-way interaction is too easy: wrongly weighted regressions also split it correctly, so it would not catch bugs.)
"""
import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from interpsuite import ExplanationRun, KernelSHAP
from interpsuite.core.methods.base import MethodRegistry
from interpsuite.core.target import LogitTarget, MaxLogitTarget


class Toy(nn.Module):
    def __init__(self, vocab=50, interaction=(1, 3, 4), bonus=2.0):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w = nn.Parameter(torch.randn(vocab, 2, generator=g))
        self.emb = nn.Embedding(vocab, 4)
        self.interaction, self.bonus = interaction, bonus

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask=None):
        m = torch.ones_like(input_ids, dtype=torch.float) if attention_mask is None else attention_mask.float()
        logits = (self.w[input_ids] * m.unsqueeze(-1)).sum(1)
        if self.interaction is not None:
            all_present = m[:, list(self.interaction)].prod(1)
            logits = logits + torch.stack([torch.zeros_like(m[:, 0]), self.bonus * all_present], -1)
        return logits


def _inputs(n):
    ids = torch.arange(3, 3 + n).unsqueeze(0)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def brute_force_shapley(model, inputs, cls):
    """Textbook Shapley formula over every subset, with tokens removed through attention_mask (like 'remove')."""
    n = inputs["input_ids"].shape[1]

    def v(S):
        m = torch.zeros(1, n, dtype=torch.long)
        m[0, list(S)] = 1
        with torch.no_grad():
            return model(inputs["input_ids"], m)[0, cls].item()

    phi = np.zeros(n)
    for i in range(n):
        rest = [j for j in range(n) if j != i]
        for k in range(n):
            for S in itertools.combinations(rest, k):
                wt = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                phi[i] += wt * (v(S + (i,)) - v(S))
    return phi


def test_exact_mode_equals_brute_force_shapley():
    model, inputs = Toy().eval(), _inputs(6)
    raw = KernelSHAP().explain(model, inputs, LogitTarget(class_idx=1))
    phi = raw.values[0].numpy()
    assert raw.metadata["exact"] is True
    np.testing.assert_allclose(phi, brute_force_shapley(model, inputs, 1), atol=1e-5)
    # the known answer: own weight, + 2/3 each for the three interacting tokens
    expected = model.w[3:9, 1].detach().numpy().copy()
    expected[[1, 3, 4]] += 2.0 / 3.0
    np.testing.assert_allclose(phi, expected, atol=1e-5)


def test_scores_add_up_to_the_target_change():
    model, inputs = Toy().eval(), _inputs(14)                      # 2**14 > budget -> sampled
    raw = KernelSHAP(config={"n_samples": 600}).explain(model, inputs, LogitTarget(class_idx=1))
    md = raw.metadata
    assert md["exact"] is False
    assert raw.values.sum().item() == pytest.approx(md["full_value"] - md["base_value"], abs=1e-4)


def test_sampled_mode_recovers_an_additive_model_exactly():
    model, inputs = Toy(interaction=None).eval(), _inputs(24)
    raw = KernelSHAP(config={"n_samples": 300}).explain(model, inputs, LogitTarget(class_idx=1))
    np.testing.assert_allclose(raw.values[0].numpy(), model.w[3:27, 1].detach().numpy(), atol=1e-4)


def test_sampled_mode_is_close_to_brute_force_with_interactions():
    model, inputs = Toy(interaction=(2, 9, 11), bonus=3.0).eval(), _inputs(12)
    raw = KernelSHAP(config={"n_samples": 2000, "seed": 1}).explain(model, inputs, LogitTarget(class_idx=1))
    assert raw.metadata["exact"] is False
    err = np.abs(raw.values[0].numpy() - brute_force_shapley(model, inputs, 1)).max()
    assert err < 0.12, err      # correct: <= 0.075 over 10 seeds; without the Shapley kernel: >= 0.19


def test_same_seed_same_scores_and_bad_config_rejected():
    model, inputs = Toy().eval(), _inputs(14)
    a = KernelSHAP(config={"n_samples": 200, "seed": 3}).explain(model, inputs, LogitTarget(class_idx=1)).values
    b = KernelSHAP(config={"n_samples": 200, "seed": 3}).explain(model, inputs, LogitTarget(class_idx=1)).values
    assert torch.equal(a, b)
    for bad in ({"absent": "zero"}, {"n_samples": 1}, {"n_samples": "many"}, {"batch_size": 0}):
        with pytest.raises(ValueError):
            KernelSHAP(config=bad)


class _Tok:
    all_special_ids = [3, 8]               # pretend the first and last tokens are [CLS] / [SEP]
    pad_token_id = 0
    mask_token_id = 1
    unk_token_id = 2


def test_special_tokens_and_padding_are_fixed_and_get_zero():
    model, inputs = Toy().eval(), _inputs(6)                        # ids 3..8
    inputs["attention_mask"][0, 4] = 0                              # position 4 is padding
    raw = KernelSHAP().explain(model, inputs, LogitTarget(class_idx=1), tokenizer=_Tok())
    v = raw.values[0]
    assert v[0] == 0 and v[5] == 0 and v[4] == 0
    assert raw.metadata["fixed_positions"] == [0, 4, 5] and raw.metadata["n_features"] == 3
    mask_raw = KernelSHAP(config={"absent": "mask"}).explain(model, inputs, LogitTarget(class_idx=1), tokenizer=_Tok())
    assert mask_raw.metadata["absent"].startswith("mask (token id 1")


class ToyLM(nn.Module):
    """Next-token logits from a bag of words; removing token 2 flips the argmax."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(20, 4)
        w = torch.zeros(20, 5)
        w[5, 0] = 1.0                       # token 5 votes for output token 0
        w[6, 3] = 3.0                       # token 6 votes strongly for output token 3
        self.w = nn.Parameter(w)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        m = torch.ones_like(input_ids, dtype=torch.float) if attention_mask is None else attention_mask.float()
        last = (self.w[input_ids] * m.unsqueeze(-1)).sum(1)            # (B, V)
        return last.unsqueeze(1).repeat(1, input_ids.shape[1], 1)      # (B, T, V)


def test_max_logit_target_is_frozen_to_the_original_prediction():
    model = ToyLM().eval()
    ids = torch.tensor([[5, 6, 7]])
    out = ExplanationRun(model, {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                         target_spec=MaxLogitTarget(), method=KernelSHAP(), task_type="generation", seed=0).execute()
    md = out["raw"].metadata
    assert md["frozen_token_id"] == 3
    # scores explain the logit of token 3 only: token 6 gets all of it, token 5 (which votes for token 0) gets 0
    np.testing.assert_allclose(out["canonical"].values.numpy(), [0.0, 3.0, 0.0], atol=1e-6)


def test_runs_through_explanation_run_signed_and_registered():
    model, inputs = Toy().eval(), _inputs(6)
    out = ExplanationRun(model, inputs, target_spec=LogitTarget(class_idx=1), method=KernelSHAP(),
                         task_type="text-classification", seed=0).execute()
    v = out["canonical"].values
    assert v.shape == (6,) and (v < 0).any() and (v > 0).any()      # signs kept, no abs() in projection
    assert isinstance(MethodRegistry.get_method("KernelSHAP"), KernelSHAP)
    assert model.training is False


def test_rejects_batches_and_inputs_without_tokens_or_pixels():
    # images are supported: see test_kernel_shap_images.py
    model = Toy().eval()
    with pytest.raises(ValueError):
        KernelSHAP().explain(model, {"attention_mask": torch.ones(1, 3)}, LogitTarget(class_idx=0))
    ids = torch.arange(3, 9).reshape(2, 3)
    with pytest.raises(ValueError):
        KernelSHAP().explain(model, {"input_ids": ids}, LogitTarget(class_idx=0))

def test_sampled_kernel_shap_follows_the_run_seed():
    """When KernelSHAP samples, the run seed reaches it (it used to sample with seed 0 whatever the run seed)."""
    model = Toy().eval()
    inputs = _inputs(8)                                          # 2**8 - 2 = 254 coalitions > 40: sampled

    def run(seed, cfg=None, inp=inputs, n=40):
        return ExplanationRun(model, inp, target_spec=LogitTarget(class_idx=1),
                              method=KernelSHAP(config={"n_samples": n, **(cfg or {})}),
                              task_type="text-classification", seed=seed).execute()["raw"]

    a, b, a2 = run(0), run(1), run(0)
    assert not a.metadata["exact"]
    assert (a.metadata["sampling_seed"], b.metadata["sampling_seed"]) == (0, 1)
    assert torch.equal(a.values, a2.values)
    assert not torch.equal(a.values, b.values)
    c, d = run(0, {"seed": 5}), run(1, {"seed": 5})               # an explicit seed still wins
    assert c.metadata["sampling_seed"] == 5 and torch.equal(c.values, d.values)
    e = run(3, inp=_inputs(5), n="auto")                         # every coalition fits: nothing is sampled
    assert e.metadata["exact"] and e.metadata["sampling_seed"] is None
