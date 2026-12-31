"""
ValueZeroing and AttentionWeights.

ValueZeroing runs on classifiers and generators and follows the target spec (MaxLogitTarget = the predicted token).
What it computes is occlusion: zero one token's embedding and record the drop of the target. Checked here against a
hand-written occlusion, for classifiers and generators.
AttentionWeights reads the attention FROM the token the model predicts from: [CLS] (the first token) for encoder
classifiers (BERT family), otherwise the last real token (padded inputs included). Checked against the attention
matrices the model itself returns.

Tiny random models are built from configs (nothing is downloaded).
"""
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import (BertConfig, BertForSequenceClassification, DistilBertConfig,
                          DistilBertForSequenceClassification, GPT2Config, GPT2ForSequenceClassification,
                          GPT2LMHeadModel)

from interpsuite import ExplanationRun
from interpsuite.core.methods.base import MethodRegistry
from interpsuite.core.methods.generation import (AttentionAttribution, ValueZeroingAttribution,
                                                 _attention_attribution_step, _value_zeroing_step)
from interpsuite.core.target import ContrastiveTarget, GenerationTarget, LogitTarget, MaxLogitTarget

CLS = 2
V = 40


def _bert(seed=0):
    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=V, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
                     max_position_embeddings=32, type_vocab_size=2, num_labels=3,
                     initializer_range=0.5)   # large random weights: occlusion effects of order 1
    return BertForSequenceClassification(cfg).eval()


def _distilbert(seed=0):
    torch.manual_seed(seed)
    cfg = DistilBertConfig(vocab_size=V, dim=16, n_layers=2, n_heads=2, hidden_dim=32, max_position_embeddings=32,
                           initializer_range=0.5)
    return DistilBertForSequenceClassification(cfg).eval()


def _gpt2(cls=GPT2LMHeadModel, seed=0):
    torch.manual_seed(seed)
    # eager attention: newer transformers (4.57) use SDPA by default, which returns no attention weights
    cfg = GPT2Config(vocab_size=V, n_positions=32, n_embd=16, n_layer=2, n_head=2, num_labels=3, pad_token_id=0,
                     initializer_range=0.5, attn_implementation="eager")
    return cls(cfg).eval()


def _ids(T=7, seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, V, (1, T), generator=g)
    ids[0, 0] = CLS
    return ids


class _Tok:
    """What the methods read from a tokenizer."""

    def __init__(self, cls_token_id):
        self.cls_token_id = cls_token_id
        self.all_special_ids = [] if cls_token_id is None else [cls_token_id]


def _occlusion(model, ids, mask, target, extra=None):
    """Reference: zero each token's embedding, record the drop of target(logits)."""
    extra = extra or {}
    with torch.no_grad():
        base = target(model(input_ids=ids, attention_mask=mask, **extra).logits)
        emb = model.get_input_embeddings()(ids)
        drops = []
        for p in range(ids.shape[1]):
            e = emb.clone()
            e[0, p] = 0.0
            drops.append(base - target(model(inputs_embeds=e, attention_mask=mask, **extra).logits))
    drops = torch.stack(drops).float()
    assert drops.abs().max() > 0.05, "toy model too weak to test anything"
    return drops


def _attention_from(model, ids, mask, q, extra=None):
    """Reference: the model's own attention FROM position q, averaged over layers and heads."""
    with torch.no_grad():
        att = model(input_ids=ids, attention_mask=mask, output_attentions=True, **(extra or {})).attentions
    return torch.stack([a[0, :, q, :] for a in att]).mean((0, 1))


def _run(model, ids, mask, method, target, task, tok=None, extra=None):
    inputs = {"input_ids": ids, "attention_mask": mask, **(extra or {})}
    return ExplanationRun(model, inputs, target_spec=target, method=method, task_type=task, seed=0,
                          tokenizer=tok).execute()


# ------------------------------------------------------------------------------------------------ ValueZeroing
def test_value_zeroing_runs_on_a_classifier_and_is_occlusion():
    model, ids = _bert(), _ids()
    mask = torch.ones_like(ids)
    for c in range(3):
        r = _run(model, ids, mask, ValueZeroingAttribution(), LogitTarget(class_idx=c), "text-classification")
        expected = _occlusion(model, ids, mask, lambda lg: lg[0, c])
        assert torch.allclose(r["raw"].values[0].float(), expected, rtol=1e-4, atol=1e-5)
        with torch.no_grad():
            assert r["raw"].target_scalar_value == pytest.approx(float(model(input_ids=ids).logits[0, c]), abs=1e-5)


def test_value_zeroing_uses_the_target_spec_and_passes_segment_ids():
    model, ids = _bert(), _ids(T=8)
    mask = torch.ones_like(ids)
    tt = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    target = ContrastiveTarget(pos_idx=2, neg_idx=0)
    r = _run(model, ids, mask, ValueZeroingAttribution(), target, "text-classification",
             extra={"token_type_ids": tt})
    expected = _occlusion(model, ids, mask, lambda lg: lg[0, 2] - lg[0, 0], extra={"token_type_ids": tt})
    assert torch.allclose(r["raw"].values[0].float(), expected, rtol=1e-4, atol=1e-5)
    without_segments = _occlusion(model, ids, mask, lambda lg: lg[0, 2] - lg[0, 0])
    assert not torch.allclose(expected, without_segments, atol=1e-2)   # the segment ids matter, and were used


def test_value_zeroing_on_a_generator_keeps_the_last_position_and_freezes_argmax():
    model, ids = _gpt2(), _ids()
    mask = torch.ones_like(ids)
    r = _run(model, ids, mask, ValueZeroingAttribution(), LogitTarget(class_idx=7), "generation")
    expected = _occlusion(model, ids, mask, lambda lg: lg[0, -1, 7])
    assert torch.allclose(r["raw"].values[0].float(), expected, rtol=1e-4, atol=1e-5)
    # the GenerationAttributor path (step function with a class index) is unchanged
    assert torch.allclose(_value_zeroing_step(model, ids, mask, 7, ids.shape[1]).float(), expected, rtol=1e-4, atol=1e-5)

    with torch.no_grad():
        tok = int(model(input_ids=ids).logits[0, -1].argmax())
    assert tok != 0   # otherwise a fallback to token 0 (class_idx missing) would go unnoticed
    r = _run(model, ids, mask, ValueZeroingAttribution(), MaxLogitTarget(), "generation")
    assert r["raw"].metadata["frozen_token_id"] == tok
    expected = _occlusion(model, ids, mask, lambda lg: lg[0, -1, tok])
    assert torch.allclose(r["raw"].values[0].float(), expected, rtol=1e-4, atol=1e-5)


# -------------------------------------------------------------------------------------------- AttentionWeights
@pytest.mark.parametrize("make", [_bert, _distilbert])
def test_attention_weights_reads_cls_on_an_encoder_classifier(make):
    model, ids = make(), _ids()
    mask = torch.ones_like(ids)
    for tok in (_Tok(CLS), None):   # decided from the tokenizer's cls token, or from the model type without one
        r = _run(model, ids, mask, AttentionAttribution(), LogitTarget(class_idx=0), "text-classification", tok=tok)
        assert r["raw"].metadata["query_position"] == 0
        assert torch.allclose(r["raw"].values[0], _attention_from(model, ids, mask, 0), atol=1e-6)
    assert not torch.allclose(_attention_from(model, ids, mask, 0), _attention_from(model, ids, mask, -1), atol=1e-4)


def test_attention_weights_reads_the_last_real_token_for_generators_and_decoder_classifiers():
    ids = _ids()
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0]])   # right padding: the last real token is position 4
    lm = _gpt2()
    # generation: the last real token, even if the input happens to start with a "cls" id
    r = _run(lm, ids, mask, AttentionAttribution(), GenerationTarget(), "generation", tok=_Tok(CLS))
    assert r["raw"].metadata["query_position"] == 4
    assert torch.allclose(r["raw"].values[0], _attention_from(lm, ids, mask, 4), atol=1e-6)
    # GPT-2 classifier (its head reads the last real token; its tokenizer has no cls token)
    clf = _gpt2(GPT2ForSequenceClassification)
    r = _run(clf, ids, mask, AttentionAttribution(), LogitTarget(class_idx=0), "text-classification", tok=_Tok(None))
    assert r["raw"].metadata["query_position"] == 4
    assert torch.allclose(r["raw"].values[0], _attention_from(clf, ids, mask, 4), atol=1e-6)
    # the GenerationAttributor path (step function, default) still reads the very last position
    full = torch.ones_like(ids)
    assert torch.allclose(_attention_attribution_step(lm, ids, full, ids.shape[1]),
                          _attention_from(lm, ids, full, -1), atol=1e-6)


def test_attention_weights_query_position_option():
    model, ids = _bert(), _ids()
    mask = torch.ones_like(ids)
    T = ids.shape[1]
    for q, pos in (("last", T - 1), ("first", 0), (3, 3), (-2, T - 2)):
        r = _run(model, ids, mask, AttentionAttribution(config={"query_position": q}), LogitTarget(class_idx=0),
                 "text-classification", tok=_Tok(CLS))
        assert r["raw"].metadata["query_position"] == pos
        assert torch.allclose(r["raw"].values[0], _attention_from(model, ids, mask, pos), atol=1e-6)
    for bad in ("middle", True, 1.5):
        with pytest.raises(ValueError):
            AttentionAttribution(config={"query_position": bad})
    with pytest.raises(ValueError):
        _run(model, ids, mask, AttentionAttribution(config={"query_position": 99}), LogitTarget(class_idx=0),
             "text-classification")


# ------------------------------------------------------------------------------------------------------ both
def test_one_input_at_a_time():
    model = _bert()
    ids = torch.cat([_ids(), _ids(seed=2)])
    for method in (AttentionAttribution(), ValueZeroingAttribution()):
        with pytest.raises(ValueError, match="one input at a time"):
            method.explain(model, {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                           LogitTarget(class_idx=0), task_type="text-classification")


class _NoAttentions(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(1, 1)

    def forward(self, input_ids=None, attention_mask=None, **kw):
        return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], 2), attentions=None)


def test_attention_weights_raises_instead_of_returning_uniform_scores():
    ids = _ids()
    with pytest.raises(RuntimeError, match="no attention weights"):
        AttentionAttribution().explain(_NoAttentions(), {"input_ids": ids}, None, task_type="text-classification")
    # the generation loop falls back to uniform scores
    out = _attention_attribution_step(_NoAttentions(), ids, torch.ones_like(ids), ids.shape[1])
    assert torch.allclose(out, torch.full((ids.shape[1],), 1 / ids.shape[1]))


def test_registry_names_unchanged():
    assert isinstance(MethodRegistry.get_method("ValueZeroing"), ValueZeroingAttribution)
    assert isinstance(MethodRegistry.get_method("AttentionWeights"), AttentionAttribution)

# ------------------------------------------------------------------------------------------ GenerationAttributor
class _GenTok:
    """What GenerationAttributor reads from a tokenizer: __call__ (always these ids) and decode."""

    def __init__(self, ids):
        self.ids = ids

    def __call__(self, text, return_tensors="pt", padding=False, truncation=True):
        return {"input_ids": self.ids.clone(), "attention_mask": torch.ones_like(self.ids)}

    def decode(self, ids):
        return "".join(f"<{int(i)}>" for i in ids)


def test_generation_attributor_saliency_gives_one_score_per_token():
    """Saliency returns [1, T, D]; each token's score is sum |grad| over D (it used to be token 0's first T dims)."""
    from interpsuite import Saliency
    from interpsuite.core.methods.generation import GenerationAttributor
    lm, ids = _gpt2(), _ids()
    mask = torch.ones_like(ids)
    raw = GenerationAttributor(lm, _GenTok(ids), method="saliency", max_new_tokens=2).explain("ignored")
    mat = raw.values["attribution_matrix"]
    assert tuple(mat.shape) == (ids.shape[1], 2)
    with torch.no_grad():
        first = int(lm(input_ids=ids, attention_mask=mask).logits[0, -1].argmax())
    grad = Saliency().explain(lm, {"input_ids": ids, "attention_mask": mask}, LogitTarget(class_idx=first),
                              task_type="generation").values[0]
    assert grad.dim() == 2 and grad.shape[0] == ids.shape[1]          # [T, D]
    torch.testing.assert_close(mat[:, 0], grad.abs().sum(-1).float().cpu())


class _NoAttentionsLM(nn.Module):
    """A generator that returns logits but no attention weights (like a model loaded with SDPA)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(1, 1)

    def forward(self, input_ids=None, attention_mask=None, **kw):
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], V)
        logits[..., 5] = 1.0
        return SimpleNamespace(logits=logits, attentions=None)


def test_generation_attributor_warns_and_records_the_uniform_attention_fallback():
    from interpsuite.core.methods.generation import GenerationAttributor
    ids = _ids()
    with pytest.warns(RuntimeWarning, match="no attention weights"):
        raw = GenerationAttributor(_NoAttentionsLM(), _GenTok(ids), method="attention",
                                   max_new_tokens=2).explain("ignored")
    mat = raw.values["attribution_matrix"]
    assert torch.allclose(mat, torch.full_like(mat, 1 / ids.shape[1]))
    assert raw.metadata["attention_fallback"] == "uniform"
    # a model that returns its attention weights: real weights, nothing recorded
    lm = _gpt2()
    raw = GenerationAttributor(lm, _GenTok(ids), method="attention", max_new_tokens=2).explain("ignored")
    assert raw.metadata["attention_fallback"] is None
    assert torch.allclose(raw.values["attribution_matrix"][:, 0],
                          _attention_from(lm, ids, torch.ones_like(ids), -1), atol=1e-6)
