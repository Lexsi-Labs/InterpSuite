"""
Method-correctness tests: do the attribution methods compute what they claim to?

The other test files check bookkeeping (shapes, storage, ranking). These check the methods themselves,
on tiny random-weight transformers (no downloads, CPU, a few seconds each):

* LRP really applies LXT's rules for every family it claims to support (Qwen2 included, and BERT models
  built before patching);
* families LXT has no rules for are labelled as partial instead of plain "lxt";
* running LRP leaves no trace: IG / Saliency / Grad x Input give identical results before and after
  (LXT patches classes process-wide);
* IG satisfies completeness, and its text baseline is a real pad token or a zero vector, never token id 0
  by accident ("!" in GPT-2 / Qwen / Llama-3 vocabularies).
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("lxt")

from interpsuite import ExplanationRun, GradientXInput, IntegratedGradients, LogitTarget, MaxLogitTarget, Saliency
from interpsuite.core.methods.relevance import LRPMethod

_C = dict(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
          intermediate_size=64, max_position_embeddings=64)


def _tiny(family, seed=0):
    """Tiny random-weight model of the given family (same weights for the same seed)."""
    T = transformers
    torch.manual_seed(seed)
    if family == "bert":
        m, task = T.BertForSequenceClassification(T.BertConfig(num_labels=2, **_C)), "text-classification"
    elif family == "roberta":
        m, task = T.RobertaForSequenceClassification(T.RobertaConfig(
            num_labels=2, pad_token_id=1, **{**_C, "max_position_embeddings": 70})), "text-classification"
    elif family == "distilbert":
        m, task = T.DistilBertForSequenceClassification(T.DistilBertConfig(
            vocab_size=100, dim=32, n_layers=2, n_heads=2, hidden_dim=64, max_position_embeddings=64,
            num_labels=2)), "text-classification"
    elif family == "gpt2":
        m, task = T.GPT2LMHeadModel(T.GPT2Config(vocab_size=100, n_embd=32, n_layer=2, n_head=2,
                                                 n_positions=64)), "generation"
    elif family == "llama":
        m, task = T.LlamaForCausalLM(T.LlamaConfig(num_key_value_heads=2, **_C)), "generation"
    elif family == "qwen2":
        m, task = T.Qwen2ForCausalLM(T.Qwen2Config(num_key_value_heads=2, **_C)), "generation"
    elif family == "qwen3":
        m, task = T.Qwen3ForCausalLM(T.Qwen3Config(num_key_value_heads=2, head_dim=16, **_C)), "generation"
    else:
        raise ValueError(family)
    return m.eval(), task


def _inputs():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(3, 100, (1, 8), generator=g)  # avoid special / pad ids
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _run(model, task, method, inputs=None):
    target = LogitTarget(class_idx=1) if task == "text-classification" else MaxLogitTarget()
    return ExplanationRun(model=model, inputs=inputs or _inputs(), target_spec=target, method=method,
                          task_type=task, seed=0).execute()["raw"]


def _tokens(raw, magnitude=False):
    v = raw.values.detach().float()
    if v.dim() == 3:
        v = v.abs().sum(-1) if magnitude else v.sum(-1)
    return v.flatten()


def _rel(a, b):
    return float((a - b).abs().max() / (b.abs().max() + 1e-12))


def _lxt_leftovers(model):
    """Names of LXT code still installed in torch / transformers (should be none outside an LRP call)."""
    found = []
    if getattr(torch.nn.LayerNorm.forward, "__module__", "").startswith("lxt"):
        found.append("torch.nn.LayerNorm.forward")
    for sub in model.modules():
        cls = type(sub)
        if cls.__module__.startswith("lxt") or getattr(cls.forward, "__module__", "").startswith("lxt"):
            found.append(f"{cls.__name__}.forward")
        home = sys.modules.get(cls.__module__)
        fn = getattr(home, "eager_attention_forward", None)
        if fn is not None and getattr(fn, "__module__", "").startswith("lxt"):
            found.append(f"{cls.__module__}.eager_attention_forward")
    return sorted(set(found))


def _lxt_bert_matches_transformers():
    """
    LXT 2.1 ships its own copy of BERT's attention code, taken from an older transformers. Newer transformers
    renamed its arguments (past_key_value -> past_key_values), and then InterpSuite cannot use that copy.
    """
    from lxt.efficient.models import bert as lxt_bert
    from transformers.models.bert import modeling_bert
    from interpsuite.core.methods.lrp_backends import LXTBackend
    names = [n for n in ("BertSelfAttention", "BertSdpaSelfAttention")
             if hasattr(modeling_bert, n) and hasattr(lxt_bert, n)]
    return all(LXTBackend._forward_compatible(getattr(modeling_bert, n), getattr(lxt_bert, n)) for n in names)


@pytest.fixture(autouse=True)
def _no_lxt_patch_leaks_between_tests():
    """
    LXT patches are process-wide, so a leaked patch makes later tests pass or fail depending on test
    order (e.g. a BERT built after a leaked BERT patch silently gets the full rules). Fail loudly instead.
    """
    yield
    leaked = sorted({x for fam in ("bert", "gpt2", "llama", "qwen2") for x in _lxt_leftovers(_tiny(fam)[0])})
    assert leaked == [], f"LXT patches leaked out of this test: {leaked}"


# ----------------------------------------------------------------------------------------------- LRP

@pytest.mark.parametrize("family", ["bert", "gpt2", "llama", "qwen2", "qwen3"])
def test_lrp_applies_rules_for_supported_families(family):
    """Where LXT has rules, LRP must differ from plain Gradient x Input (Qwen2 included)."""
    model, task = _tiny(family)
    gxi = _tokens(_run(model, task, GradientXInput()))
    raw = _run(model, task, LRPMethod())
    full = family != "bert" or _lxt_bert_matches_transformers()
    assert raw.metadata["backend"] == ("lxt" if full else "lxt_partial")
    assert _rel(_tokens(raw), gxi) > 1e-3


def test_qwen2_is_routed_to_its_own_module():
    from interpsuite.core.methods.lrp_backends import LXTBackend
    model, _ = _tiny("qwen2")
    module, _ = LXTBackend(model)._get_model_module()
    assert module.__name__ == "transformers.models.qwen2.modeling_qwen2"


@pytest.mark.parametrize("family", ["distilbert", "roberta"])
def test_lrp_without_lxt_rules_is_labelled_partial(family):
    """LXT has no attention/activation rules for these: say so instead of reporting plain 'lxt'."""
    model, task = _tiny(family)
    with pytest.warns(RuntimeWarning, match="LayerNorm"):
        raw = _run(model, task, LRPMethod())
    assert raw.metadata["backend"] == "lxt_partial"


@pytest.mark.parametrize("family", ["bert", "distilbert", "gpt2", "llama", "qwen2"])
def test_lrp_leaves_no_trace(family):
    """LXT patches classes for the whole process; after LRP every other method must be unchanged."""
    model, task = _tiny(family)
    assert _lxt_leftovers(model) == [], "an earlier LRP call left LXT patches installed"
    methods = {"ig": lambda: IntegratedGradients(config={"n_steps": 8}),
               "saliency": Saliency, "gxi": GradientXInput}
    before = {k: _tokens(_run(model, task, make()), magnitude=(k == "saliency")) for k, make in methods.items()}

    _run(model, task, LRPMethod())

    assert _lxt_leftovers(model) == []
    for k, make in methods.items():
        after = _tokens(_run(model, task, make()), magnitude=(k == "saliency"))
        assert torch.allclose(before[k], after, rtol=1e-5, atol=1e-7), f"{k} changed after LRP ran"


def test_lrp_method_reused_on_another_model_explains_that_model():
    """The backend stores the model it was built for; a reused LRPMethod must explain the NEW model, not the first."""
    model_a, task = _tiny("gpt2")
    torch.manual_seed(1)
    model_b = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=100, n_embd=32, n_layer=2, n_head=2, n_positions=64)).eval()
    shared = LRPMethod()
    on_a = _tokens(_run(model_a, task, shared))
    on_b = _tokens(_run(model_b, task, shared))
    assert not torch.allclose(on_a, on_b)
    assert torch.allclose(on_b, _tokens(_run(model_b, task, LRPMethod())))


def test_bert_lrp_matches_lxt_patch_before_load(tmp_path):
    """
    LXT patches BERT by swapping in new classes, which a model that already exists does not see.
    InterpSuite patches lazily (after the user loaded the model), so it must still produce exactly what
    LXT's documented usage (patch first, then build the model) produces for the same weights.
    """
    if not _lxt_bert_matches_transformers():
        pytest.skip("LXT's BERT code does not match this transformers version; covered by "
                    "test_bert_lrp_on_newer_transformers_is_labelled_partial")
    model, task = _tiny("bert")
    weights, ids = tmp_path / "w.pt", tmp_path / "ids.pt"
    torch.save(model.state_dict(), weights)
    torch.save(_inputs()["input_ids"], ids)
    ours = _tokens(_run(model, task, LRPMethod()))

    script = textwrap.dedent(f"""
        import json, torch, transformers as T
        from lxt.efficient import monkey_patch
        from transformers.models.bert import modeling_bert
        monkey_patch(modeling_bert)                                   # patch FIRST ...
        model = T.BertForSequenceClassification(T.BertConfig(num_labels=2, **{_C!r}))  # ... then build
        model.load_state_dict(torch.load({str(weights)!r}))
        model.eval()
        from interpsuite import ExplanationRun, LogitTarget
        from interpsuite.core.methods.relevance import LRPMethod
        ids = torch.load({str(ids)!r})
        raw = ExplanationRun(model=model, inputs={{"input_ids": ids, "attention_mask": torch.ones_like(ids)}},
                             target_spec=LogitTarget(class_idx=1), method=LRPMethod(config={{"pre_patched": True}}),
                             task_type="text-classification", seed=0).execute()["raw"]
        v = raw.values.detach().float()
        print(json.dumps((v.sum(-1) if v.dim() == 3 else v).flatten().tolist()))
    """)
    p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                       env={**os.environ, "PYTHONUTF8": "1"}, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    reference = torch.tensor(json.loads(p.stdout.strip().splitlines()[-1]))
    assert _rel(ours, reference) < 1e-4


def test_bert_lrp_on_newer_transformers_is_labelled_partial():
    """
    When LXT's copy of BERT's attention does not fit the installed transformers, LRP must still run, warn,
    and fall back to the LayerNorm rule alone (it used to crash on every BERT forward pass). None of LXT's
    BERT classes is swapped in then: activation rules without the attention rule conserve no better.
    """
    if _lxt_bert_matches_transformers():
        pytest.skip("LXT's BERT code matches this transformers version: full rules apply")
    model, task = _tiny("bert")
    gxi = _tokens(_run(model, task, GradientXInput()))
    with pytest.warns(RuntimeWarning, match="older transformers"):
        raw = _run(model, task, LRPMethod())
    assert raw.metadata["backend"] == "lxt_partial"
    assert raw.metadata["lrp_rules"].startswith("LayerNorm only") and "SelfAttention" in raw.metadata["lrp_rules"]
    assert torch.isfinite(raw.values).all()
    assert _rel(_tokens(raw), gxi) > 1e-3     # the LayerNorm rule still applies
    assert _lxt_leftovers(model) == []


# ------------------------------------------------------------------------------------------------ IG

def test_ig_baseline_is_a_config_token_or_zero():
    bert, task = _tiny("bert")  # BERT has a real pad token (id 0 = [PAD])
    raw = _run(bert, task, IntegratedGradients(config={"n_steps": 4}))
    assert raw.metadata["baseline"] == "token_id=0" and raw.metadata["baseline_source"] == "pad"
    # No pad, eos or bos token inside the vocabulary (the default GPT-2 ids are past this 100-token vocab):
    # id 0 would be "!", so use a zero vector and say so.
    gpt2, task = _tiny("gpt2")
    with pytest.warns(RuntimeWarning, match="zero embedding"):
        raw = _run(gpt2, task, IntegratedGradients(config={"n_steps": 4}))
    assert raw.metadata["baseline"] == "zero_embedding" and raw.metadata["baseline_source"] == "zero"


def _llama(**ids):
    T = transformers
    torch.manual_seed(0)
    return T.LlamaForCausalLM(T.LlamaConfig(num_key_value_heads=2, **ids, **_C)).eval()


def test_ig_baseline_auto_order_for_generation_is_eos_pad_bos():
    """Generation starts from the eos token, then the pad token, then the bos token, and only then a zero vector."""
    cases = [({"pad_token_id": 3, "eos_token_id": 7, "bos_token_id": 9}, "token_id=7", "eos"),
             ({"pad_token_id": -1, "eos_token_id": 7, "bos_token_id": 9}, "token_id=7", "eos"),
             ({"pad_token_id": None, "eos_token_id": [7, 8], "bos_token_id": 9}, "token_id=7", "eos"),
             ({"pad_token_id": 3, "eos_token_id": 500, "bos_token_id": 9}, "token_id=3", "pad"),
             ({"pad_token_id": -1, "eos_token_id": 500, "bos_token_id": 9}, "token_id=9", "bos")]
    for ids, baseline, source in cases:
        raw = _run(_llama(**ids), "generation", IntegratedGradients(config={"n_steps": 4}))
        assert (raw.metadata["baseline"], raw.metadata["baseline_source"]) == (baseline, source), ids
        assert torch.isfinite(raw.values).all()


def test_ig_baseline_pad_restores_the_old_generation_start():
    """baseline="pad" gives generation the start that auto used before."""
    model = _llama(pad_token_id=3, eos_token_id=7, bos_token_id=9)
    raw = _run(model, "generation", IntegratedGradients(config={"n_steps": 4, "baseline": "pad"}))
    assert (raw.metadata["baseline"], raw.metadata["baseline_source"]) == ("token_id=3", "pad")


def test_ig_baseline_auto_warns_when_it_has_to_use_zero():
    """Llama configs often say pad_token_id = -1; with no usable eos or bos either, start from zero and warn."""
    model = _llama(pad_token_id=-1, eos_token_id=None, bos_token_id=None)
    with pytest.warns(RuntimeWarning, match="zero embedding"):
        raw = _run(model, "generation", IntegratedGradients(config={"n_steps": 4}))
    assert raw.metadata["baseline"] == "zero_embedding"
    assert torch.isfinite(raw.values).all()


def test_ig_baseline_zero_asked_for_does_not_warn():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        raw = _run(_llama(eos_token_id=7), "generation", IntegratedGradients(config={"n_steps": 4, "baseline": "zero"}))
    assert raw.metadata["baseline"] == "zero_embedding"


def test_ig_baseline_eos_and_bos_can_be_asked_for():
    model = _llama(pad_token_id=3, eos_token_id=7, bos_token_id=9)
    for kind, tid in (("eos", 7), ("bos", 9), ("pad", 3)):
        raw = _run(model, "generation", IntegratedGradients(config={"n_steps": 4, "baseline": kind}))
        assert raw.metadata["baseline"] == f"token_id={tid}" and raw.metadata["baseline_source"] == kind
    with pytest.raises(ValueError, match="eos_token_id"):
        _run(_llama(eos_token_id=None), "generation", IntegratedGradients(config={"n_steps": 2, "baseline": "eos"}))


def test_ig_completeness_from_the_eos_start():
    """The new default keeps IG's axiom: the attributions sum to f(input) - f(eos-token baseline)."""
    model = _llama(pad_token_id=-1, eos_token_id=7, bos_token_id=9)
    inputs = _inputs()
    raw = _run(model, "generation", IntegratedGradients(config={"n_steps": 256}), inputs)
    assert raw.metadata["baseline_source"] == "eos"
    emb = model.get_input_embeddings()
    tok = raw.metadata["frozen_token_id"]
    with torch.no_grad():
        lg_x = model(inputs_embeds=emb(inputs["input_ids"]), attention_mask=inputs["attention_mask"]).logits[0, -1]
        lg_b = model(inputs_embeds=emb(torch.full_like(inputs["input_ids"], 7)),
                     attention_mask=inputs["attention_mask"]).logits[0, -1]
    total, expected = float(raw.values.sum()), float(lg_x[tok] - lg_b[tok])
    assert abs(total - expected) <= 0.02 * abs(expected) + 1e-4, (total, expected)


def test_ig_baseline_is_configurable():
    model, task = _tiny("bert")
    raw = _run(model, task, IntegratedGradients(config={"n_steps": 4, "baseline": "zero"}))
    assert raw.metadata["baseline"] == "zero_embedding"
    raw = _run(model, task, IntegratedGradients(config={"n_steps": 4, "baseline": 5}))
    assert raw.metadata["baseline"] == "token_id=5"


def test_ig_baseline_ignores_invalid_pad_id():
    """Llama configs often say pad_token_id = -1 ("no pad"): that is not a token, so use the eos token instead."""
    model = _llama(pad_token_id=-1)     # default Llama ids: bos 1, eos 2 (both inside the 100-token vocab)
    raw = _run(model, "generation", IntegratedGradients(config={"n_steps": 4}))
    assert raw.metadata["baseline"] == "token_id=2" and raw.metadata["baseline_source"] == "eos"
    assert torch.isfinite(raw.values).all()


@pytest.mark.parametrize("bad", [-1, 100, "Zero", "pad_token", "mask"])
def test_ig_baseline_rejects_bad_config(bad):
    model, task = _tiny("bert")   # vocab 100: ids 0..99
    with pytest.raises(ValueError, match="baseline"):
        _run(model, task, IntegratedGradients(config={"n_steps": 2, "baseline": bad}))


def test_ig_completeness():
    """IG axiom: the attributions sum to f(input) - f(baseline) (Sundararajan et al., 2017)."""
    model, task = _tiny("bert")
    inputs = _inputs()
    raw = _run(model, task, IntegratedGradients(config={"n_steps": 256}), inputs)
    emb = model.get_input_embeddings()
    with torch.no_grad():
        f_x = model(inputs_embeds=emb(inputs["input_ids"]), attention_mask=inputs["attention_mask"]).logits[0, 1]
        f_b = model(inputs_embeds=emb(torch.zeros_like(inputs["input_ids"])),  # [PAD] baseline
                    attention_mask=inputs["attention_mask"]).logits[0, 1]
    total, expected = float(raw.values.sum()), float(f_x - f_b)
    assert abs(total - expected) <= 0.02 * abs(expected) + 1e-4, (total, expected)


def _gpt2_path_ends():
    """Tiny GPT-2: logits at the real input and at IG's zero start point, last position."""
    model, task = _tiny("gpt2")
    inputs = _inputs()
    emb = model.get_input_embeddings()
    with torch.no_grad():
        x = emb(inputs["input_ids"])
        lg_x = model(inputs_embeds=x, attention_mask=inputs["attention_mask"]).logits[0, -1]
        lg_b = model(inputs_embeds=torch.zeros_like(x), attention_mask=inputs["attention_mask"]).logits[0, -1]
    return model, task, inputs, lg_x, lg_b


@pytest.mark.filterwarnings("ignore:IntegratedGradients baseline='auto' starts from a zero embedding")
def test_ig_max_logit_target_is_frozen_to_the_prediction():
    """
    MaxLogitTarget picks the top word of whatever input it sees. Along IG's path the top word changes (at the start
    point the model predicts something else), so re-picking it per step would explain a mix of words. Frozen to the
    real input's prediction, IG explains that one word and completeness holds for it.
    """
    model, task, inputs, lg_x, lg_b = _gpt2_path_ends()
    tok = int(lg_x.argmax())
    assert int(lg_b.argmax()) != tok, "precondition: the top word must change along the path"
    raw = _run(model, task, IntegratedGradients(config={"n_steps": 256}), inputs)
    assert raw.metadata["frozen_token_id"] == tok
    total, expected = float(raw.values.sum()), float(lg_x[tok] - lg_b[tok])
    assert abs(total - expected) <= 0.02 * abs(expected) + 1e-4, (total, expected)
    # identical to naming the token explicitly
    fixed = ExplanationRun(model=model, inputs=inputs, target_spec=LogitTarget(class_idx=tok),
                           method=IntegratedGradients(config={"n_steps": 256}), task_type=task,
                           seed=0).execute()["raw"]
    torch.testing.assert_close(raw.values, fixed.values)


@pytest.mark.filterwarnings("ignore:IntegratedGradients baseline='auto' starts from a zero embedding")
def test_ig_freeze_target_false_repicks_the_target_per_step():
    model, task, inputs, lg_x, lg_b = _gpt2_path_ends()
    per_step = _run(model, task, IntegratedGradients(config={"n_steps": 64, "freeze_target": False}), inputs)
    frozen = _run(model, task, IntegratedGradients(config={"n_steps": 64}), inputs)
    assert "frozen_token_id" not in per_step.metadata
    assert not torch.allclose(per_step.values, frozen.values)


def test_ig_accumulates_in_float32_for_bfloat16_models():
    """
    A bfloat16 running sum of n_steps gradients keeps only ~3 significant digits, so the attributions stopped
    adding up to f(input) - f(baseline) on bf16 models. IG now sums in float32 whatever the model dtype.
    """
    model, task = _tiny("llama")
    inputs = _inputs()
    full = _run(model, task, IntegratedGradients(config={"n_steps": 64}), inputs)
    half = _run(model.to(torch.bfloat16), task, IntegratedGradients(config={"n_steps": 64}), inputs)
    assert full.values.dtype == torch.float32
    assert half.values.dtype == torch.float32
    assert torch.isfinite(half.values).all()

# ----------------------------------------------------------------------------------------- release fixes
class GemmaLikeScaledEmbedding(torch.nn.Embedding):
    """Named like Gemma3TextScaledWordEmbedding: IG always starts such models from a zero vector."""

    def forward(self, input_ids):
        return super().forward(input_ids) * 2.0


def _gemma_like():
    model = _llama(pad_token_id=3, eos_token_id=7, bos_token_id=9)
    old = model.get_input_embeddings()
    new = GemmaLikeScaledEmbedding(old.num_embeddings, old.embedding_dim)
    with torch.no_grad():
        new.weight.copy_(old.weight)
    model.set_input_embeddings(new)
    return model


def test_ig_token_baseline_on_scaled_embeddings_raises_instead_of_starting_from_zero():
    """It used to run from the zero vector without a word while the caller asked for a token."""
    model = _gemma_like()
    for baseline in ("pad", "eos", "bos", 7):
        with pytest.raises(ValueError, match="scaled"):
            _run(model, "generation", IntegratedGradients(config={"n_steps": 2, "baseline": baseline}))
    with pytest.warns(RuntimeWarning, match="scaled"):
        raw = _run(model, "generation", IntegratedGradients(config={"n_steps": 2}))
    assert raw.metadata["baseline"] == "zero_embedding"
    raw = _run(model, "generation", IntegratedGradients(config={"n_steps": 2, "baseline": "zero"}))
    assert raw.metadata["baseline"] == "zero_embedding"


def _tiny_family(family):
    T = transformers
    torch.manual_seed(0)
    small = dict(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                 max_position_embeddings=64)
    if family == "opt":
        return T.OPTForCausalLM(T.OPTConfig(ffn_dim=64, word_embed_proj_dim=32, **small)).eval()
    if family == "gpt_neox":
        return T.GPTNeoXForCausalLM(T.GPTNeoXConfig(intermediate_size=64, **small)).eval()
    if family == "falcon":
        return T.FalconForCausalLM(T.FalconConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2,
                                                  num_attention_heads=2)).eval()
    if family == "phi":
        return T.PhiForCausalLM(T.PhiConfig(intermediate_size=64, **small)).eval()
    if family == "gemma2":
        return T.Gemma2ForCausalLM(T.Gemma2Config(intermediate_size=64, num_key_value_heads=1, head_dim=16,
                                                  **small)).eval()
    if family == "mixtral":
        return T.MixtralForCausalLM(T.MixtralConfig(intermediate_size=64, num_key_value_heads=1, num_local_experts=2,
                                                    num_experts_per_tok=1, **small)).eval()
    raise ValueError(family)


@pytest.mark.parametrize("family, module, rules", [
    ("opt", "transformers.models.opt.modeling_opt", "LayerNorm"),
    ("gpt_neox", "transformers.models.gpt_neox.modeling_gpt_neox", "LayerNorm"),
    ("falcon", "transformers.models.falcon.modeling_falcon", "LayerNorm"),
    ("phi", "transformers.models.phi.modeling_phi", "LayerNorm"),
    ("mixtral", "transformers.models.mixtral.modeling_mixtral", "RMSNorm and attention"),
    ("gemma2", None, None),
])
def test_lrp_routes_each_family_to_its_own_classes(family, module, rules):
    """Rules are only claimed for the module the model's classes live in (not another family's)."""
    from interpsuite.core.methods.lrp_backends import LXTBackend
    backend = LXTBackend(_tiny_family(family))
    got, patch_map = backend._get_model_module()
    assert (got.__name__ if got is not None else None) == module
    assert backend._partial_rules == rules
    assert (patch_map is not None) == (module is not None)


@pytest.mark.parametrize("family, label, rules", [
    ("opt", "lxt_partial", "LayerNorm only"),
    ("gpt_neox", "lxt_partial", "LayerNorm only"),
    ("falcon", "lxt_partial", "LayerNorm only"),
    ("phi", "lxt_partial", "LayerNorm only"),
    ("mixtral", "lxt_partial", "RMSNorm and attention only"),
    ("gemma2", "generic_input_x_grad", "none"),
])
def test_lrp_label_says_which_rules_were_applied(family, label, rules):
    model = _tiny_family(family)
    with pytest.warns(RuntimeWarning):
        raw = _run(model, "generation", LRPMethod())
    assert (raw.metadata["backend"], raw.metadata["lrp_rules"]) == (label, rules)
    assert torch.isfinite(raw.values).all()
    assert _lxt_leftovers(model) == []


def test_no_report_line_chooses_between_two_empty_strings():
    """A status that prints '' for pass and '' for fail reports nothing (this happened to two report lines)."""
    import pathlib, re
    import interpsuite
    root = pathlib.Path(interpsuite.__file__).parent
    pattern = re.compile(r"""(['"])\1\s+if\s+[^\n]*?\s+else\s+(['"])\2""")
    hits = [f"{p.relative_to(root)}:{i}" for p in root.rglob("*.py") if "tests" not in p.parts
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]
    assert hits == []
