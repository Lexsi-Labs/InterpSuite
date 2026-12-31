"""DLBacktrace import failures give a reason the user can act on, and the method runs where it can."""
import builtins

import pytest
import torch
import transformers

import interpsuite
from interpsuite import ExplanationRun, GenerationTarget
from interpsuite.core.methods import relevance


class _Tok:
    pad_token_id = 0
    eos_token_id = 1

    def decode(self, ids, **_):
        return " ".join(str(int(i)) for i in ids)


def _fresh_import(monkeypatch, exc):
    """Make the next dl_backtrace import raise `exc`, and clear the cached attempt."""
    real_import = builtins.__import__

    def fake(name, *args, **kwargs):
        if name.split(".")[0] == "dl_backtrace":
            raise exc
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    monkeypatch.setattr(relevance, "_DLBacktrace", None)
    monkeypatch.setattr(relevance, "_dlbacktrace_import_attempted", False)
    monkeypatch.setattr(relevance, "_dlbacktrace_import_error", None)


@pytest.mark.parametrize("exc, expected", [
    (ModuleNotFoundError("No module named 'dl_backtrace'", name="dl_backtrace"), "pip install dl-backtrace"),
    (ModuleNotFoundError("No module named 'setuptools'", name="setuptools"), "pip install setuptools"),
    (OSError("CUDA_HOME environment variable is not set. Please set it to your CUDA install root."), "CUDA toolkit"),
    (ValueError("Unknown CUDA arch (12.0) or GPU not supported"), "cannot run on this GPU"),
    (RuntimeError("Ninja is required to load C++ extensions"), "pip install ninja"),
    (RuntimeError("something else broke"), "RuntimeError: something else broke"),
])
def test_status_names_the_real_reason(monkeypatch, exc, expected):
    _fresh_import(monkeypatch, exc)
    status = interpsuite.dlbacktrace_status()
    assert status["available"] is False
    assert expected in status["reason"]


def test_importing_dlbacktrace_does_not_switch_warnings_off(monkeypatch):
    """dl-backtrace calls warnings.filterwarnings("ignore") at import; the user's filters must survive it."""
    import warnings
    real_import = builtins.__import__

    def fake(name, *args, **kwargs):
        if name.split(".")[0] == "dl_backtrace":
            warnings.filterwarnings("ignore")
            raise OSError("CUDA_HOME environment variable is not set.")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    monkeypatch.setattr(relevance, "_DLBacktrace", None)
    monkeypatch.setattr(relevance, "_dlbacktrace_import_attempted", False)
    monkeypatch.setattr(relevance, "_dlbacktrace_import_error", None)
    before = list(warnings.filters)
    assert interpsuite.dlbacktrace_status()["available"] is False
    assert list(warnings.filters) == before


def test_the_causal_mask_step_is_replaced_only_without_padding():
    """The step dl-backtrace mis-executes is the identity without padding; with padding it is left alone."""
    from transformers.modeling_attn_mask_utils import AttentionMaskConverter
    original = AttentionMaskConverter.__dict__["_unmask_unattended"]
    mask = torch.tensor([[[[0.0, -1e30], [0.0, 0.0]]]])
    with relevance._causal_mask_left_as_built({"attention_mask": torch.ones(1, 2, dtype=torch.long)}) as active:
        assert active is True
        assert AttentionMaskConverter._unmask_unattended(mask, -1e30) is mask
    assert AttentionMaskConverter.__dict__["_unmask_unattended"] is original
    with relevance._causal_mask_left_as_built({"attention_mask": torch.tensor([[0, 1]])}) as active:
        assert active is False
        assert AttentionMaskConverter.__dict__["_unmask_unattended"] is original
    with pytest.raises(ZeroDivisionError):                       # restored also when the run fails
        with relevance._causal_mask_left_as_built({}):
            1 / 0
    assert AttentionMaskConverter.__dict__["_unmask_unattended"] is original


def test_the_model_and_torch_settings_are_put_back_after_a_dlbacktrace_run():
    """dl-backtrace freezes every parameter of the model and changes global torch settings."""
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2,
                                                                 n_positions=16))
    first = next(model.parameters())
    first.requires_grad_(False)                      # the caller's own choice for one parameter must survive too
    before = (torch.get_default_dtype(), torch.are_deterministic_algorithms_enabled(),
              torch.backends.cudnn.benchmark, torch.is_grad_enabled())
    with relevance._model_and_torch_state_restored(model):
        model.requires_grad_(False)                  # what dl-backtrace does
        torch.set_default_dtype(torch.float64)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = not before[2]
        torch.set_grad_enabled(False)
    after = (torch.get_default_dtype(), torch.are_deterministic_algorithms_enabled(),
             torch.backends.cudnn.benchmark, torch.is_grad_enabled())
    assert after == before
    assert first.requires_grad is False
    assert all(p.requires_grad for p in list(model.parameters())[1:])


def test_the_environments_own_ninja_is_put_on_path(monkeypatch, tmp_path):
    """Python started by its full path, environment not activated: ninja is installed but not on PATH."""
    (tmp_path / "ninja").write_text("")
    monkeypatch.setenv("PATH", "/nowhere")
    monkeypatch.setattr("sysconfig.get_path", lambda name: str(tmp_path))
    relevance._put_ninja_on_path()
    import os
    assert os.environ["PATH"].split(os.pathsep) == [str(tmp_path), "/nowhere"]
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ninja")   # already on PATH: nothing changes
    monkeypatch.setenv("PATH", "/nowhere")
    relevance._put_ninja_on_path()
    assert os.environ["PATH"] == "/nowhere"


def test_first_token_check_compares_with_the_models_own_next_token():
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2,
                                                                 n_positions=16)).eval()
    inputs = {"input_ids": torch.tensor([[3, 4, 5]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    with torch.no_grad():
        last = model(**inputs).logits[0, -1]
    best, worst = int(last.argmax()), int(last.argmin())
    same = relevance._first_token_check(model, inputs, torch.tensor([[3, 4, 5, best]]))
    assert same == {"dlbacktrace_token": best, "model_token": best, "match": True,
                    "model_rank_of_dlbacktrace_token": 1, "largest_logit_difference": None, "reproduces_model": True}
    other = relevance._first_token_check(model, inputs, torch.tensor([[3, 4, 5, worst, 7]]))
    assert other["match"] is False and other["model_rank_of_dlbacktrace_token"] == 50
    assert other["reproduces_model"] is False
    # With DLBacktrace's scores for the step, the logits decide: the same top token is not enough.
    exact = relevance._first_token_check(model, inputs, torch.tensor([[3, 4, 5, best]]), last.reshape(1, -1).clone())
    assert exact["largest_logit_difference"] == 0.0 and exact["reproduces_model"] is True
    shifted = last.clone(); shifted[worst] += 2.0          # still the same argmax
    off = relevance._first_token_check(model, inputs, torch.tensor([[3, 4, 5, best]]), shifted.reshape(1, -1))
    assert off["match"] is True and off["reproduces_model"] is False
    assert abs(off["largest_logit_difference"] - 2.0) < 1e-5
    assert relevance._first_token_check(model, inputs, torch.tensor([[3, 4, 5]])) is None      # nothing generated
    assert relevance._first_token_check(model, inputs, None) is None


def test_accessing_the_class_never_raises_and_explain_gives_the_reason(monkeypatch):
    _fresh_import(monkeypatch, OSError("CUDA_HOME environment variable is not set."))
    method = interpsuite.DLBacktraceMethod(config={"dl_task": "generation", "tokenizer": _Tok(), "max_new_tokens": 1})
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2,
                                                                 n_positions=16)).eval()
    inputs = {"input_ids": torch.tensor([[3, 4, 5]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    with pytest.raises(ImportError, match="CUDA toolkit"):
        ExplanationRun(model=model, inputs=inputs, target_spec=GenerationTarget(), method=method,
                       task_type="generation", seed=0, tokenizer=_Tok()).execute()


def test_a_failed_import_is_reported_the_same_way_on_every_call(monkeypatch):
    _fresh_import(monkeypatch, OSError("CUDA_HOME environment variable is not set."))
    first = interpsuite.dlbacktrace_status()["reason"]
    assert interpsuite.dlbacktrace_status()["reason"] == first


def test_dlbacktrace_runs_where_it_is_available():
    """The one test that executes DLBacktrace. It needs the CUDA toolkit, so it is skipped with the reason elsewhere."""
    status = interpsuite.dlbacktrace_status()
    if not status["available"]:
        pytest.skip(status["reason"])
    tok = transformers.AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    model = transformers.AutoModelForCausalLM.from_pretrained("sshleifer/tiny-gpt2", torch_dtype=torch.float32).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    inputs = {k: v.to(device) for k, v in tok("The capital of France is", return_tensors="pt").items()}
    method = interpsuite.DLBacktraceMethod(config={"dl_task": "generation", "tokenizer": tok, "max_new_tokens": 1})
    out = ExplanationRun(model=model, inputs=inputs, target_spec=GenerationTarget(), method=method,
                         task_type="generation", seed=0, tokenizer=tok).execute()
    # For generation DLBacktrace returns its relevance trace: one dict per generated token, node name -> tensor.
    trace = out["raw"].values["relevance_trace"]
    assert isinstance(trace, list) and trace, "DLBacktrace returned no relevance trace"
    token_scores = trace[0]["input_ids"]
    assert token_scores.numel() == inputs["input_ids"].shape[1]
    assert torch.isfinite(token_scores).all()
    assert any(torch.is_tensor(v) and bool((v != 0).any()) for v in trace[0].values())
    # The standard output is one score per input token, taken from that trace.
    canonical = out["canonical"].values
    assert torch.is_tensor(canonical) and canonical.shape == (inputs["input_ids"].shape[1],)
    assert torch.equal(canonical.cpu(), token_scores.reshape(-1).cpu())
    # The run records whether DLBacktrace's first token is the model's own (it warns when it is not).
    check = out["raw"].metadata["first_token_check"]
    assert check is not None and check["model_rank_of_dlbacktrace_token"] >= 1


@pytest.mark.parametrize("wrapped", [False, True])
def test_dlbacktrace_reproduces_a_llama_type_model_loaded_with_fused_attention(wrapped):
    """Needs the CUDA toolkit. dl-backtrace wipes the causal mask of fused (sdpa) attention on a CUDA device; the
    method has to reproduce the model's logits anyway and leave the model's setting as it was. Also for a
    hand-written wrapper whose forward returns the logits."""
    status = interpsuite.dlbacktrace_status()
    if not status["available"]:
        pytest.skip(status["reason"])
    name = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    tok = transformers.AutoTokenizer.from_pretrained(name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32,
                                                                attn_implementation="sdpa").eval().to(device)

    class Wrapper(torch.nn.Module):          # as in the Qwen3 text-generation Colab; dl-backtrace looks for .model
        def __init__(self, hf):
            super().__init__()
            self.model = hf

        def forward(self, input_ids, attention_mask=None):
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    model = Wrapper(hf_model).eval() if wrapped else hf_model
    inputs = {k: v.to(device) for k, v in tok("The capital of France is not in", return_tensors="pt").items()
              if k in ("input_ids", "attention_mask")}
    method = interpsuite.DLBacktraceMethod(config={"dl_task": "generation", "tokenizer": tok, "max_new_tokens": 1})
    out = ExplanationRun(model=model, inputs=inputs, target_spec=GenerationTarget(), method=method,
                         task_type="generation", seed=0, tokenizer=tok).execute()
    meta = out["raw"].metadata
    assert meta["first_token_check"]["reproduces_model"], meta["first_token_check"]
    assert meta["causal_mask_step_replaced"] is True
    assert meta["attention_implementation"] in ("sdpa", "eager")
    assert hf_model.config._attn_implementation == "sdpa"          # the model's own setting is back
    assert all(p.requires_grad for p in hf_model.parameters())     # dl-backtrace froze them; they are thawed again


def test_single_token_generation_projects_to_one_score_per_token():
    """No GPU needed: the projection of a DLBacktrace generation trace."""
    from interpsuite.core.output import RawOutput
    from interpsuite.core.projection import CanonicalProjector

    scores = torch.tensor([[0.1, -0.2, 0.3, 0.0, 0.5]])
    raw = RawOutput(values={"relevance_trace": [{"output": torch.zeros(1, 5, 7), "input_ids": scores}]},
                    method_name="DLBacktrace", target_scalar_value=None, metadata={"dl_task": "generation"})
    canonical = CanonicalProjector.project(raw, "generation")
    assert torch.equal(canonical.values, scores[0])
    assert canonical.provenance["value_structure"] == "token_scores"
    assert interpsuite.canonical_values_for_evaluation(canonical).shape == (5,)


def test_token_relevance_is_recovered_from_the_node_that_adds_the_embeddings():
    """No GPU needed. The shape of the problem seen on DistilBERT and BERT: 'input_ids' and the embeddings are zero,
    the add node holds one block per input."""
    seq, hidden = 4, 3
    word = torch.arange(seq * hidden, dtype=torch.float32).reshape(1, seq, hidden) + 1
    position = torch.full((1, seq, hidden), 9.0)
    rel = {"input_ids": torch.zeros(1, seq), "embedding": torch.zeros(1, seq, hidden),
           "embedding_1": torch.zeros(1, seq, hidden), "add_8": torch.stack([position, word]).numpy()}
    node_io = {"input_ids": {"input_sources": [], "output_children": ["embedding"]},
               "embedding": {"input_sources": ["input_ids"], "output_children": ["add_8"]},
               "embedding_1": {"input_sources": ["slice_1"], "output_children": ["add_8"]},
               "add_8": {"input_sources": ["embedding_1", "embedding"], "output_children": ["layer_norm"]}}
    tokens, source = relevance._recover_token_relevance(rel, node_io, seq)
    assert source == "add_8[1]"
    assert torch.equal(tokens, word.sum(dim=-1))
    assert relevance._recover_token_relevance({"input_ids": torch.zeros(1, seq)}, node_io, seq) == (None, None)


def test_dlbacktrace_classifier_token_scores_are_not_all_zero():
    """Needs the CUDA toolkit. DistilBERT is one of the graphs where dl-backtrace leaves 'input_ids' at zero."""
    status = interpsuite.dlbacktrace_status()
    if not status["available"]:
        pytest.skip(status["reason"])
    from interpsuite import LogitTarget
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = transformers.DistilBertForSequenceClassification(transformers.DistilBertConfig(
        vocab_size=100, dim=32, n_layers=2, n_heads=2, hidden_dim=64, max_position_embeddings=64,
        num_labels=2)).eval().to(device)
    inputs = {"input_ids": torch.tensor([[2, 11, 12, 13, 14, 3]], device=device),
              "attention_mask": torch.ones(1, 6, dtype=torch.long, device=device)}
    with pytest.warns(RuntimeWarning, match="word embeddings"):
        out = ExplanationRun(model=model, inputs=inputs, target_spec=LogitTarget(class_idx=1),
                             method=interpsuite.DLBacktraceMethod(config={"dl_task": "text-classification"}),
                             task_type="text-classification", seed=0).execute()
    scores = out["canonical"].values
    assert scores.shape == (6,) and torch.isfinite(scores).all() and bool((scores != 0).any())
    assert out["raw"].metadata["token_relevance_source"] != "input_ids"


def test_a_broken_lxt_import_is_not_reported_as_a_missing_package():
    """With transformers 5 LXT is installed and cannot be imported; the message has to say that."""
    from interpsuite.core.methods import lrp_backends
    reason = lrp_backends._lxt_import_failure_reason(ImportError("cannot import name 'X' from 'transformers'"))
    assert "is installed but could not be imported" in reason and "cannot import name 'X'" in reason
    assert "pip install lxt" not in reason


def test_a_model_that_is_not_float32_is_refused_with_the_reason(monkeypatch):
    """dl-backtrace works in float32 only; a bfloat16 model used to fail deep inside its tracing."""
    monkeypatch.setattr(relevance, "_import_dlbacktrace", lambda: object())       # as if dl-backtrace could run here
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2,
                                                                 n_positions=16)).eval().to(torch.bfloat16)
    inputs = {"input_ids": torch.tensor([[3, 4, 5]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    method = interpsuite.DLBacktraceMethod(config={"dl_task": "generation", "tokenizer": _Tok(), "max_new_tokens": 1})
    with pytest.raises(ValueError, match="needs a float32 model and this one is bfloat16"):
        ExplanationRun(model=model, inputs=inputs, target_spec=GenerationTarget(), method=method,
                       task_type="generation", seed=0, tokenizer=_Tok()).execute()
    assert next(model.parameters()).dtype == torch.bfloat16                      # the model is not changed


def test_a_run_that_does_not_reproduce_the_model_is_an_error_unless_allowed():
    """The relevance of such a run explains another computation; it must not be returned silently."""
    check = {"dlbacktrace_token": 7, "model_token": 3, "match": False, "model_rank_of_dlbacktrace_token": 40,
             "largest_logit_difference": 81.47, "reproduces_model": False}
    with pytest.raises(RuntimeError, match="does not reproduce the model") as err:
        relevance._report_mismatch(check, {"dl_task": "generation"})
    assert "81.47" in str(err.value) and "allow_mismatch" in str(err.value) and "padded input" in str(err.value)
    with pytest.warns(RuntimeWarning, match="allow_mismatch is set"):
        relevance._report_mismatch(check, {"dl_task": "generation", "allow_mismatch": True})


def test_the_logit_comparison_ignores_what_a_repetition_penalty_changes():
    """dl-backtrace returns scores after the generation-config processors; a penalty on prompt tokens is not a wrong
    forward pass, a shift on any other token is."""
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2,
                                                                 n_positions=16)).eval()
    inputs = {"input_ids": torch.tensor([[3, 4, 5]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    with torch.no_grad():
        last = model(**inputs).logits[0, -1]
    best = int(last.argmax())
    penalised = last.clone()
    penalised[[3, 4, 5]] = penalised[[3, 4, 5]] / 1.3 - 5.0             # only tokens of the prompt
    penalised[7] = float("-inf")                                         # a banned token
    penalised[9] = -1e9                                                  # switched off by min_new_tokens
    same = relevance._first_token_check(model, inputs, torch.tensor([[3, 4, 5, best]]), penalised.reshape(1, -1))
    assert same["largest_logit_difference"] == 0.0 and same["reproduces_model"] is True
    wrong = last.clone()
    wrong[20] += 3.0                                                     # a token outside the prompt
    off = relevance._first_token_check(model, inputs, torch.tensor([[3, 4, 5, best]]), wrong.reshape(1, -1))
    assert off["reproduces_model"] is False and abs(off["largest_logit_difference"] - 3.0) < 1e-5
    blown = last.clone()
    blown[21] = 1e9                                                      # a huge positive score is not a switched-off token
    bad = relevance._first_token_check(model, inputs, torch.tensor([[3, 4, 5, 21]]), blown.reshape(1, -1))
    assert bad["reproduces_model"] is False


def test_a_padded_input_that_cannot_be_checked_is_refused(monkeypatch):
    """Two padded prompts in one batch: no comparison with the model is possible, and the mask is lost."""
    monkeypatch.setattr(relevance, "_import_dlbacktrace", lambda: object())       # as if dl-backtrace could run here
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=50, n_embd=16, n_layer=1, n_head=2,
                                                                 n_positions=16)).eval()
    model.config._attn_implementation = "sdpa"
    inputs = {"input_ids": torch.tensor([[3, 4, 5], [0, 6, 7]]), "attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]])}
    method = interpsuite.DLBacktraceMethod(config={"dl_task": "generation", "tokenizer": _Tok(), "max_new_tokens": 1})
    with pytest.raises(ValueError, match="padded input cannot be checked"):
        method.explain(model, inputs, GenerationTarget())


def test_unrecognised_import_failure_says_when_no_gpu_is_visible(monkeypatch):
    """An import error the library does not recognise still says that no CUDA device is visible (seen with a
    newer torch and hidden GPUs: 'IndexError: list index out of range')."""
    import torch
    from interpsuite.core.methods.relevance import _dlbacktrace_failure_reason
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    reason = _dlbacktrace_failure_reason(IndexError("list index out of range"))
    assert "IndexError: list index out of range" in reason and "no CUDA device" in reason
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert "no CUDA device" not in _dlbacktrace_failure_reason(IndexError("list index out of range"))
