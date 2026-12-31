"""
Tests for interpsuite.mechanistic: activation patching and logit lens.
Every check uses a case where the right answer is known in advance.
"""
import pytest
import torch
import torch.nn as nn

from interpsuite.mechanistic import activation_patching, logit_difference, logit_lens


# ------------------------------------------------------------------------------------------- toy models
class PerPos(nn.Module):
    """h + A h at every position (no mixing between tokens)."""
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)

    def forward(self, h):
        return h + self.lin(h)


class MoveOneToLast(nn.Module):
    """Copies (a map of) token 1's state into the last token: the only place information moves between tokens."""
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)

    def forward(self, h):
        add = torch.zeros_like(h)
        add[:, -1] = self.lin(h[:, 1])
        return h + add


class ToyLM(nn.Module):
    """Linear toy: embed -> 3 blocks -> read the last token. Block 1 is the only one that mixes tokens."""
    def __init__(self, vocab=12, d=6, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([PerPos(d), MoveOneToLast(d), PerPos(d)])
        self.head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)

    def forward(self, input_ids, **kw):
        h = self.emb(input_ids)
        for blk in self.layers:
            h = blk(h)
        return self.head(h[:, -1])                       # [batch, vocab]


CLEAN = torch.tensor([[0, 1, 2, 3]])
CORR = torch.tensor([[0, 5, 2, 3]])                      # differs only at token 1


def _toy_metric():
    m = ToyLM().eval()
    with torch.no_grad():
        lc, lx = m(CLEAN)[0], m(CORR)[0]
    good, bad = int(torch.argmax(lc - lx)), int(torch.argmin(lc - lx))   # tokens the change pushes most
    return m, logit_difference(good, bad)


# ------------------------------------------------------------------------------------------- activation patching
def test_activation_patching_finds_where_information_moves():
    m, metric = _toy_metric()
    res = activation_patching(m, CLEAN, CORR, metric)
    assert res.layers == ["layers.0", "layers.1", "layers.2"]
    expected = torch.tensor([[0., 1., 0., 0.],          # before the move: the information sits at token 1
                             [0., 0., 0., 1.],          # after the move: it sits at the last token
                             [0., 0., 0., 1.]])
    assert torch.allclose(res.scores, expected, atol=1e-5), res.scores
    top = res.top(1)[0]
    assert top["score"] == pytest.approx(1.0, abs=1e-5)


def test_noise_direction_and_all_positions():
    m, metric = _toy_metric()
    res = activation_patching(m, CLEAN, CORR, metric, direction="noise")
    assert res.scores[0, 1] == pytest.approx(1.0, abs=1e-5) and res.scores[0, 0] == pytest.approx(0.0, abs=1e-6)
    whole = activation_patching(m, CLEAN, CORR, metric, positions="all")
    assert whole.positions is None and whole.scores.shape == (3, 1)
    assert torch.allclose(whole.scores, torch.ones(3, 1), atol=1e-5)    # a whole layer carries everything


def test_patching_refuses_bad_inputs():
    m, metric = _toy_metric()
    with pytest.raises(ValueError, match="same shape"):
        activation_patching(m, CLEAN, torch.tensor([[0, 5, 2]]), metric)
    with pytest.raises(ValueError, match="no\\s+difference|there is no"):
        activation_patching(m, CLEAN, CLEAN.clone(), metric)
    with pytest.raises(KeyError, match="not a module"):
        activation_patching(m, CLEAN, CORR, metric, layers=["layers.9"])


# ------------------------------------------------------------------------------------------- real architectures
def _tiny_gpt2():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(n_layer=3, n_embd=32, n_head=2, vocab_size=64, n_positions=32)
    return transformers.GPT2LMHeadModel(cfg).eval()


def _tiny_llama():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                                   num_key_value_heads=2, vocab_size=64, max_position_embeddings=32)
    return transformers.LlamaForCausalLM(cfg).eval()


@pytest.mark.parametrize("make", [_tiny_gpt2, _tiny_llama])
def test_patching_on_hf_models(make):
    m = make()
    clean = {"input_ids": torch.tensor([[3, 7, 9, 11, 4]])}
    corr = {"input_ids": torch.tensor([[3, 7, 21, 11, 4]])}
    with torch.no_grad():
        d = m(**clean).logits[0, -1] - m(**corr).logits[0, -1]
    metric = logit_difference(int(d.argmax()), int(d.argmin()))
    res = activation_patching(m, clean, corr, metric)
    assert len(res.layers) == m.config.num_hidden_layers
    # the last token's state after the last block decides the last token's logits alone
    assert res.scores[-1, -1] == pytest.approx(1.0, abs=1e-4)
    assert torch.allclose(res.scores[-1, :-1], torch.zeros(4), atol=1e-4)
    # tokens before the changed one cannot carry the change (causal attention)
    assert torch.allclose(res.scores[:, :2], torch.zeros(len(res.layers), 2), atol=1e-4)
    whole = activation_patching(m, clean, corr, metric, positions="all")
    assert torch.allclose(whole.scores, torch.ones_like(whole.scores), atol=1e-4)


def test_target_spec_as_metric():
    from interpsuite.core.target import LogProbTarget
    m = _tiny_gpt2()
    clean = {"input_ids": torch.tensor([[3, 7, 9, 11, 4]])}
    corr = {"input_ids": torch.tensor([[3, 7, 21, 11, 4]])}
    res = activation_patching(m, clean, corr, LogProbTarget(position=-1, token_id=5))
    assert res.scores[-1, -1] == pytest.approx(1.0, abs=1e-4)


def test_target_metric_refuses_targets_that_pick_the_top_token():
    """Clean, corrupted and patched runs would each be scored on their own top token: refuse, do not mix words."""
    from interpsuite.core.target import GenerationTarget, LogProbTarget, MaxLogitTarget
    from interpsuite.mechanistic import target_metric
    m = _tiny_gpt2()
    clean = {"input_ids": torch.tensor([[3, 7, 9, 11, 4]])}
    corr = {"input_ids": torch.tensor([[3, 7, 21, 11, 4]])}
    for spec in (MaxLogitTarget(), LogProbTarget(position=-1), GenerationTarget()):
        with pytest.raises(ValueError, match="different words"):
            target_metric(spec)
        with pytest.raises(ValueError, match="different words"):
            activation_patching(m, clean, corr, spec)
    assert callable(target_metric(LogProbTarget(position=-1, token_id=5)))


def test_patching_refuses_to_read_padding():
    """A right-padded batch: the last position is padding for the shorter prompt, so it must not be scored there."""
    from interpsuite.core.target import LogProbTarget
    m = _tiny_gpt2()
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    clean = {"input_ids": torch.tensor([[3, 7, 9, 11, 4], [5, 8, 2, 0, 0]]), "attention_mask": mask}
    corr = {"input_ids": torch.tensor([[3, 7, 21, 11, 4], [5, 30, 2, 0, 0]]), "attention_mask": mask}
    with pytest.raises(ValueError, match="padding for prompt\\(s\\) \\[1\\]"):
        activation_patching(m, clean, corr, logit_difference(1, 2))
    with pytest.raises(ValueError, match="padding"):
        activation_patching(m, clean, corr, LogProbTarget(position=-1, token_id=5))
    # padded on the left: the last position is a real token in every prompt, so it runs
    lmask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
    lclean = {"input_ids": torch.tensor([[3, 7, 9, 11, 4], [0, 0, 5, 8, 2]]), "attention_mask": lmask}
    lcorr = {"input_ids": torch.tensor([[3, 7, 21, 11, 4], [0, 0, 5, 30, 2]]), "attention_mask": lmask}
    with torch.no_grad():
        d = (m(**lclean).logits[:, -1] - m(**lcorr).logits[:, -1]).mean(0)
    res = activation_patching(m, lclean, lcorr, logit_difference(int(d.argmax()), int(d.argmin())))
    assert res.scores.shape == (3, 5) and torch.isfinite(res.scores).all()


def test_padding_check_leaves_classifiers_alone():
    """2-D outputs (a classifier) read no token position: right padding is normal there and must not be refused."""
    m, metric = _toy_metric()
    mask = torch.tensor([[1, 1, 1, 0]])
    res = activation_patching(m, {"input_ids": CLEAN, "attention_mask": mask},
                              {"input_ids": CORR, "attention_mask": mask}, metric)
    assert torch.isfinite(res.scores).all()


def test_tools_put_the_model_back_in_its_training_mode():
    from interpsuite.core.target import LogProbTarget
    m = _tiny_gpt2()
    m.train()
    m.transformer.h[0].eval()                        # a part the user keeps in eval mode on purpose
    clean = {"input_ids": torch.tensor([[3, 7, 9, 11, 4]])}
    corr = {"input_ids": torch.tensor([[3, 7, 21, 11, 4]])}
    activation_patching(m, clean, corr, LogProbTarget(position=-1, token_id=5))
    logit_lens(m, clean)
    assert m.training and m.transformer.h[1].training and m.lm_head.training
    assert not m.transformer.h[0].training and not m.transformer.h[0].attn.training
    m.eval()
    logit_lens(m, clean)
    assert not any(x.training for x in m.modules())  # eval stays eval


# ------------------------------------------------------------------------------------------- logit lens
@pytest.mark.parametrize("make", [_tiny_gpt2, _tiny_llama])
def test_logit_lens_last_layer_matches_the_model(make):
    m = make()
    ids = {"input_ids": torch.tensor([[3, 7, 9, 11, 4]])}
    with torch.no_grad():
        final = torch.softmax(m(**ids).logits[0, -1].float(), -1)
    top = int(final.argmax())
    res = logit_lens(m, ids, top_k=3, target=top)
    n_blocks = len(res.layers) - 1
    assert res.layers[0] == "embeddings" and n_blocks >= 2
    assert res.final_check < 1e-4
    assert int(res.top_ids[-1, 0, 0]) == top
    assert float(res.top_probs[-1, 0, 0]) == pytest.approx(float(final[top]), abs=1e-5)
    assert float(res.kl_to_final[-1, 0]) == pytest.approx(0.0, abs=1e-5)
    assert int(res.target_rank[-1, 0]) == 1
    assert res.first_layer_where_top() is not None
    allpos = logit_lens(m, ids, position="all", include_embeddings=False)
    assert allpos.top_ids.shape == (n_blocks, 5, 5)
    assert "KL to final" in res.table()


def test_logit_lens_text_target_must_be_one_token():
    m = _tiny_gpt2()

    class Tok:
        def encode(self, s, add_special_tokens=False):
            return [1, 2] if len(s) > 3 else [1]

        def decode(self, ids):
            return "".join(chr(97 + i % 26) for i in ids)
    with pytest.raises(ValueError, match="single token"):
        logit_lens(m, torch.tensor([[1, 2, 3]]), target=" Paris", tokenizer=Tok())
    res = logit_lens(m, torch.tensor([[1, 2, 3]]), target=" P", tokenizer=Tok())
    assert res.target_id == 1 and res.top_tokens is not None


def test_logit_lens_default_position_skips_right_padding():
    """With right padding, position -1 must read the last real token, not a padding token."""
    m = _tiny_gpt2()
    plain = logit_lens(m, {"input_ids": torch.tensor([[3, 7, 9, 11, 4]])})
    padded = logit_lens(m, {"input_ids": torch.tensor([[3, 7, 9, 11, 4, 0, 0]]),
                            "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0]])})
    assert plain.positions == [4] and padded.positions == [4]
    assert torch.equal(plain.top_ids, padded.top_ids)
    # an explicit index past the end is an error, not a silent wrap-around
    with pytest.raises(ValueError):
        logit_lens(m, {"input_ids": torch.tensor([[3, 7, 9]])}, position=5)


def test_find_blocks_fallback_warns_and_skips_vision_tower():
    from interpsuite.mechanistic._hooks import find_blocks

    class TwoTowers(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.ModuleList([nn.Linear(4, 4) for _ in range(10)])   # longer, but vision
            self.text_stack = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])

    with pytest.warns(RuntimeWarning, match="longest ModuleList"):
        names = find_blocks(TwoTowers())
    assert names == [f"text_stack.{i}" for i in range(4)]

def test_explicit_positions_are_checked():
    """A list of positions: in range (no wrap-around), same shape and same padding in both runs."""
    m, metric = _toy_metric()
    res = activation_patching(m, CLEAN, CORR, metric, positions=[1, -1])
    assert res.positions == [1, 3]
    full = activation_patching(m, CLEAN, CORR, metric)
    assert torch.allclose(res.scores, full.scores[:, [1, 3]], atol=1e-6)
    for bad in ([4], [-5]):
        with pytest.raises(ValueError, match="out of range"):
            activation_patching(m, CLEAN, CORR, metric, positions=bad)
    with pytest.raises(ValueError, match="same shape"):
        activation_patching(m, CLEAN, torch.tensor([[0, 5, 2]]), metric, positions=[1])
    clean = {"input_ids": CLEAN, "attention_mask": torch.tensor([[1, 1, 1, 1]])}
    corr = {"input_ids": CORR, "attention_mask": torch.tensor([[0, 1, 1, 1]])}
    for positions in ([1], "each"):
        with pytest.raises(ValueError, match="attention masks"):
            activation_patching(m, clean, corr, metric, positions=positions)
    # no mask on one side means "every token is real", the same as a mask of ones
    ok = activation_patching(m, clean, {"input_ids": CORR}, metric, positions=[1])
    assert ok.positions == [1]
