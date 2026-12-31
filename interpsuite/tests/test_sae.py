"""interpsuite.sae: loading, the encode/decode maths, attaching without changing the model, ablation, scoring."""
import json
import os

import pytest
import torch

from interpsuite.pruning_integration import get_neuron_importance
from interpsuite.sae import SAE, attach_sae, sae_quality

D, F = 32, 96


def _tiny_gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=D, n_positions=64, vocab_size=100)).eval()


def _weights(seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(D, F, generator=g) * 0.3, torch.randn(F, generator=g) * 0.1,
            torch.randn(F, D, generator=g) * 0.3, torch.randn(D, generator=g) * 0.1)


def _ids(L=9, seed=0):
    return torch.randint(0, 100, (1, L), generator=torch.Generator().manual_seed(seed))


def test_encode_decode_match_the_formula_and_jumprelu():
    W_enc, b_enc, W_dec, b_dec = _weights()
    x = torch.randn(4, D)
    sae = SAE(W_enc, b_enc, W_dec, b_dec)
    f = torch.relu((x - b_dec) @ W_enc + b_enc)
    torch.testing.assert_close(sae.encode(x), f)
    torch.testing.assert_close(sae(x), f @ W_dec + b_dec)
    thr = torch.full((F,), 0.2)
    jr = SAE(W_enc, b_enc, W_dec, b_dec, activation="jumprelu", threshold=thr)
    pre = (x - b_dec) @ W_enc + b_enc
    torch.testing.assert_close(jr.encode(x), pre * (pre > 0.2))
    with pytest.raises(ValueError):
        SAE(W_enc, b_enc, W_dec, b_dec, activation="jumprelu")
    with pytest.raises(ValueError):
        SAE(W_enc, b_enc[:5], W_dec, b_dec)


def test_center_input_ignores_the_per_token_mean():
    W_enc, b_enc, W_dec, b_dec = _weights()
    sae = SAE(W_enc, b_enc, W_dec, b_dec, center_input=True)
    x = torch.randn(4, D)
    torch.testing.assert_close(sae.encode(x + 3.0), sae.encode(x))            # a shift along all dims is ignored
    xc = x - x.mean(-1, keepdim=True)
    torch.testing.assert_close(sae.encode(x), torch.relu((xc - b_dec) @ W_enc + b_enc))
    model, ids = _tiny_gpt2(), _ids()
    with torch.no_grad():
        lg0 = model(input_ids=ids).logits
        with attach_sae(model, sae, at="transformer.h.1"):                      # observe mode: still no change
            lg1 = model(input_ids=ids).logits
    assert torch.equal(lg0, lg1)


def test_observe_mode_changes_nothing_and_is_removed_afterwards():
    model, ids = _tiny_gpt2(), _ids()
    names_before = [n for n, _ in model.named_modules()]
    emb = model.get_input_embeddings()

    def run():
        e = emb(ids).detach().requires_grad_(True)
        out = model(inputs_embeds=e).logits
        out[0, -1, 3].backward()
        return out.detach(), e.grad
    lg0, g0 = run()
    with attach_sae(model, SAE(*_weights()), at="transformer.h.1") as h:
        assert h.feature_layer == "transformer.h.1.sae.encoder"
        assert "transformer.h.1.sae.encoder" in dict(model.named_modules())
        lg1, g1 = run()
    assert torch.equal(lg0, lg1)                       # same values
    torch.testing.assert_close(g0, g1)                 # same gradients upstream
    assert [n for n, _ in model.named_modules()] == names_before
    lg2, _ = run()
    assert torch.equal(lg0, lg2)


def test_feature_gradient_is_the_layer_gradient_through_the_decoder():
    model, ids = _tiny_gpt2(), _ids()
    sae = SAE(*_weights())
    feats = {}

    def keep(m, a, o):          # must return None: a returned value would replace the output
        o.retain_grad()
        feats["pre"] = o
    hook = sae.encoder.register_forward_hook(keep)
    store = {}
    def grab(m, args, kw):      # runs after attach_sae's hook: sees the block input the model actually uses
        store["x"] = args[0] if args else kw["hidden_states"]
    with attach_sae(model, sae, at="transformer.h.1") as h:
        h2 = model.transformer.h[1].register_forward_pre_hook(grab, with_kwargs=True)
        out = model(input_ids=ids).logits
        x_in = store["x"]
        x_in.retain_grad()
        out[0, -1, 5].backward()
        h2.remove()
    hook.remove()
    pre = feats["pre"]
    active = (pre > 0).float()
    expected = (x_in.grad @ sae.decoder.weight) * active            # dL/df = dL/dx W_dec^T on active features
    torch.testing.assert_close(pre.grad, expected, atol=1e-6, rtol=1e-4)


def test_replace_mode_and_ablation():
    model, ids = _tiny_gpt2(), _ids()
    sae = SAE(*_weights())
    block = model.transformer.h[1]
    store = {}

    def grab(m, args, kw):
        store["x"] = (args[0] if args else kw["hidden_states"]).detach()
    hk = block.register_forward_pre_hook(grab, with_kwargs=True)
    with torch.no_grad():
        model(input_ids=ids)
    hk.remove()
    x = store["x"]

    def run_with_input(new_x):
        def sub(m, args, kw):
            return ((new_x,) + tuple(args[1:]), kw) if args else (args, {**kw, "hidden_states": new_x})
        hk2 = block.register_forward_pre_hook(sub, with_kwargs=True)
        with torch.no_grad():
            out = model(input_ids=ids).logits
        hk2.remove()
        return out
    with torch.no_grad():
        f = sae.encode(x)
    with torch.no_grad(), attach_sae(model, sae, at="transformer.h.1", mode="replace"):
        rep = model(input_ids=ids).logits
    torch.testing.assert_close(rep, run_with_input(sae.decode(f)), atol=1e-5, rtol=1e-5)
    drop = [0, 5, 7]
    with torch.no_grad(), attach_sae(model, sae, at="transformer.h.1") as h, h.ablate(drop):
        abl = model(input_ids=ids).logits
    m = torch.zeros(F, dtype=torch.bool)
    m[drop] = True
    torch.testing.assert_close(abl, run_with_input(x - (f * m) @ sae.decoder.weight.T), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("method", ["IntegratedGradients", "LRP"])
def test_library_methods_score_the_features(method):
    model = _tiny_gpt2()

    def data():
        for L in (7, 9):
            ids = _ids(L, seed=L)
            yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, 0
    with attach_sae(model, SAE(*_weights()), at="transformer.h.1") as h:
        imp = get_neuron_importance(model, data(), method=method, task_type="generation", layer_filter="prunable",
                                    n_steps=4)
        s = h.feature_scores(imp)
    assert s.shape == (F,) and (s > 0).any() and torch.isfinite(s).all()


def test_from_file_reads_saelens_layout(tmp_path):
    from safetensors.torch import save_file
    W_enc, b_enc, W_dec, b_dec = _weights()
    d = tmp_path / "blocks.1.hook_resid_pre"
    d.mkdir()
    save_file({"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec}, str(d / "sae_weights.safetensors"))
    json.dump({"apply_b_dec_to_input": False, "d_sae": F}, open(d / "cfg.json", "w"))
    sae = SAE.from_file(str(d / "sae_weights.safetensors"))
    x = torch.randn(3, D)
    torch.testing.assert_close(sae.encode(x), torch.relu(x @ W_enc + b_enc))      # b_dec not subtracted
    json.dump({"apply_b_dec_to_input": None}, open(d / "cfg.json", "w"))          # null = SAELens default (True)
    sae = SAE.from_file(str(d / "sae_weights.safetensors"))
    torch.testing.assert_close(sae.encode(x), torch.relu((x - b_dec) @ W_enc + b_enc))
    json.dump({"normalize_activations": "expected_average_only_in"}, open(d / "cfg.json", "w"))
    with pytest.raises(NotImplementedError):
        SAE.from_file(str(d / "sae_weights.safetensors"))


def test_quality_report_and_bad_arguments():
    model = _tiny_gpt2()
    sae = SAE(*_weights())
    model.train()
    q = sae_quality(model, sae, "transformer.h.1", [{"input_ids": _ids(8, s)} for s in range(2)])
    assert model.training                            # put back in the mode it was in
    model.eval()
    assert set(q) == {"variance_explained", "mean_l0", "active_fraction", "kl_replace"}
    assert 0 <= q["active_fraction"] <= 1 and q["kl_replace"] >= 0
    with pytest.raises(ValueError):
        with attach_sae(model, sae, at="transformer.h.1", where="middle"):
            pass
    wrong = SAE(torch.randn(16, F), torch.zeros(F), torch.randn(F, 16), torch.zeros(16))
    with pytest.raises(ValueError), attach_sae(model, wrong, at="transformer.h.1"):
        model(input_ids=_ids())


def test_quality_ignores_padding_positions():
    """Right-padding a batch (attention_mask 0) must not change any quality number."""
    model = _tiny_gpt2()
    sae = SAE(*_weights())
    ids = _ids(6)
    plain = sae_quality(model, sae, "transformer.h.1", [{"input_ids": ids}])
    padded_ids = torch.cat([ids, torch.zeros(1, 3, dtype=ids.dtype)], dim=1)
    mask = torch.tensor([[1] * 6 + [0] * 3])
    padded = sae_quality(model, sae, "transformer.h.1", [{"input_ids": padded_ids, "attention_mask": mask}])
    for k in plain:
        assert padded[k] == pytest.approx(plain[k], rel=1e-4, abs=1e-5), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU to have two devices")
def test_attach_sae_moves_the_sae_back():
    model = _tiny_gpt2().cuda()
    sae = SAE(*_weights())                                   # on the CPU
    with attach_sae(model, sae, at="transformer.h.1"):
        assert next(sae.parameters()).is_cuda
        model(input_ids=_ids().cuda())
    assert not next(sae.parameters()).is_cuda
    sae_quality(model, sae, "transformer.h.1", [{"input_ids": _ids()}])
    assert not next(sae.parameters()).is_cuda

# ------------------------------------------------------------------------------------------- release fixes
def _save_gemma_scope(path, threshold=0.05):
    """A Gemma Scope params.npz: W_enc, b_enc, W_dec, b_dec, threshold (no cfg.json)."""
    import numpy as np
    W_enc, b_enc, W_dec, b_dec = _weights()
    np.savez(path, W_enc=W_enc.numpy(), b_enc=b_enc.numpy(), W_dec=W_dec.numpy(), b_dec=b_dec.numpy(),
             threshold=np.full(F, threshold, dtype=np.float32))
    return W_enc, b_enc, W_dec, b_dec


def _x(n=5, seed=3):
    return torch.randn(n, D, generator=torch.Generator().manual_seed(seed))


def test_gemma_scope_file_is_encoded_without_subtracting_the_decoder_bias(tmp_path):
    """Gemma Scope encodes x @ W_enc + b_enc (then JumpReLU); it used to be loaded as (x - b_dec) @ W_enc + b_enc."""
    d = tmp_path / "layer_1" / "width_16k" / "average_l0_10"
    d.mkdir(parents=True)
    W_enc, b_enc, W_dec, b_dec = _save_gemma_scope(str(d / "params.npz"))
    sae = SAE.from_file(str(d / "params.npz"))
    assert sae.activation == "jumprelu" and sae.meta["layout"] == "gemma_scope"
    x = _x()
    pre = x @ W_enc + b_enc
    f = pre * (pre > 0.05)
    torch.testing.assert_close(sae.encode(x), f)
    torch.testing.assert_close(sae.decode(f), f @ W_dec + b_dec)
    # the caller can still ask for the subtraction
    pre2 = (x - b_dec) @ W_enc + b_enc
    torch.testing.assert_close(SAE.from_file(str(d / "params.npz"), subtract_b_dec=True).encode(x),
                               pre2 * (pre2 > 0.05))


def test_from_pretrained_reads_the_gemma_scope_layout(tmp_path, monkeypatch):
    """The Hub path (no cfg.json, a params.npz), checked with a fake download."""
    import huggingface_hub
    from huggingface_hub.utils import EntryNotFoundError
    W_enc, b_enc, _, _ = _save_gemma_scope(str(tmp_path / "params.npz"))

    def fake_download(repo_id, filename, revision=None):
        if filename.endswith("/params.npz"):
            return str(tmp_path / "params.npz")
        raise EntryNotFoundError.__new__(EntryNotFoundError)    # no cfg.json, no sae_weights.safetensors

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    sae = SAE.from_pretrained("google/gemma-scope-2b-pt-res", "layer_1/width_16k/average_l0_10")
    x = _x()
    pre = x @ W_enc + b_enc
    torch.testing.assert_close(sae.encode(x), pre * (pre > 0.05))
    assert sae.meta["repo_id"] == "google/gemma-scope-2b-pt-res"


@pytest.mark.parametrize("cfg", [{"architecture": "topk"}, {"architecture": "gated"},
                                 {"architecture": "standard", "activation_fn_str": "tanh-relu"}])
def test_unknown_sae_architectures_are_refused(tmp_path, cfg):
    from safetensors.torch import save_file
    W_enc, b_enc, W_dec, b_dec = _weights()
    path = str(tmp_path / "sae_weights.safetensors")
    save_file({"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec}, path)
    with pytest.raises(NotImplementedError):
        SAE.from_file(path, cfg=cfg)
    SAE.from_file(path, cfg={"architecture": "standard", "activation_fn_str": "relu"})    # still loads


def test_attach_sae_leaves_nothing_behind_when_attaching_fails():
    """add_module refuses a name with a dot; the hook must not stay on the model (it used to)."""
    model = _tiny_gpt2()
    block = model.get_submodule("transformer.h.1")
    ids = _ids()
    with torch.no_grad():
        before = model(input_ids=ids).logits
    with pytest.raises(KeyError):
        with attach_sae(model, SAE(*_weights()), at="transformer.h.1", name="bad.name", mode="replace"):
            pass
    assert len(block._forward_pre_hooks) == 0 and len(block._forward_hooks) == 0
    assert "bad.name" not in block._modules
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids=ids).logits, before)


def test_variance_explained_does_not_depend_on_the_batching():
    """One mean over all positions: 4 prompts in one batch or in 4 batches give the same numbers."""
    model = _tiny_gpt2()
    sae = SAE(*_weights())
    ids = torch.cat([_ids(6, s) for s in range(4)])
    one = sae_quality(model, sae, "transformer.h.1", [{"input_ids": ids}])
    four = sae_quality(model, sae, "transformer.h.1", [{"input_ids": ids[i:i + 1]} for i in range(4)])
    for k in ("variance_explained", "mean_l0", "active_fraction"):
        assert four[k] == pytest.approx(one[k], rel=1e-5, abs=1e-6), k
