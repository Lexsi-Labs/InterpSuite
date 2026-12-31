"""
Sparse autoencoders (SAEs): read one layer's activations as sparse, more interpretable "features".

An SAE rewrites a d_in-dimensional activation x as  f = act(x W_enc + b_enc)  (d_sae features, most of them 0) and
x_hat = f W_dec + b_dec. It is trained once per model and layer; this module only LOADS and USES SAEs
(e.g. the public GPT-2 small, Gemma Scope or Llama Scope SAEs), it does not train them.

Optional and detachable: nothing changes until you attach an SAE, and it is removed when the `with` block ends.

    from interpsuite.sae import SAE, attach_sae, sae_quality
    sae = SAE.from_pretrained("jbloom/GPT2-Small-SAEs-Reformatted", "blocks.6.hook_resid_pre",
                              center_input=True)   # needed for this SAE on Hugging Face GPT-2 (see center_input)
    print(sae_quality(model, sae, "transformer.h.6", batches))   # check the fit first: variance_explained near 1
    with attach_sae(model, sae, at="transformer.h.6", where="input") as h:
        imp = get_neuron_importance(model, data, method="LRP", task_type="generation")   # any method
        scores = h.feature_scores(imp)            # one score per SAE feature
        with h.ablate(scores.topk(20).indices):   # switch those features off
            ...

While attached (mode "observe", the default) the model computes exactly what it computed before, values AND
gradients: the SAE runs as a side branch on a detached copy of the activation, and its features receive the gradient
that the layer receives (feature attribution = f * dL/df = f * (dL/dx) W_dec^T). Every attribution method in the
library therefore scores the features like the neurons of one more Linear layer (the SAE encoder), with no change to
any method. Mode "replace" runs the model on the SAE's reconstruction instead (to measure what the SAE misses).
"""
import contextlib
import json
import os
from typing import Any, Dict, Iterable, Optional

import torch
import torch.nn as nn

from interpsuite.mechanistic._hooks import keeps_training_mode

ACTIVATIONS = ("relu", "jumprelu")


class SAE(nn.Module):
    """A sparse autoencoder over d_in-dimensional activations with d_sae features (weights are frozen)."""

    def __init__(self, W_enc: torch.Tensor, b_enc: torch.Tensor, W_dec: torch.Tensor, b_dec: torch.Tensor, *,
                 activation: str = "relu", threshold: Optional[torch.Tensor] = None, subtract_b_dec: bool = True,
                 center_input: bool = False, meta: Optional[Dict[str, Any]] = None):
        """
        W_enc (d_in, d_sae), b_enc (d_sae,), W_dec (d_sae, d_in), b_dec (d_in,).
        activation: "relu" or "jumprelu" (needs `threshold`, shape (d_sae,): a feature is on only above it).
        subtract_b_dec: encode (x - b_dec) instead of x (SAELens' apply_b_dec_to_input; True for most SAEs).
        center_input: subtract each activation's mean over d_in before encoding. Needed when the SAE was trained on
            TransformerLens activations with center_writing_weights=True (TransformerLens' default for GPT-2), applied
            to a Hugging Face model: there the residual stream carries an extra per-token mean, which the model's
            LayerNorms remove anyway. Check with sae_quality(); the reconstruction is compared with the centred x.
        """
        super().__init__()
        W_enc, W_dec = torch.as_tensor(W_enc).float(), torch.as_tensor(W_dec).float()
        b_enc, b_dec = torch.as_tensor(b_enc).float(), torch.as_tensor(b_dec).float()
        d_in, d_sae = W_enc.shape
        if W_dec.shape != (d_sae, d_in) or b_enc.shape != (d_sae,) or b_dec.shape != (d_in,):
            raise ValueError(f"SAE shapes do not fit: W_enc {tuple(W_enc.shape)}, b_enc {tuple(b_enc.shape)}, "
                             f"W_dec {tuple(W_dec.shape)}, b_dec {tuple(b_dec.shape)}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"SAE activation must be one of {ACTIVATIONS}; got {activation!r}")
        if activation == "jumprelu" and threshold is None:
            raise ValueError("activation='jumprelu' needs a threshold tensor of shape (d_sae,)")
        # encoder output = the features' pre-activation; with b_dec folded in, (x - b_dec) W_enc + b_enc
        self.encoder = nn.Linear(d_in, d_sae)
        self.decoder = nn.Linear(d_sae, d_in)
        with torch.no_grad():
            self.encoder.weight.copy_(W_enc.T)
            self.encoder.bias.copy_(b_enc - (b_dec @ W_enc if subtract_b_dec else 0.0))
            self.decoder.weight.copy_(W_dec.T)
            self.decoder.bias.copy_(b_dec)
        self.register_buffer("threshold", None if threshold is None else torch.as_tensor(threshold).float())
        self.activation = activation
        self.center_input = bool(center_input)
        self.meta = dict(meta or {})
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def d_in(self) -> int:
        return self.encoder.in_features

    @property
    def d_sae(self) -> int:
        return self.encoder.out_features

    def _act(self, pre: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return torch.relu(pre)
        return pre * (pre > self.threshold.to(pre.dtype))

    def prepare(self, x: torch.Tensor) -> torch.Tensor:
        """The activation as the SAE sees it (centred over d_in if center_input)."""
        x = x.to(self.encoder.weight.dtype)
        return x - x.mean(-1, keepdim=True) if self.center_input else x

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._act(self.encoder(self.prepare(x)))

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return self.decoder(f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    # ------------------------------------------------------------------------------------------ loading
    @classmethod
    def from_tensors(cls, W_enc, b_enc, W_dec, b_dec, **kwargs) -> "SAE":
        return cls(W_enc, b_enc, W_dec, b_dec, **kwargs)

    @classmethod
    def from_file(cls, path: str, cfg: Optional[Dict[str, Any]] = None, **kwargs) -> "SAE":
        """
        Load weights from .safetensors, .pt/.pth or .npz with keys W_enc, b_enc, W_dec, b_dec (and threshold for
        JumpReLU). A SAELens cfg.json next to the file (or `cfg`) is read for apply_b_dec_to_input, architecture and
        activation normalisation (normalised SAEs, and architectures other than standard ReLU and JumpReLU, are
        refused rather than silently misused). A file named params.npz with no cfg is read as Gemma Scope, which
        does not subtract the decoder bias before encoding; pass subtract_b_dec=... to override.
        """
        if cfg is None:
            cfg_path = os.path.join(os.path.dirname(path), "cfg.json")
            cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            t = load_file(path)
        elif path.endswith(".npz"):
            import numpy as np
            t = {k: torch.from_numpy(v) for k, v in np.load(path).items()}
        else:
            t = torch.load(path, map_location="cpu", weights_only=True)
        missing = [k for k in ("W_enc", "b_enc", "W_dec", "b_dec") if k not in t]
        if missing:
            raise ValueError(f"SAE file {path} lacks {missing}; found {sorted(t)}")
        norm = cfg.get("normalize_activations", "none")
        if norm not in (None, "none", False):
            raise NotImplementedError(f"SAE expects normalised activations ({norm!r}); not supported yet")
        # Gemma Scope ships <sae_id>/params.npz with no cfg.json and encodes x @ W_enc + b_enc: the decoder bias is
        # NOT subtracted first (unlike SAELens' default apply_b_dec_to_input=True).
        gemma_scope = os.path.basename(path) == "params.npz" and not cfg
        arch = cfg.get("architecture", "jumprelu" if "threshold" in t else "standard")
        if arch not in ("standard", "jumprelu"):
            raise NotImplementedError(f"SAE architecture {arch!r} is not supported: only 'standard' (ReLU) and "
                                      "'jumprelu' are. Loading it as a ReLU SAE would give wrong features.")
        act_fn = cfg.get("activation_fn_str", cfg.get("activation_fn"))
        if arch == "standard" and isinstance(act_fn, str) and act_fn != "relu":
            raise NotImplementedError(f"SAE activation {act_fn!r} is not supported for a 'standard' SAE: only "
                                      "'relu' is.")
        b_dec_in = cfg.get("apply_b_dec_to_input")
        if b_dec_in is not None:
            subtract_b_dec = bool(b_dec_in)
        else:
            subtract_b_dec = not gemma_scope                     # missing or null: SAELens default, except Gemma Scope
        kw = {"activation": "jumprelu" if arch == "jumprelu" else "relu",
              "threshold": t.get("threshold"),
              "subtract_b_dec": subtract_b_dec,
              "meta": {"source": path, "cfg": cfg, "layout": "gemma_scope" if gemma_scope else
                       ("saelens" if cfg else "plain")}}
        kw.update(kwargs)
        return cls(t["W_enc"], t["b_enc"], t["W_dec"], t["b_dec"], **kw)

    @classmethod
    def from_pretrained(cls, repo_id: str, sae_id: str, revision: Optional[str] = None, **kwargs) -> "SAE":
        """
        Download a published SAE from the Hugging Face Hub. Supported layouts: SAELens
        (<sae_id>/cfg.json + <sae_id>/sae_weights.safetensors, e.g. jbloom/GPT2-Small-SAEs-Reformatted) and
        Gemma Scope (<sae_id>/params.npz, JumpReLU).
        """
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        cfg = {}
        try:
            cfg = json.load(open(hf_hub_download(repo_id, f"{sae_id}/cfg.json", revision=revision)))
        except EntryNotFoundError:
            pass
        for name in ("sae_weights.safetensors", "params.npz"):
            try:
                path = hf_hub_download(repo_id, f"{sae_id}/{name}", revision=revision)
            except EntryNotFoundError:
                continue
            sae = cls.from_file(path, cfg=cfg, **kwargs)
            sae.meta.update({"repo_id": repo_id, "sae_id": sae_id})
            return sae
        raise FileNotFoundError(f"No sae_weights.safetensors or params.npz under {repo_id}/{sae_id}")


# ---------------------------------------------------------------------------------------------- attaching
class SAEHandle:
    """What attach_sae() yields: the attached SAE, its layer name, ablation and score lookup."""

    MODES = ("observe", "replace")

    def __init__(self, model: nn.Module, sae: SAE, at: str, where: str, name: str, mode: str):
        self.model, self.sae, self.at, self.where, self.name = model, sae, at, where, name
        self.mode = mode
        self._ablate: Optional[torch.Tensor] = None
        self.last_features: Optional[torch.Tensor] = None

    @property
    def feature_layer(self) -> str:
        """Module name of the SAE encoder: its output units are the features."""
        return f"{self.at}.{self.name}.encoder"

    def feature_scores(self, scores: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Pick the feature scores out of a {layer: scores} dict (layer names may carry a wrapper prefix)."""
        hits = [k for k in scores if k == self.feature_layer or k.endswith("." + self.feature_layer)]
        if len(hits) != 1:
            raise KeyError(f"expected one entry for {self.feature_layer!r}; found {hits}")
        return scores[hits[0]]

    @contextlib.contextmanager
    def ablate(self, features: Iterable[int]):
        """Switch the given features off (their decoder contribution is removed from the activation)."""
        mask = torch.zeros(self.sae.d_sae, dtype=torch.bool)
        idx = torch.as_tensor(list(features) if not isinstance(features, torch.Tensor) else features, dtype=torch.long)
        mask[idx.flatten()] = True
        self._ablate = mask
        try:
            yield self
        finally:
            self._ablate = None

    def _apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.sae.d_in:
            raise ValueError(f"SAE expects activations of width {self.sae.d_in}; {self.at} ({self.where}) has "
                             f"{x.shape[-1]}")
        sae = self.sae
        if self.mode == "replace":
            f = sae.encode(x)
            self.last_features = f.detach()
            recon = sae.decode(f)
            if sae.center_input:                                  # put back the mean the SAE never saw
                recon = recon + x.to(recon.dtype).mean(-1, keepdim=True)
            return self._ablated(recon, f).to(x.dtype)
        # observe: side branch on a fresh leaf copy, so the main path (values and gradients) is untouched
        side = x.detach().to(sae.encoder.weight.dtype).requires_grad_(torch.is_grad_enabled())
        f = sae.encode(side)
        self.last_features = f.detach()
        recon = sae.decode(f)
        out = x + (recon - recon.detach()).to(x.dtype)        # value: exactly x; gradient reaches the features
        return self._ablated(out, f)

    def _ablated(self, out: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        if self._ablate is None:
            return out
        m = self._ablate.to(f.device)
        removed = (f * m).to(self.sae.decoder.weight.dtype) @ self.sae.decoder.weight.T
        return out - removed.to(out.dtype)


@contextlib.contextmanager
def attach_sae(model: nn.Module, sae: SAE, at: str, where: str = "input", name: str = "sae",
               mode: str = "observe"):
    """
    Attach `sae` to the input (where="input") or output (where="output") of the submodule `at`
    (e.g. "transformer.h.6" with where="input" = GPT-2's blocks.6.hook_resid_pre). The SAE is registered as
    `<at>.<name>` (its features are `<at>.<name>.encoder`) and removed, with its hook, when the block ends.
    mode: "observe" (default; the model is unchanged) or "replace" (the model runs on the SAE's reconstruction).
    If the SAE is on another device than the model, it is moved to the model's device for the block and moved
    back when the block ends.
    """
    if where not in ("input", "output"):
        raise ValueError(f"where must be 'input' or 'output'; got {where!r}")
    if mode not in SAEHandle.MODES:
        raise ValueError(f"mode must be one of {SAEHandle.MODES}; got {mode!r}")
    target = model.get_submodule(at)
    if name in target._modules:
        raise ValueError(f"{at} already has a submodule called {name!r}")
    p = next(model.parameters(), None)
    sae_p = next(sae.parameters(), None)
    original_device = sae_p.device if sae_p is not None else None
    moved = p is not None and original_device is not None and original_device != p.device
    if moved:
        sae.to(p.device)
    handle = SAEHandle(model, sae, at, where, name, mode)

    def pre_hook(module, args, kwargs):
        if args:
            return (handle._apply(args[0]),) + tuple(args[1:]), kwargs
        key = "hidden_states" if "hidden_states" in kwargs else next(
            k for k, v in kwargs.items() if isinstance(v, torch.Tensor))
        kwargs = dict(kwargs)
        kwargs[key] = handle._apply(kwargs[key])
        return args, kwargs

    def post_hook(module, args, output):
        if isinstance(output, tuple):
            return (handle._apply(output[0]),) + tuple(output[1:])
        if hasattr(output, "last_hidden_state"):
            output.last_hidden_state = handle._apply(output.last_hidden_state)
            return output
        return handle._apply(output)

    # Register the module first and the hook second, both inside the try: if either step fails (e.g. a name with a
    # "." in it, which add_module rejects), the finally block undoes whatever was done, so the user's model is left
    # exactly as it was.
    hook, added = None, False
    try:
        target.add_module(name, sae)
        added = True
        hook = (target.register_forward_pre_hook(pre_hook, with_kwargs=True) if where == "input"
                else target.register_forward_hook(post_hook))
        yield handle
    finally:
        if hook is not None:
            hook.remove()
        if added:
            del target._modules[name]
        if moved:
            sae.to(original_device)


# ---------------------------------------------------------------------------------------------- quality
@keeps_training_mode
@torch.no_grad()
def sae_quality(model: nn.Module, sae: SAE, at: str, inputs: Iterable[Dict[str, torch.Tensor]],
                where: str = "input") -> Dict[str, float]:
    """
    How well does the SAE describe the layer on these inputs?
      variance_explained  1 - ||x - x_hat||^2 / ||x - mean(x)||^2 over all positions
      mean_l0             average number of active features per position
      active_fraction     share of features active at least once
      kl_replace          mean KL(original || model run on the reconstruction) of the next-token / class
                          distribution: how much the model's output changes when the layer is replaced
    Padding positions (attention_mask 0) are left out of every number. The SAE is moved to the model's device
    while this runs and moved back afterwards.
    """
    dev = next(model.parameters()).device
    sae_p = next(sae.parameters(), None)
    original_device = sae_p.device if sae_p is not None else None
    if original_device is not None and original_device != dev:
        sae.to(dev)
    try:
        return _sae_quality(model, sae, at, inputs, where, dev)
    finally:
        if original_device is not None and original_device != dev:
            sae.to(original_device)


def _sae_quality(model, sae, at, inputs, where, dev) -> Dict[str, float]:
    # variance explained uses ONE mean over all positions of all batches, so the number does not depend on how the
    # inputs were split into batches: sst = sum ||x||^2 - ||sum x||^2 / n, accumulated in float64.
    sse = l0 = n_pos = 0.0
    sum_sq = 0.0
    sum_x = torch.zeros(sae.d_in, dtype=torch.float64)
    ever = torch.zeros(sae.d_sae, dtype=torch.bool)
    kls = []
    model.eval()
    for batch in inputs:
        batch = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with attach_sae(model, sae, at, where=where, mode="observe") as h:
            out0 = model(**batch)
            f = h.last_features
        with attach_sae(model, sae, at, where=where, mode="replace"):
            out1 = model(**batch)
        x = sae.prepare(_layer_activation(model, at, where, batch))       # as the SAE sees it (centred if set)
        mask = batch.get("attention_mask") if isinstance(batch, dict) else None
        keep = None
        if isinstance(mask, torch.Tensor) and x.dim() == 3 and tuple(mask.shape) == tuple(x.shape[:2]):
            keep = mask.reshape(-1).bool()                                  # real tokens only, no padding
        f = f.reshape(-1, sae.d_sae).float()
        x = x.reshape(-1, sae.d_in).float()
        if keep is not None:
            f, x = f[keep], x[keep]
        x_hat = sae.decode(f.to(sae.decoder.weight.dtype)).float()
        sse += float(((x - x_hat) ** 2).sum())
        x64 = x.double()
        sum_sq += float((x64 ** 2).sum())
        sum_x += x64.sum(0).cpu()
        l0 += float((f > 0).sum())
        n_pos += f.shape[0]
        ever |= (f > 0).any(0).cpu()
        lg0 = out0.logits if hasattr(out0, "logits") else out0
        lg1 = out1.logits if hasattr(out1, "logits") else out1
        p0 = torch.log_softmax(lg0.float(), -1)
        p1 = torch.log_softmax(lg1.float(), -1)
        kl = (p0.exp() * (p0 - p1)).sum(-1)                               # [B, T] or [B]
        if isinstance(mask, torch.Tensor) and tuple(kl.shape) == tuple(mask.shape):
            kl = kl[mask.bool()]
        kls.append(float(kl.mean()))
    sst = sum_sq - float((sum_x ** 2).sum()) / max(n_pos, 1)
    return {"variance_explained": 1.0 - sse / max(sst, 1e-12), "mean_l0": l0 / max(n_pos, 1),
            "active_fraction": float(ever.float().mean()), "kl_replace": sum(kls) / max(len(kls), 1)}


def _layer_activation(model, at, where, batch):
    target = model.get_submodule(at)
    store = {}
    if where == "input":
        def hook(m, args, kwargs):
            store["x"] = args[0] if args else kwargs.get("hidden_states", next(
                v for v in kwargs.values() if isinstance(v, torch.Tensor)))
        h = target.register_forward_pre_hook(hook, with_kwargs=True)
    else:
        def hook(m, args, out):
            store["x"] = out[0] if isinstance(out, tuple) else out
        h = target.register_forward_hook(hook)
    try:
        model(**batch)
    finally:
        h.remove()
    return store["x"]
