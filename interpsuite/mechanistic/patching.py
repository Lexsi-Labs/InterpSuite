"""
Activation patching: which layer, at which token, carries the information that changes the model's answer?

Two runs that differ in one detail:
    clean      "When John and Mary went to the store, John gave a drink to"  -> " Mary"
    corrupted  "When John and Mary went to the store, Mary gave a drink to"  -> " John"
Activation patching runs the corrupted prompt, but copies ONE layer's activation at ONE token from the clean run.
If the answer swings back to " Mary", that layer at that token carries the deciding information.

    score = (metric(patched) - metric(corrupted)) / (metric(clean) - metric(corrupted))
    1 = this spot alone restores the clean answer, 0 = no effect (direction="denoise", the default).
With direction="noise" the clean run gets the corrupted activation instead, and the score is the share of the
clean answer that is destroyed.

    from interpsuite.mechanistic import activation_patching, logit_difference
    metric = logit_difference(tok.encode(" Mary")[0], tok.encode(" John")[0])
    res = activation_patching(model, clean, corrupted, metric, tokenizer=tok)    # every block x every token
    print(res.table())
"""
import contextlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from interpsuite.mechanistic._hooks import (edit_activation, keeps_training_mode, logits_of, model_device,
                                            resolve_layers, short, to_device, token_strings)

Metric = Callable[[Any], torch.Tensor]


# ---------------------------------------------------------------------------------------------- metrics
def logit_difference(good: Union[int, Sequence[int], torch.Tensor], bad: Union[int, Sequence[int], torch.Tensor],
                     position: int = -1) -> Metric:
    """
    Metric: logit[good] - logit[bad] at `position` (default: the last token), averaged over the batch.
    good / bad may be one token id, or one id per example (e.g. a batch of name-swap prompts). In a batch, `position`
    must be a real token in every prompt: use prompts with the same number of tokens or pad on the left
    (activation_patching stops with an error if it would read padding).
    """
    def metric(outputs):
        lg = logits_of(outputs)
        if lg.dim() == 3:
            lg = lg[:, position, :]
        g = torch.as_tensor(good, device=lg.device).long().reshape(-1, 1).expand(lg.shape[0], 1)
        b = torch.as_tensor(bad, device=lg.device).long().reshape(-1, 1).expand(lg.shape[0], 1)
        return (lg.gather(1, g) - lg.gather(1, b)).float().mean()
    metric.__name__ = "logit_difference"
    metric.read_position = position              # lets activation_patching check that this is not padding
    return metric


def target_metric(target_spec) -> Metric:
    """
    Use any library TargetSpec (e.g. LogProbTarget, RefusalMarginTarget) as a metric, averaged over the batch.

    Targets that pick the top token themselves (MaxLogitTarget, LogProbTarget without token_id, GenerationTarget)
    are refused: they would pick it again in every run (clean, corrupted and each patched run), so the runs would
    be scored on different words. Name the token instead, e.g. LogProbTarget(token_id=...), or use
    logit_difference.
    """
    from interpsuite.core.target import GenerationTarget, LogProbTarget, MaxLogitTarget
    if isinstance(target_spec, (MaxLogitTarget, GenerationTarget)) or (
            isinstance(target_spec, LogProbTarget) and target_spec.token_id is None):
        raise ValueError(
            f"{type(target_spec).__name__} picks the top token anew in every run (clean, corrupted and each "
            "patched run), so they would be scored on different words. Name the token: "
            "LogProbTarget(token_id=tok.encode(' Mary')[0]), LogitTarget(class_idx=...) for a classifier, or "
            "logit_difference(...).")

    def metric(outputs):
        n = logits_of(outputs).shape[0]
        return torch.stack([target_spec.compute_scalar(outputs, {"batch_idx": b}).float() for b in range(n)]).mean()
    metric.__name__ = type(target_spec).__name__
    pos = getattr(target_spec, "position", -1)  # LogProbTarget has one; the others read the last token
    metric.read_position = pos if isinstance(pos, int) else -1
    return metric


def _as_metric(metric) -> Metric:
    if hasattr(metric, "compute_scalar"):
        return target_metric(metric)
    if not callable(metric):
        raise TypeError("metric must be a callable outputs -> scalar tensor, or a TargetSpec")
    return metric


def _check_padding(metric, outputs, inputs, which: str) -> None:
    """A metric that reads one token position of a language model's output must not read a padding token there."""
    pos = getattr(metric, "read_position", None)
    mask = inputs.get("attention_mask") if isinstance(inputs, dict) else None
    if pos is None or mask is None or logits_of(outputs).dim() != 3:
        return                                   # custom metric, no mask, or a classifier (no token position)
    padded = (mask[:, pos] == 0).nonzero().flatten().tolist()
    if padded:
        raise ValueError(
            f"the metric reads token position {pos}, but in the {which} input that position is padding for "
            f"prompt(s) {padded} of the batch, so they would be scored on a filler token. Use prompts with the same "
            "number of tokens, or pad on the left (tokenizer.padding_side = 'left').")


def _scalar(v) -> torch.Tensor:
    v = torch.as_tensor(v)
    if v.numel() != 1:
        raise ValueError(f"the metric must return one number; it returned shape {tuple(v.shape)} "
                         "(average over the batch inside the metric)")
    return v.reshape(()).float()


# ---------------------------------------------------------------------------------------------- result
@dataclass
class PatchingResult:
    """
    scores[i, j]: normalised effect of patching layer i at position j (1 = restores / destroys the whole difference).
    positions is None when every position was patched at once (positions="all"; scores has one column).
    """
    scores: torch.Tensor
    layers: List[str]
    positions: Optional[List[int]]
    tokens: Optional[List[str]]
    clean_metric: float
    corrupted_metric: float
    direction: str
    method: str
    where: str
    raw: torch.Tensor = field(repr=False, default=None)   # un-normalised change in the metric

    def top(self, k: int = 10) -> List[Dict[str, Any]]:
        """The k spots with the largest |score|."""
        flat = self.scores.flatten()
        idx = torch.topk(flat.abs(), min(k, flat.numel())).indices
        out = []
        for i in idx.tolist():
            li, pj = divmod(i, self.scores.shape[1])
            pos = None if self.positions is None else self.positions[pj]
            out.append({"layer": self.layers[li], "position": pos,
                        "token": None if (pos is None or self.tokens is None) else self.tokens[pj],
                        "score": float(self.scores[li, pj])})
        return out

    def table(self, decimals: int = 2, max_layer_chars: int = 20) -> str:
        """Markdown table: one row per layer, one column per patched position."""
        if self.positions is None:
            head = ["layer", "all positions"]
        else:
            head = ["layer"] + [f"{p}:{short(t)}" if self.tokens else str(p)
                                for p, t in zip(self.positions, self.tokens or [None] * len(self.positions))]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for name, row in zip(self.layers, self.scores.tolist()):
            lines.append("| " + " | ".join([name[-max_layer_chars:]] + [f"{v:.{decimals}f}" for v in row]) + " |")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {"scores": self.scores.tolist(), "layers": self.layers, "positions": self.positions,
                "tokens": self.tokens, "clean_metric": self.clean_metric, "corrupted_metric": self.corrupted_metric,
                "direction": self.direction, "method": self.method, "where": self.where}

    def __repr__(self):
        return (f"PatchingResult({self.method}, {self.direction}, {len(self.layers)} layers x "
                f"{'all' if self.positions is None else len(self.positions)} positions, "
                f"clean {self.clean_metric:.3f}, corrupted {self.corrupted_metric:.3f})")


# ---------------------------------------------------------------------------------------------- shared setup
def _setup(model, clean, corrupted, metric, layers, positions, direction, where):
    if direction not in ("denoise", "noise"):
        raise ValueError(f"direction must be 'denoise' or 'noise'; got {direction!r}")
    dev = model_device(model)
    clean, corrupted = to_device(clean, dev), to_device(corrupted, dev)
    names = resolve_layers(model, layers)
    metric = _as_metric(metric)
    n_tok = clean["input_ids"].shape[1] if "input_ids" in clean else None
    if positions == "all":
        return dev, clean, corrupted, names, metric, None
    # Per-token patching (positions="each" or a list): position p must mean the same slot in both runs.
    has_tokens = "input_ids" in clean and "input_ids" in corrupted
    if positions == "each" and not has_tokens:
        raise ValueError("positions='each' needs token inputs (input_ids); use positions='all' for other inputs")
    if has_tokens:
        if clean["input_ids"].shape != corrupted["input_ids"].shape:
            raise ValueError(f"clean and corrupted inputs must have the same shape for per-token patching; got "
                             f"{tuple(clean['input_ids'].shape)} vs {tuple(corrupted['input_ids'].shape)}. "
                             "Choose prompts with the same number of tokens, or use positions='all'.")
        ones = torch.ones_like(clean["input_ids"])
        m_clean = clean.get("attention_mask", ones)                 # no mask = every token is real
        m_corr = corrupted.get("attention_mask", ones)
        if m_clean.shape != m_corr.shape or not torch.equal(m_clean.bool(), m_corr.bool()):
            raise ValueError("clean and corrupted inputs have different attention masks (padding), so a position "
                             "does not point at the same slot in both runs. Pad them the same way, or use "
                             "positions='all'.")
    if positions == "each":
        return dev, clean, corrupted, names, metric, list(range(n_tok))
    pos_list = []
    for p in positions:
        p = int(p)
        if has_tokens:
            if not -n_tok <= p < n_tok:
                raise ValueError(f"position {p} is out of range for inputs of {n_tok} tokens "
                                 f"(allowed: {-n_tok} to {n_tok - 1})")
            p %= n_tok
        pos_list.append(p)
    return dev, clean, corrupted, names, metric, pos_list


def _cache(model, inputs, names, where):
    """Run once; return (outputs, {layer: activation})."""
    acts = {}
    with contextlib.ExitStack() as st:
        for n in names:
            st.enter_context(edit_activation(model, n, where, lambda x, n=n: acts.__setitem__(n, x.detach())))
        out = model(**inputs)
    missing = [n for n in names if n not in acts]
    if missing:
        raise RuntimeError(f"these modules did not run in the forward pass: {missing}")
    return out, acts


def _check_positions(name, act, n_tok):
    if act.dim() < 2 or act.shape[1] != n_tok:
        raise ValueError(f"per-position patching needs activations shaped [batch, tokens, ...]; {name} gives "
                         f"{tuple(act.shape)} for {n_tok} tokens. Use positions='all' for this module.")


def _tokens(tokenizer, inputs, pos_list):
    if pos_list is None or "input_ids" not in inputs:
        return None
    ids = inputs["input_ids"][0].tolist()
    return token_strings(tokenizer, [ids[p] for p in pos_list])


# ---------------------------------------------------------------------------------------------- activation patching
@keeps_training_mode
@torch.no_grad()
def activation_patching(model: nn.Module, clean: Any, corrupted: Any, metric, layers=None, where: str = "output",
                        positions: Union[str, Sequence[int]] = "each", direction: str = "denoise",
                        tokenizer=None) -> PatchingResult:
    """
    Patch one layer (and one token, if positions="each") at a time and measure the metric.

    clean, corrupted: tokenizer outputs (dicts) or input_ids tensors; same number of tokens for per-token patching.
    metric: callable(model_outputs) -> scalar tensor (e.g. logit_difference(...)), or a library TargetSpec.
    layers: None = every transformer block; or module names, e.g. ["transformer.h.3.attn", "transformer.h.3.mlp"].
    where: patch each module's "output" (default; for blocks, the residual stream after the block) or "input".
    positions: "each" (every token separately), "all" (all tokens at once; also works for images), or a list.
    direction: "denoise" (clean activation into the corrupted run; default) or "noise" (the reverse).
    Batches: the metric's token position must be a real token in every prompt (same length, or padded on the
    left); otherwise this stops with an error instead of scoring padding. The model's train/eval mode is restored.
    Cost: one forward pass per layer x position.
    """
    model.eval()
    dev, clean, corrupted, names, metric, pos_list = _setup(model, clean, corrupted, metric, layers, positions,
                                                            direction, where)
    out_c, acts_c = _cache(model, clean, names, where)
    out_x, acts_x = _cache(model, corrupted, names, where)
    _check_padding(metric, out_c, clean, "clean")
    _check_padding(metric, out_x, corrupted, "corrupted")
    m_clean, m_corr = float(_scalar(metric(out_c))), float(_scalar(metric(out_x)))
    denom = m_clean - m_corr
    if abs(denom) < 1e-6:
        raise ValueError(f"the metric is the same on the clean and corrupted inputs ({m_clean:.6g}); there is no "
                         "difference to explain. Choose a corrupted input that changes the answer.")
    src, base_inputs = (acts_c, corrupted) if direction == "denoise" else (acts_x, clean)
    base_metric = m_corr if direction == "denoise" else m_clean
    n_tok = clean["input_ids"].shape[1] if "input_ids" in clean else None
    cols = pos_list if pos_list is not None else [None]
    raw = torch.zeros(len(names), len(cols))
    for i, n in enumerate(names):
        if acts_c[n].shape != acts_x[n].shape:
            raise ValueError(f"{n}: clean and corrupted activations differ in shape "
                             f"({tuple(acts_c[n].shape)} vs {tuple(acts_x[n].shape)})")
        if pos_list is not None:
            _check_positions(n, acts_c[n], n_tok)
        for j, p in enumerate(cols):
            def patch(x, n=n, p=p):
                s = src[n].to(x.dtype)
                if p is None:
                    return s.clone()
                x = x.clone()
                x[:, p] = s[:, p]
                return x
            with edit_activation(model, n, where, patch):
                raw[i, j] = float(_scalar(metric(model(**base_inputs)))) - base_metric
    scores = raw / denom if direction == "denoise" else -raw / denom
    return PatchingResult(scores=scores, layers=names, positions=pos_list,
                          tokens=_tokens(tokenizer, clean, pos_list), clean_metric=m_clean, corrupted_metric=m_corr,
                          direction=direction, method="activation", where=where, raw=raw)
