"""
Logit lens: what would the model answer if it stopped after layer i?

Each block's output (the residual stream) is pushed through the model's own final norm and unembedding, exactly as
the last block's output is. For "The Eiffel Tower is in the city of", GPT-2 small might show " Paris" appearing as the
top guess only in the last few layers, with generic words (" the", " London") before.

    from interpsuite.mechanistic import logit_lens
    res = logit_lens(model, tok("The Eiffel Tower is in the city of", return_tensors="pt"), tokenizer=tok,
                     target=" Paris")
    print(res.table())

The result also reports final_check: the largest gap between the lens at the last block and the model's real
logits. It should be ~0; if not, the final norm or unembedding was not found correctly (pass them explicitly).
Known limit: in early layers the plain logit lens is often unreadable (the "tuned lens" fixes that with a trained
per-layer map; not included here).
"""
import contextlib
import warnings
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from interpsuite.mechanistic._hooks import (edit_activation, find_blocks, find_final_norm, keeps_training_mode,
                                            logits_of, model_device,
                                            resolve_layers, short, to_device, token_strings)


@dataclass
class LensResult:
    """
    Arrays are [layer, position, ...]. layers[0] is "embeddings" when include_embeddings (the input to block 0).
    target_rank: 1 = the target is the layer's top guess. kl_to_final: KL(model's real output || layer's guess),
    in nats; 0 = the layer already predicts what the model finally predicts.
    """
    layers: List[str]
    positions: List[int]
    input_tokens: Optional[List[str]]
    top_ids: torch.Tensor
    top_probs: torch.Tensor
    top_tokens: Optional[List[List[List[str]]]]
    target_id: Optional[int]
    target_prob: Optional[torch.Tensor]
    target_rank: Optional[torch.Tensor]
    kl_to_final: torch.Tensor
    final_check: Optional[float]

    def table(self, position: int = -1, k: int = 3, decimals: int = 3) -> str:
        """Markdown table for one position (index into `positions`; default the last one)."""
        j = position % len(self.positions)
        head = ["layer", "top guess (prob)", f"top {k}"]
        if self.target_id is not None:
            head += ["target prob", "target rank"]
        head.append("KL to final")
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for i, name in enumerate(self.layers):
            toks = (self.top_tokens[i][j] if self.top_tokens else [str(int(t)) for t in self.top_ids[i, j]])
            row = [name, f"{short(toks[0], 16)!r} ({float(self.top_probs[i, j, 0]):.{decimals}f})",
                   ", ".join(repr(short(t, 12)) for t in toks[:k])]
            if self.target_id is not None:
                row += [f"{float(self.target_prob[i, j]):.{decimals}f}", str(int(self.target_rank[i, j]))]
            row.append(f"{float(self.kl_to_final[i, j]):.2f}")
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    def first_layer_where_top(self, position: int = -1) -> Optional[str]:
        """The first layer at which the target is the top guess (and stays top from then on), or None."""
        if self.target_rank is None:
            raise ValueError("no target was given")
        ranks = self.target_rank[:, position % len(self.positions)].tolist()
        for i in range(len(ranks)):
            if all(r == 1 for r in ranks[i:]):
                return self.layers[i]
        return None


def _target_id(target, tokenizer) -> Optional[int]:
    if target is None or isinstance(target, int):
        return target
    if tokenizer is None:
        raise ValueError("a text target needs the tokenizer")
    ids = tokenizer.encode(target, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"target {target!r} is {len(ids)} tokens ({ids}); give a single token (often with a "
                         "leading space, e.g. ' Paris') or its id")
    return ids[0]


@keeps_training_mode
@torch.no_grad()
def logit_lens(model: nn.Module, inputs: Any, layers=None, position: Union[int, str, Sequence[int]] = -1,
               top_k: int = 5, target: Union[None, int, str] = None, tokenizer=None, final_norm="auto",
               unembed="auto", include_embeddings: bool = True, batch_index: int = 0) -> LensResult:
    """
    inputs: a tokenizer output (dict) or input_ids tensor; one example is read (batch_index).
    layers: None = every transformer block (their outputs); or module names whose output has the model width.
    position: a token index (default -1, the last), a list of indices, or "all". Negative indices count from the
        last real token: with right padding (attention_mask 0 at the end), -1 is the last non-padding token, not
        a padding token.
    target: a token (id or single-token string) to follow through the layers: probability and rank per layer.
    final_norm / unembed: "auto" = the model's own (final LayerNorm/RMSNorm, get_output_embeddings()); None skips
        the norm; or pass the module to use.
    include_embeddings: also read the input to the first block (the token embeddings) as layer "embeddings".
    """
    model.eval()
    dev = model_device(model)
    inputs = to_device(inputs, dev)
    default_layers = layers is None or layers == "blocks"
    names = resolve_layers(model, layers)
    norm = find_final_norm(model) if isinstance(final_norm, str) and final_norm == "auto" else final_norm
    if isinstance(final_norm, str) and final_norm == "auto" and norm is None:
        warnings.warn("logit_lens: no final norm found; the unembedding is applied to the raw residual stream. "
                      "Pass final_norm=<module> (or None to silence this).")
    W = model.get_output_embeddings() if isinstance(unembed, str) and unembed == "auto" else unembed
    if W is None:
        raise ValueError("the model has no output embedding (get_output_embeddings() is None); pass unembed=")
    tid = _target_id(target, tokenizer)
    cap = getattr(getattr(model, "config", None), "final_logit_softcapping", None)

    acts = {}
    with contextlib.ExitStack() as st:
        if include_embeddings:
            st.enter_context(edit_activation(model, names[0] if default_layers else find_blocks(model)[0], "input",
                                             lambda x: acts.__setitem__("embeddings", x.detach())))
        for n in names:
            st.enter_context(edit_activation(model, n, "output", lambda x, n=n: acts.__setitem__(n, x.detach())))
        out = model(**inputs)
    final = logits_of(out)[batch_index].float()                          # [T, V]
    T = final.shape[0]
    # Number of positions up to and including the last real token (right padding is not read by negative indices).
    T_real = T
    mask = inputs.get("attention_mask") if isinstance(inputs, dict) else None
    if mask is not None:
        kept = mask[batch_index].nonzero()
        if kept.numel() > 0:
            T_real = int(kept.max()) + 1

    def _pos(p: int) -> int:
        p = int(p)
        if p < 0:
            p += T_real
        if not 0 <= p < T:
            raise ValueError(f"position {p} is outside the input (length {T})")
        return p

    if isinstance(position, str):
        if position != "all":
            raise ValueError(f"position must be an int, a list of ints or 'all'; got {position!r}")
        pos_list = list(range(T))
    elif isinstance(position, int):
        pos_list = [_pos(position)]
    else:
        pos_list = [_pos(p) for p in position]
    final_lp = torch.log_softmax(final[pos_list], -1)

    order = (["embeddings"] if include_embeddings else []) + names
    k = min(top_k, final.shape[-1])
    top_ids, top_probs, t_prob, t_rank, kls = [], [], [], [], []
    last_logits = None
    for name in order:
        h = acts[name][batch_index][pos_list]                             # [P, d]
        if norm is not None:
            h = norm(h)
        lg = W(h).float()
        if cap:
            lg = cap * torch.tanh(lg / cap)
        lp = torch.log_softmax(lg, -1)
        p, i = torch.topk(lp.exp(), k, dim=-1)
        top_ids.append(i.cpu())
        top_probs.append(p.cpu())
        kls.append((final_lp.exp() * (final_lp - lp)).sum(-1).clamp_min(0).cpu())
        if tid is not None:
            t_prob.append(lp[:, tid].exp().cpu())
            t_rank.append(((lp > lp[:, tid:tid + 1]).sum(-1) + 1).cpu())
        last_logits = lg
    final_check = None
    if default_layers:
        final_check = float((last_logits - final[pos_list]).abs().max())
        if final_check > 1e-2 * max(1.0, float(final[pos_list].abs().max())):
            warnings.warn(f"logit_lens: at the last block the lens differs from the model's logits by {final_check:.3g}"
                          "; the final norm or unembedding may be wrong for this model (pass them explicitly).")
    top_ids = torch.stack(top_ids)
    ids0 = inputs["input_ids"][batch_index].tolist() if "input_ids" in inputs else None
    top_tokens = None
    if tokenizer is not None:
        top_tokens = [[token_strings(tokenizer, row) for row in layer] for layer in top_ids.tolist()]
    return LensResult(layers=order, positions=pos_list,
                      input_tokens=None if ids0 is None else token_strings(tokenizer, [ids0[p] for p in pos_list]),
                      top_ids=top_ids, top_probs=torch.stack(top_probs), top_tokens=top_tokens, target_id=tid,
                      target_prob=torch.stack(t_prob) if t_prob else None,
                      target_rank=torch.stack(t_rank) if t_rank else None, kl_to_final=torch.stack(kls),
                      final_check=final_check)
