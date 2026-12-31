"""
Native sequence-generation attribution (replaces the external Inseq dep).

Provides what Inseq gave us, implemented with pure torch + InterpSuite primitives:

  1. GenerationAttributor — runs any InterpSuite method once per generated token,
     stacks the results into a [src_len, tgt_len] matrix.  This is the Inseq-style
     "src→tgt" attribution for decoder-only / encoder-decoder models.

  2. AttentionAttribution — a registered AttributionMethod that extracts raw
     attention weights (averaged over layers and heads) from the position the
     model predicts from: the last token for generation, [CLS] for encoder
     classifiers (BERT family).  No gradients needed.  Works on any HF model
     that returns attentions.

  3. ValueZeroingAttribution — occlusion (leave-one-out) source attribution:
     zero each source position's token embedding one-by-one and measure the
     change in the target.  Pure torch, model-agnostic, classifiers and
     generators.  The registry name "ValueZeroing" is kept for compatibility;
     it is not Value Zeroing as published (Mohebbi et al. 2023, which zeroes
     value vectors inside attention).

Output contract matches src_tgt_from_sequential() / src_tgt_dataframe():
  values['attribution_matrix']   : Tensor[src_len, tgt_len]
  metadata['sequential_attribution'] = True
  metadata['step_metadata']          = [{token_text, probability, step}, ...]
  metadata['src_tokens']             = [str, ...]
  metadata['tgt_tokens']             = [str, ...]

Public helpers exported through interpsuite top-level:
  GenerationAttributor, AttentionAttribution, ValueZeroingAttribution,
  inseq_src_tgt, GENERATION_METHODS
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from interpsuite.core.methods.base import AttributionMethod, MethodRegistry
from interpsuite.core.target import TargetSpec, LogitTarget
from interpsuite.core.output import RawOutput


# Methods supported by GenerationAttributor (maps to our own registry)
GENERATION_METHODS = frozenset({
    "saliency",
    "input_x_gradient",
    "integrated_gradients",
    "attention",
    "value_zeroing",
})

_METHOD_TO_INTERPSUITE = {
    "saliency":             "Saliency",
    "input_x_gradient":     "GradientXInput",
    "integrated_gradients": "IntegratedGradients",
}


# ══════════════════════════════════════════════════════════════════════════════
# 1. GenerationAttributor — src→tgt matrix by stepping generation one token at a time
# ══════════════════════════════════════════════════════════════════════════════

class GenerationAttributor:
    """
    Runs an InterpSuite attribution method per generated token and stacks results
    into a [src_len, tgt_len] matrix.

    Example
    -------
        attr = GenerationAttributor(model, tokenizer, method="integrated_gradients",
                                    max_new_tokens=5)
        raw = attr.explain("The capital of France is")
        mat = raw.values['attribution_matrix']   # Tensor[src_len, 5]

    Parameters
    ----------
    method : str
        One of GENERATION_METHODS.
    max_new_tokens : int
        How many tokens to generate (== target length).
    method_config : dict | None
        Passed to the underlying method (e.g. {'n_steps': 20} for IG).
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        method: str = "integrated_gradients",
        max_new_tokens: int = 5,
        method_config: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None,
    ):
        if method not in GENERATION_METHODS:
            raise ValueError(
                f"Unknown generation-attribution method {method!r}. "
                f"Valid: {sorted(GENERATION_METHODS)}"
            )
        self.model = model
        self.tokenizer = tokenizer
        self.method = method
        self.max_new_tokens = int(max_new_tokens)
        self.method_config = dict(method_config or {})
        self.device = device or (next(model.parameters()).device if any(True for _ in model.parameters()) else "cpu")
        self._uniform_attention = False

    def explain(
        self,
        prompt: str,
        *,
        target_class_idx: Optional[int] = None,
    ) -> RawOutput:
        """
        Run the per-step attribution loop.

        target_class_idx is optional: when given, every generation step targets
        this class. Otherwise each step targets its own argmax (MaxLogitTarget).
        """
        from interpsuite.utils.device import assert_gpu_supported
        assert_gpu_supported(self.model)
        enc = self.tokenizer(prompt, return_tensors="pt", padding=False, truncation=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        src_ids = enc["input_ids"][0].tolist()
        src_tokens = [self.tokenizer.decode([i]) for i in src_ids]
        src_len = len(src_ids)

        self._uniform_attention = False
        attribution_rows: List[torch.Tensor] = []   # each step: Tensor[src_len]
        step_metadata: List[Dict[str, Any]] = []
        tgt_tokens: List[str] = []

        # Current full context for the next forward pass
        cur_ids = enc["input_ids"].clone()
        cur_mask = enc.get("attention_mask", torch.ones_like(cur_ids))

        for step in range(self.max_new_tokens):
            # 1) Greedy next-token prediction for this step
            with torch.no_grad():
                out = self.model(input_ids=cur_ids, attention_mask=cur_mask)
                logits = out.logits if hasattr(out, "logits") else out
                next_logits = logits[0, -1, :]
                probs = torch.softmax(next_logits, dim=-1)
                next_id = int(next_logits.argmax().item())
                next_prob = float(probs[next_id].item())
                target_cls = target_class_idx if target_class_idx is not None else next_id

            next_tok_text = self.tokenizer.decode([next_id])
            tgt_tokens.append(next_tok_text)

            # 2) Attribute this step's prediction back to the ORIGINAL prompt
            step_attr = self._attribute_step(
                current_ids=cur_ids,
                current_mask=cur_mask,
                target_class_idx=target_cls,
                src_len=src_len,
            )
            attribution_rows.append(step_attr)
            step_metadata.append({
                "step": step,
                "token_text": next_tok_text,
                "token_id": next_id,
                "probability": next_prob,
            })

            # 3) Append predicted token to context for next step
            cur_ids = torch.cat(
                [cur_ids, torch.tensor([[next_id]], device=self.device)], dim=1
            )
            cur_mask = torch.cat(
                [cur_mask, torch.ones(1, 1, device=self.device, dtype=cur_mask.dtype)], dim=1
            )

        # Stack into [src_len, tgt_len]
        matrix = torch.stack(attribution_rows, dim=1)

        return RawOutput(
            values={"attribution_matrix": matrix},
            method_name=f"GenerationAttributor[{self.method}]",
            target_scalar_value=None,
            metadata={
                "sequential_attribution": True,
                "method": self.method,
                "src_tokens": src_tokens,
                "tgt_tokens": tgt_tokens,
                "step_metadata": step_metadata,
                "n_generation_steps": len(step_metadata),
                "generated_text": "".join(tgt_tokens),
                # "uniform" when method='attention' got no attention weights from the model (every score 1/src_len)
                "attention_fallback": "uniform" if self._uniform_attention else None,
            },
        )

    # ----------------------------------------------------------------- per-step

    def _attribute_step(
        self,
        current_ids: torch.Tensor,
        current_mask: torch.Tensor,
        target_class_idx: int,
        src_len: int,
    ) -> torch.Tensor:
        """
        Run the selected attribution method for one generation step.

        Returns a [src_len] tensor — contribution of each ORIGINAL prompt token
        to the next-token prediction.  For methods that produce [cur_len]
        attributions, we keep only the first src_len positions.
        """
        if self.method == "attention":
            try:
                return _attention_attribution_step(
                    self.model, current_ids, current_mask, src_len, strict=True
                ).detach()
            except RuntimeError as err:
                if "no attention weights" not in str(err):
                    raise
                # The model returned no attention weights (e.g. loaded with attn_implementation="sdpa"). Every
                # token gets the same score; warn once and record it, so the matrix is not read as real attention.
                if not self._uniform_attention:
                    warnings.warn(
                        "GenerationAttributor(method='attention'): the model returned no attention weights, so "
                        "every source token gets the same score (1/src_len). Load the model with "
                        "attn_implementation=\"eager\" to get real attention weights. This is recorded in "
                        "metadata['attention_fallback'].",
                        RuntimeWarning, stacklevel=3)
                self._uniform_attention = True
                return torch.ones(src_len) / max(src_len, 1)

        if self.method == "value_zeroing":
            return _value_zeroing_step(
                self.model, current_ids, current_mask, target_class_idx, src_len
            ).detach()

        # Gradient-based methods: use InterpSuite's own registry
        canonical = _METHOD_TO_INTERPSUITE[self.method]
        method_obj = MethodRegistry.get_method(canonical, config=dict(self.method_config))
        inputs = {"input_ids": current_ids, "attention_mask": current_mask}
        raw = method_obj.explain(
            self.model,
            inputs,
            LogitTarget(class_idx=target_class_idx),
            task_type="generation",
        )
        vals = raw.values
        if not isinstance(vals, torch.Tensor):
            raise RuntimeError(
                f"Unexpected attribution output type: {type(vals).__name__}"
            )
        if vals.dim() == 3:
            # [batch, cur_len, hidden]: one vector per token. Saliency returns the raw embedding gradient; reduce it
            # per token the way the canonical projection does (sum of |.| for magnitude scores, plain sum otherwise).
            # Flattening it instead would keep the first cur_len hidden dimensions of token 0.
            per_token = vals[0]
            is_magnitude = bool((raw.metadata or {}).get("abs"))
            step_scores = per_token.abs().sum(dim=-1) if is_magnitude else per_token.sum(dim=-1)
        elif vals.dim() == 2:
            step_scores = vals[0]   # [cur_len]
        elif vals.dim() == 1:
            step_scores = vals
        else:
            raise RuntimeError(
                f"Unexpected attribution shape {tuple(vals.shape)} from {canonical}; expected [batch, seq] or "
                "[batch, seq, hidden]"
            )
        if step_scores.shape[0] < src_len:
            raise RuntimeError(
                f"{canonical} returned {step_scores.shape[0]} token scores for a prompt of {src_len} tokens"
            )
        return step_scores[:src_len].detach().float().cpu()


# ══════════════════════════════════════════════════════════════════════════════
# Attention-weights attribution (single forward pass, no gradients)
# ══════════════════════════════════════════════════════════════════════════════

def _attention_attribution_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    src_len: int,
    query_pos: int = -1,
    extra_inputs: Optional[Dict[str, Any]] = None,
    strict: bool = False,
) -> torch.Tensor:
    """
    Average attention weight FROM one query position TO every position, across all layers & heads.

    query_pos = -1 (default, used by GenerationAttributor): the last position, where a generator predicts
    the next token. Encoder classifiers (BERT family) predict from [CLS]; AttentionAttribution passes
    query_pos = 0 for them.

    Returns Tensor[src_len]. If the model returns no attention weights: strict=True raises; otherwise
    (generation loop) uniform scores are returned.
    """
    model.eval()
    with torch.no_grad():
        try:
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                return_dict=True,
                **(extra_inputs or {}),
            )
        except TypeError:
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        attns = getattr(out, "attentions", None)
        # attns: tuple of [batch, heads, seq, seq]
        # Filter out None entries (some models may not expose all attention layers)
        valid_attns = [a for a in attns if a is not None] if attns is not None else []
        if not valid_attns:
            if strict:
                raise RuntimeError(
                    "AttentionWeights: the model returned no attention weights. Load it with "
                    "attn_implementation=\"eager\" (or another implementation that returns attentions)."
                )
            # model doesn't expose attentions — fall back to uniform
            return torch.ones(src_len) / max(src_len, 1)
        # Attention FROM the query position TO each source position
        stacked = torch.stack([a[0, :, query_pos, :] for a in valid_attns], dim=0)  # [layers, heads, cur_len]
        mean_attn = stacked.mean(dim=(0, 1))                                  # [cur_len]
    return mean_attn[:src_len].detach().cpu()


# ══════════════════════════════════════════════════════════════════════════════
# Value-zeroing attribution (perturbation-based, model-agnostic)
# ══════════════════════════════════════════════════════════════════════════════

def _target_logit(logits: torch.Tensor, target_class_idx: int) -> torch.Tensor:
    """Row 0's logit for target_class_idx: at the last position for a generator ([batch, seq, vocab]),
    or the only one for a classifier ([batch, classes])."""
    if logits.dim() == 3:
        return logits[0, -1, target_class_idx]
    if logits.dim() == 2:
        return logits[0, target_class_idx]
    raise ValueError(f"ValueZeroing expects logits of shape [batch, classes] or [batch, seq, vocab]; "
                     f"got {tuple(logits.shape)}")


def _value_zeroing_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_class_idx: Optional[int],
    src_len: int,
    scalar_fn=None,
    extra_inputs: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Occlusion: zero each source position's token embedding and measure the drop
    in the target. Score per position = base_target - ablated_target.

    The target is scalar_fn(logits) when given, else the target_class_idx logit
    (last position for a generator, the class logit for a classifier).
    Higher score → source token more important for the prediction.
    """
    model.eval()
    device = input_ids.device
    scores = torch.zeros(src_len, device=device)
    extra = dict(extra_inputs or {})
    if scalar_fn is None:
        def scalar_fn(lg):
            return _target_logit(lg, target_class_idx)

    # Baseline logit
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, **extra)
        logits = out.logits if hasattr(out, "logits") else out
        base_logit = float(scalar_fn(logits).item())

    # Get embedding module to construct zeroed embeddings efficiently
    embed_layer = None
    if hasattr(model, "get_input_embeddings"):
        embed_layer = model.get_input_embeddings()
    if embed_layer is None:
        # Fall back to per-position masking via attention_mask=0
        for pos in range(src_len):
            amask = attention_mask.clone()
            amask[0, pos] = 0
            with torch.no_grad():
                o = model(input_ids=input_ids, attention_mask=amask, **extra)
                lg = o.logits if hasattr(o, "logits") else o
                scores[pos] = base_logit - float(scalar_fn(lg).item())
        return scores.detach().cpu()

    # Prefer embedding-level zero ablation
    with torch.no_grad():
        base_embeds = embed_layer(input_ids)     # [1, seq, hidden]
    for pos in range(src_len):
        ablated = base_embeds.clone()
        ablated[0, pos, :] = 0.0
        with torch.no_grad():
            o = model(inputs_embeds=ablated, attention_mask=attention_mask, **extra)
            lg = o.logits if hasattr(o, "logits") else o
            scores[pos] = base_logit - float(scalar_fn(lg).item())
    return scores.detach().cpu()


# ══════════════════════════════════════════════════════════════════════════════
# Registered AttributionMethod wrappers (work inside InterpQuery / ExplanationRun)
# ══════════════════════════════════════════════════════════════════════════════

# Encoder model types whose sequence-classification head reads the first token ([CLS] / <s>).
_CLS_READING_ENCODERS = frozenset({
    "bert", "distilbert", "roberta", "xlm-roberta", "camembert", "deberta", "deberta-v2",
    "electra", "albert", "mpnet",
})


def _single_text_input(inputs: Dict[str, Any], method_name: str):
    """(input_ids, attention_mask, other model inputs) for one text input; rejects batches."""
    input_ids = inputs["input_ids"]
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"{method_name} explains one input at a time; got input_ids of shape "
                         f"{tuple(input_ids.shape)}")
    attn_mask = inputs.get("attention_mask")
    if attn_mask is None:
        attn_mask = torch.ones_like(input_ids)
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
    return input_ids, attn_mask, extra


@MethodRegistry.register("AttentionWeights")
class AttentionAttribution(AttributionMethod):
    """
    Attention-weights attribution as a first-class InterpSuite method.

    Score per input token = attention FROM one query position TO that token,
    averaged across layers & heads. The query position is where the model
    makes its prediction:
      * generation / decoder classifiers: the last (non-padding) token;
      * encoder classifiers (BERT, DistilBERT, RoBERTa, ...): the first token
        ([CLS] / <s>), which their classification head reads.

    config["query_position"]: "auto" (default), "last", "first", or an int position.
    "auto" uses the first token when the task is not generation and either the
    input starts with the tokenizer's cls_token, or (no tokenizer given) the model
    type is a known [CLS]-reading encoder; otherwise the last non-padding token.
    """
    requires_target_spec = False
    requires_gradients = False
    QUERY_POSITIONS = ("auto", "last", "first")

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name="AttentionWeights", config=config)
        q = self.config.get("query_position", "auto")
        if not (q in self.QUERY_POSITIONS or (isinstance(q, int) and not isinstance(q, bool))):
            raise ValueError(f"AttentionWeights query_position must be one of {self.QUERY_POSITIONS} "
                             f"or an int position; got {q!r}")

    def _query_position(self, model, input_ids, attn_mask, tokenizer, task_type):
        q = self.config.get("query_position", "auto")
        T = int(input_ids.shape[1])
        kept = attn_mask[0].nonzero()
        last = int(kept.max()) if kept.numel() else T - 1
        if isinstance(q, int):
            pos = q + T if q < 0 else q
            if not 0 <= pos < T:
                raise ValueError(f"AttentionWeights query_position {q} is outside the input (length {T})")
            return pos, f"position {q} (config)"
        if q == "first":
            return 0, "first token (config)"
        if q == "last":
            return last, "last non-padding token (config)"
        if LogitTarget._normalize_task_name(str(task_type or "")) != "generation":
            if tokenizer is not None:
                cls_id = getattr(tokenizer, "cls_token_id", None)
                if cls_id is not None and int(input_ids[0, 0]) == int(cls_id):
                    return 0, "first token: the input starts with the cls token, which the classifier reads"
            elif getattr(getattr(model, "config", None), "model_type", None) in _CLS_READING_ENCODERS:
                return 0, "first token: encoder classifier, its head reads [CLS]"
        return last, "last non-padding token: where the model predicts"

    def explain(self, model, inputs, target_spec, **kwargs):
        input_ids, attn_mask, extra = _single_text_input(inputs, self.name)
        src_len = int(input_ids.shape[1])
        pos, why = self._query_position(model, input_ids, attn_mask, kwargs.get("tokenizer"),
                                        kwargs.get("task_type"))
        scores = _attention_attribution_step(model, input_ids, attn_mask, src_len, query_pos=pos,
                                             extra_inputs=extra, strict=True)
        return RawOutput(
            values=scores.unsqueeze(0),   # [1, src_len]
            method_name=self.name,
            target_scalar_value=None,
            metadata={"interpretation_note": f"Mean attention from position {pos} ({why}) to each token, "
                                             f"across layers & heads",
                      "query_position": pos},
        )


@MethodRegistry.register("ValueZeroing")
class ValueZeroingAttribution(AttributionMethod):
    """
    Occlusion (leave-one-out) attribution, registered as "ValueZeroing" (name kept for compatibility).

    For each input position, zero its token embedding (position / segment embeddings and the attention
    mask are kept) and record the drop in the target: score = target(original) - target(position zeroed).
    No gradients. Works for classifiers (logits [batch, classes]) and generators (logits [batch, seq, vocab]).
    The target comes from target_spec (LogitTarget, ContrastiveTarget, MaxLogitTarget, LogProbTarget);
    argmax-type targets are frozen to the unperturbed prediction.

    Not to be confused with Value Zeroing as published (Mohebbi et al., EACL 2023), which zeroes a token's
    value vector inside every attention layer.
    """
    requires_target_spec = True
    requires_gradients = False

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name="ValueZeroing", config=config)

    def explain(self, model, inputs, target_spec, **kwargs):
        from interpsuite.core.methods.perturbation import frozen_scalar_target
        input_ids, attn_mask, extra = _single_text_input(inputs, self.name)
        src_len = int(input_ids.shape[1])
        model.eval()
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask, **extra)
        logits0 = out.logits if hasattr(out, "logits") else out
        target_fn, frozen = frozen_scalar_target(target_spec, logits0, self.name)
        scores = _value_zeroing_step(model, input_ids, attn_mask, None, src_len,
                                     scalar_fn=lambda lg: target_fn(lg, 0), extra_inputs=extra)
        return RawOutput(
            values=scores.unsqueeze(0),
            method_name=self.name,
            target_scalar_value=float(target_fn(logits0, 0).item()),
            metadata={"interpretation_note": "Occlusion: drop in the target when each position's token "
                                             "embedding is zeroed (not Value Zeroing as in Mohebbi et al. 2023)",
                      **frozen},
        )


# ══════════════════════════════════════════════════════════════════════════════
# Helper — pull the src_tgt matrix out of a RawOutput
# ══════════════════════════════════════════════════════════════════════════════

def get_attribution_matrix(raw: RawOutput) -> torch.Tensor:
    """
    Extract the [src_len, tgt_len] attribution matrix from a sequential
    RawOutput produced by GenerationAttributor (or DLBacktrace generation,
    or any sequential-attribution run).
    """
    if not raw.metadata.get("sequential_attribution"):
        raise ValueError(
            "get_attribution_matrix requires a sequential-attribution RawOutput "
            "(metadata['sequential_attribution'] must be True)."
        )
    mat = raw.values.get("attribution_matrix") if isinstance(raw.values, dict) else None
    if mat is None:
        raise ValueError("attribution_matrix not found in raw.values.")
    return mat.detach()


def inseq_src_tgt(raw: RawOutput) -> torch.Tensor:
    """
    Deprecated alias for get_attribution_matrix().

    .. deprecated::
        Use ``get_attribution_matrix(raw)`` instead.
        This alias will be removed in a future release.
    """
    import warnings
    warnings.warn(
        "inseq_src_tgt() is deprecated and will be removed in a future release. "
        "Use get_attribution_matrix() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return get_attribution_matrix(raw)
