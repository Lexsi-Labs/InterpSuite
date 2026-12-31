"""Shared helpers: find a model's blocks, read and replace a module's activation, move inputs, get logits."""
import contextlib
import functools
import re
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

# Where common Hugging Face decoders keep their stack of blocks, final norm and unembedding.
_BLOCK_PATHS = ("transformer.h", "model.layers", "model.decoder.layers", "gpt_neox.layers", "transformer.layers",
                "transformer.blocks", "model.model.layers", "bert.encoder.layer", "roberta.encoder.layer",
                "distilbert.transformer.layer", "encoder.layer", "layers", "h", "blocks")
_NORM_PATHS = ("transformer.ln_f", "model.norm", "model.decoder.final_layer_norm", "gpt_neox.final_layer_norm",
               "transformer.norm_f", "transformer.final_layernorm", "model.model.norm", "norm", "ln_f")


def keeps_training_mode(fn):
    """
    For tools that switch the model to eval mode (dropout off, for repeatable numbers): afterwards every submodule is
    put back in the mode it was in, so a call in the middle of training does not leave dropout switched off.
    The decorated function takes the model as its first argument.
    """
    @functools.wraps(fn)
    def wrapper(model, *args, **kwargs):
        # these tools run the model themselves: stop here, with a clear error, on a GPU torch cannot run on
        from interpsuite.utils.device import assert_gpu_supported
        assert_gpu_supported(model)
        modes = [(m, m.training) for m in model.modules()]
        try:
            return fn(model, *args, **kwargs)
        finally:
            for m, was_training in modes:
                m.training = was_training
    return wrapper


def get_path(model: nn.Module, path: str) -> Optional[nn.Module]:
    try:
        return model.get_submodule(path)
    except AttributeError:
        return None


_VISION_HINTS = ("vision", "visual", "image", "vit", "patch", "pixel")


def find_blocks(model: nn.Module) -> List[str]:
    """Module names of the model's transformer blocks, in order (e.g. ["transformer.h.0", ...])."""
    for path in _BLOCK_PATHS:
        m = get_path(model, path)
        if isinstance(m, nn.ModuleList) and len(m) > 0:
            return [f"{path}.{i}" for i in range(len(m))]
    # Fallback: the longest ModuleList in the model. On a multimodal model the longest list can be the vision
    # tower's, so lists under a vision-looking path are skipped, and the choice is always reported.
    lists = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.ModuleList) and len(m) > 0]
    text_lists = [(n, m) for n, m in lists if not any(k in n.lower() for k in _VISION_HINTS)]
    best = max(text_lists, key=lambda nm: len(nm[1]), default=(None, None))
    if best[0] is None:
        raise ValueError("Could not find the model's blocks; pass layer names explicitly (e.g. ['transformer.h.0'])")
    others = [n for n, _ in lists if n != best[0]]
    warnings.warn(
        f"Could not find this model's blocks by name; using the longest ModuleList, {best[0]!r} "
        f"({len(best[1])} modules). Other ModuleLists: {others[:5]}. Pass `layers=` explicitly if this is "
        "not the stack you want (on multimodal models it may be the wrong tower).",
        RuntimeWarning, stacklevel=3)
    return [f"{best[0]}.{i}" for i in range(len(best[1]))]


def find_final_norm(model: nn.Module) -> Optional[nn.Module]:
    for path in _NORM_PATHS:
        m = get_path(model, path)
        if m is not None and not isinstance(m, nn.ModuleList):
            return m
    return None


def resolve_layers(model: nn.Module, layers: Union[None, str, Sequence[str]]) -> List[str]:
    """None or "blocks" = every block; a string = one module; a list = those modules (checked to exist)."""
    if layers is None or layers == "blocks":
        return find_blocks(model)
    names = [layers] if isinstance(layers, str) else list(layers)
    for n in names:
        if get_path(model, n) is None:
            close = [k for k, _ in model.named_modules() if n.split(".")[-1] in k][:5]
            raise KeyError(f"{n!r} is not a module of this model" + (f"; similar names: {close}" if close else ""))
    return names


def get_tensor(x: Any) -> torch.Tensor:
    """The main tensor of a module input/output (HF blocks return tuples or ModelOutput objects)."""
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)) and x and isinstance(x[0], torch.Tensor):
        return x[0]
    for key in ("last_hidden_state", "hidden_states", "logits"):
        v = getattr(x, key, None)
        if isinstance(v, torch.Tensor):
            return v
    raise TypeError(f"Cannot find the activation tensor in a {type(x).__name__}")


def with_tensor(x: Any, new: torch.Tensor) -> Any:
    """x with its main tensor replaced by `new` (same container type)."""
    if isinstance(x, torch.Tensor):
        return new
    if isinstance(x, tuple):
        return (new,) + tuple(x[1:])
    if isinstance(x, list):
        return [new] + list(x[1:])
    for key in ("last_hidden_state", "hidden_states", "logits"):
        if isinstance(getattr(x, key, None), torch.Tensor):
            setattr(x, key, new)
            return x
    raise TypeError(f"Cannot replace the activation tensor in a {type(x).__name__}")


@contextlib.contextmanager
def edit_activation(model: nn.Module, name: str, where: str, fn: Callable[[torch.Tensor], Optional[torch.Tensor]]):
    """
    Call fn(activation) on module `name`'s input (where="input") or output (where="output") during every forward.
    If fn returns a tensor, it replaces the activation; if it returns None, the activation is left as is.
    """
    if where not in ("input", "output"):
        raise ValueError(f"where must be 'input' or 'output'; got {where!r}")
    module = model.get_submodule(name)
    if where == "input":
        def pre_hook(m, args, kwargs):
            if args:
                if not isinstance(args[0], torch.Tensor):
                    raise TypeError(f"{name}: the first input is a {type(args[0]).__name__}, not a tensor")
                new = fn(args[0])
                return None if new is None else ((new,) + tuple(args[1:]), kwargs)
            key = "hidden_states" if "hidden_states" in kwargs else next(
                k for k, v in kwargs.items() if isinstance(v, torch.Tensor))
            new = fn(kwargs[key])
            if new is None:
                return None
            kwargs = dict(kwargs)
            kwargs[key] = new
            return args, kwargs
        h = module.register_forward_pre_hook(pre_hook, with_kwargs=True)
    else:
        def post_hook(m, args, out):
            new = fn(get_tensor(out))
            return None if new is None else with_tensor(out, new)
        h = module.register_forward_hook(post_hook)
    try:
        yield
    finally:
        h.remove()


def model_device(model: nn.Module) -> torch.device:
    p = next(model.parameters(), None)
    return p.device if p is not None else torch.device("cpu")


def to_device(inputs: Any, device: torch.device) -> Dict[str, Any]:
    """Accept a dict of tensors (a tokenizer's output) or a bare input_ids tensor."""
    if isinstance(inputs, torch.Tensor):
        inputs = {"input_ids": inputs}
    if not hasattr(inputs, "items"):
        raise TypeError("inputs must be a dict of tensors (e.g. a tokenizer's output) or an input_ids tensor")
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in dict(inputs).items()}


def logits_of(out: Any) -> torch.Tensor:
    return out.logits if hasattr(out, "logits") else get_tensor(out)


def token_strings(tokenizer, ids: Sequence[int]) -> List[str]:
    if tokenizer is None:
        return [str(int(i)) for i in ids]
    return [tokenizer.decode([int(i)]) for i in ids]


def short(s: str, n: int = 12) -> str:
    s = re.sub(r"\s", " ", s)
    return s if len(s) <= n else s[: n - 1] + "~"
