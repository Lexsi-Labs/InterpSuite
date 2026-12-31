"""
Centralized layer discovery for attribution: which layers to hook and their names.

Returns (full_module_path, module) so LRP, IG, and other methods use consistent
model-path names (e.g. model.bert.encoder.layer.0). New architectures can be
added here without touching backend hook logic.

Supported architectures: BERT, GPT-2, LLaMA/Gemma, Qwen (transformers);
VGG, ResNet-style (CNN).
"""

from typing import List, Tuple, Optional
import torch.nn as nn

from interpsuite.core.layer_utils import get_module_path


def _has_transformer_structure(model: nn.Module) -> bool:
    """True if model has known transformer block structure."""
    if hasattr(model, "bert") and hasattr(model.bert, "encoder") and hasattr(model.bert.encoder, "layer"):
        return True
    if hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
        return True
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return True
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return True
    return False


def _has_cnn_structure(model: nn.Module) -> bool:
    """True if model has known CNN structure (VGG, ResNet, etc.)."""
    if hasattr(model, "features") and isinstance(getattr(model, "features"), nn.Sequential):
        return True
    return False


def _unwrap_to_base(root: nn.Module) -> nn.Module:
    """Unwrap to the transformer or CNN base used for layer discovery."""
    if hasattr(root, "module"):
        root = root.module
    if _has_transformer_structure(root) or _has_cnn_structure(root):
        return root
    for attr_name in dir(root):
        if attr_name.startswith("_"):
            continue
        try:
            attr = getattr(root, attr_name)
            if isinstance(attr, nn.Module) and not isinstance(attr, type):
                if _has_transformer_structure(attr) or _has_cnn_structure(attr):
                    return attr
        except Exception:
            continue
    return root


def get_attribution_layers(
    root: nn.Module,
    architecture_hint: Optional[str] = None,
) -> List[Tuple[str, nn.Module]]:
    """
    Return list of (full_module_path, module) for "block" layers that should
    get layer-wise relevance. Paths are resolved from root via get_module_path.

    Args:
        root: The model passed to the explanation run (paths are relative to this).
        architecture_hint: If set, force detection (e.g. "bert", "gpt2", "llama", "vgg").
            When None, architecture is detected from structure.

    Returns:
        List of (path, module). Path is the actual key from root.named_modules()
        when possible; otherwise a synthetic name for backward compatibility.
    """
    base = _unwrap_to_base(root)
    out: List[Tuple[str, nn.Module]] = []

    # --- Transformer block layers (one branch only) ---
    if architecture_hint in ("bert", None) and hasattr(base, "bert"):
        bert_model = base.bert
        if hasattr(bert_model, "encoder") and hasattr(bert_model.encoder, "layer"):
            for i, layer in enumerate(bert_model.encoder.layer):
                path = get_module_path(root, layer)
                name = path if path is not None else f"bert.encoder.layer.{i}"
                out.append((name, layer))

    elif architecture_hint in ("llama", "gemma", None) and hasattr(base, "model") and hasattr(base.model, "layers"):
        for i, layer in enumerate(base.model.layers):
            path = get_module_path(root, layer)
            name = path if path is not None else f"model.layers.{i}"
            out.append((name, layer))

    elif architecture_hint in ("gpt2", "qwen", None) and hasattr(base, "transformer") and hasattr(base.transformer, "h"):
        for i, block in enumerate(base.transformer.h):
            path = get_module_path(root, block)
            name = path if path is not None else f"transformer.h.{i}"
            out.append((name, block))

    # --- CNN layers (Conv2d, MaxPool2d, Linear) ---
    elif architecture_hint == "vgg" or (architecture_hint is None and _has_cnn_structure(base)):
        # Use named_modules from base so paths match what Zennit-style code expects
        for name, module in base.named_modules():
            if isinstance(module, (nn.Conv2d, nn.MaxPool2d, nn.Linear)):
                path = get_module_path(root, module)
                resolved = path if path is not None else name
                out.append((resolved, module))

    return out
