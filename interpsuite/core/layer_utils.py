"""
Layer name resolution: map module instances to their full path in a model.

Used so layer-wise relevance uses actual module paths (e.g. model.bert.encoder.layer.0)
instead of synthetic names, for consistent saving and downstream use.
"""

import re
from typing import Optional, Dict, Any, List
import torch.nn as nn


def _match_pattern(name: str, pattern: str) -> bool:
    """Match layer name against glob-like pattern (e.g. *.layer.[0-9]+)."""
    try:
        # Treat as regex if it contains regex metacharacters
        if any(c in pattern for c in ("(", ")", "[", "]", "+", "*", "?", "\\")):
            return re.search(pattern, name) is not None
        # Simple glob: * matches anything
        parts = pattern.replace("*", ".*")
        return re.search("^" + parts + "$", name) is not None
    except re.error:
        return False


def filter_layer_wise(
    layer_wise: Dict[str, Any],
    layers_list: Optional[List[str]] = None,
    pattern: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Filter a layer-wise dict (e.g. layer_wise_relevance) by requested layers or pattern.
    If both layers_list and pattern are None, returns the dict unchanged.
    """
    if not layer_wise:
        return layer_wise
    if layers_list is not None:
        return {k: v for k, v in layer_wise.items() if k in layers_list}
    if pattern is not None:
        return {k: v for k, v in layer_wise.items() if _match_pattern(k, pattern)}
    return layer_wise


def get_module_path(root: nn.Module, module: nn.Module) -> Optional[str]:
    """
    Return the full module path of `module` within `root` (the first name where
    the module is the same object). Path is the key from root.named_modules().

    Args:
        root: Model to search (e.g. the top-level or unwrapped model).
        module: The module instance to find.

    Returns:
        The path string (e.g. "bert.encoder.layer.0") or None if not found
        (e.g. wrapped or different root).
    """
    for name, m in root.named_modules():
        if id(m) == id(module):
            return name
    return None
