"""Explanation methods module."""

from interpsuite.core.methods.base import AttributionMethod, MethodRegistry
from interpsuite.core.methods.gradient import Saliency, GradientXInput
from interpsuite.core.methods.perturbation import KernelSHAP
# LRPMethod and DLBacktraceMethod are imported lazily to avoid loading relevance.py until needed

__all__ = [
    "AttributionMethod",
    "MethodRegistry",
    "Saliency",
    "GradientXInput",
    "KernelSHAP",
    "LRPMethod",  # Available via lazy import
    "DLBacktraceMethod",  # Available via lazy import
]

def __getattr__(name):
    """
    Lazy import for methods that require heavy imports.
    
    Note: LRPMethod and DLBacktraceMethod are in the same file (relevance.py).
    When you import either one, the entire module loads, which includes attempting
    to import DLBacktrace (wrapped in try/except, so it won't crash if not installed).
    """
    if name == "LRPMethod":
        from interpsuite.core.methods.relevance import LRPMethod
        return LRPMethod
    elif name == "DLBacktraceMethod":
        from interpsuite.core.methods.relevance import DLBacktraceMethod
        return DLBacktraceMethod
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
