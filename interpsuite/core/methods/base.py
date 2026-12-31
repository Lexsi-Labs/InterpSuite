from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from interpsuite.core.target import TargetSpec
from interpsuite.core.output import RawOutput

class AttributionMethod(ABC):
    """
    Abstract base class for all interpretability methods in InterpSuite.
    """
    
    # Capability flag: whether this method requires TargetSpec validation
    # Override in subclasses as needed
    requires_target_spec: bool = True
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = config or {}

    @abstractmethod
    def explain(self, model: nn.Module, inputs: Dict[str, torch.Tensor], target_spec: TargetSpec, **kwargs) -> RawOutput:
        """
        Computes attribution for the given model and inputs.
        kwargs may include task_type (str) to disambiguate modality when inputs have multiple (e.g. image+text).
        """
        pass

class MethodRegistry:
    """
    Registry for dynamic method discovery and instantiation.
    """
    _methods: Dict[str, Any] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(method_class):
            cls._methods[name] = method_class
            return method_class
        return decorator

    @classmethod
    def get_method(cls, name: str, config: Optional[Dict[str, Any]] = None) -> AttributionMethod:
        # Lazy import for LRP and DLBacktrace if not already registered
        if name not in cls._methods:
            if name == "LRP":
                # Import LRPMethod to trigger registration
                from interpsuite.core.methods.relevance import LRPMethod
            elif name == "DLBacktrace":
                # Import DLBacktraceMethod to trigger registration
                from interpsuite.core.methods.relevance import DLBacktraceMethod
        
        if name not in cls._methods:
            raise ValueError(f"Method '{name}' not found. Available: {list(cls._methods.keys())}")
        return cls._methods[name](config=config)
