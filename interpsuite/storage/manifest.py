import json
import time
import platform
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List

def _json_default(o: Any) -> Any:
    """json fallback for metric values: numpy arrays / numbers and torch tensors become plain lists / numbers
    (e.g. faithfulness.loo_correlation returns numpy arrays, which json cannot write)."""
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except ImportError:                              # pragma: no cover
        pass
    try:
        import torch
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
    except ImportError:                              # pragma: no cover
        pass
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _config_json_safe(value: Any) -> Any:
    """A method config may hold live objects (a Zennit canonizer, a callable). They are recorded by class name,
    so the manifest still writes after the tensors are saved. Used for ``method_config`` only: a metric or a
    target that json cannot write must still raise."""
    if isinstance(value, dict):
        return {str(k): _config_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_config_json_safe(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        json.dumps(value, default=_json_default)
        return value
    except TypeError:
        return f"<{type(value).__module__}.{type(value).__qualname__}>"


@dataclass
class RunManifest:
    """
    Metadata manifest for a single InterpSuite explanation run.
    Contains everything needed to audit and reproduce the result.
    """
    run_id: str
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    
    # Environment
    platform: str = field(default_factory=platform.platform)
    # Empty by default: a machine's name can identify a person or an organisation, and manifests are meant to be
    # shared. Pass hostname=socket.gethostname() to record it.
    hostname: str = ""
    library_versions: Dict[str, str] = field(default_factory=dict)
    
    # Experiment Setup
    task_type: str = ""
    model_name: str = ""
    model_hash: str = ""
    model_arch_hash: str = ""  # Store architecture hash separately
    input_hash: str = ""
    seed: Optional[int] = None
    
    # Configuration
    target_spec: Dict[str, Any] = field(default_factory=dict)
    method_config: Dict[str, Any] = field(default_factory=dict)
    
    # Metrics (to be populated in Step 6)
    metrics: Dict[str, Any] = field(default_factory=dict)
    resource_usage: Dict[str, Any] = field(default_factory=dict)
    
    # Artifact pointers
    artifacts: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        """Normalize task_type to canonical form on initialization."""
        self.task_type = self._normalize_task_name(self.task_type)
        
        # Populate library_versions if empty
        if not self.library_versions:
            self.library_versions = self._get_library_versions()
    
    @staticmethod
    def _normalize_task_name(task_type: str) -> str:
        """Normalize task name to canonical form (with hyphens)."""
        aliases = {
            "text_classification": "text-classification",
            "image_classification": "image-classification",
            "causal_lm": "generation",
            "causal-lm": "generation",
            "text_generation": "generation",
            "text-generation": "generation",
        }
        return aliases.get(task_type, task_type)
    
    @staticmethod
    def _get_library_versions() -> Dict[str, str]:
        """
        Populate library_versions for reproducibility.
        DLBacktrace and LXT semantics depend on library versions.
        """
        versions = {}
        
        # Core dependencies
        try:
            import torch
            versions["torch"] = torch.__version__
        except (ImportError, AttributeError):
            pass
        
        try:
            import transformers
            versions["transformers"] = transformers.__version__
        except (ImportError, AttributeError):
            pass
        
        try:
            import numpy
            versions["numpy"] = numpy.__version__
        except (ImportError, AttributeError):
            pass
        
        # DLBacktrace and LXT: read the installed version from the package metadata. Neither package sets a usable
        # __version__, and importing dl_backtrace fails on a machine without the CUDA toolkit.
        from importlib.metadata import PackageNotFoundError, version
        for key, dist in (("dl_backtrace", "dl-backtrace"), ("lxt", "lxt")):
            try:
                versions[key] = version(dist)
            except PackageNotFoundError:
                versions[key] = "unknown"

        return versions

    def to_json(self) -> str:
        data = asdict(self)
        data["method_config"] = _config_json_safe(data.get("method_config"))
        return json.dumps(data, indent=4, default=_json_default)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'RunManifest':
        return cls(**data)
