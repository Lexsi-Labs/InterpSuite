"""
Modality registry: single source of truth for input keys, feature space, and task types.

Enables explaining any modality (text, image, audio, etc.) by registering
modality-specific input key and feature space. Methods and projection dispatch
off this registry instead of hardcoding "input_ids" / "pixel_values".
"""
from dataclasses import dataclass
from typing import Dict, Optional, List, Any

# ---------------------------------------------------------------------------
# Task name normalization (canonical form: hyphenated, e.g. text-classification)
# ---------------------------------------------------------------------------
TASK_ALIASES: Dict[str, str] = {
    "text_classification": "text-classification",
    "image_classification": "image-classification",
    "causal_lm": "generation",
    "causal-lm": "generation",
    "text_generation": "generation",
    "text-generation": "generation",
}


def normalize_task_name(task_type: str) -> str:
    """Return canonical task name (e.g. text_classification -> text-classification)."""
    return TASK_ALIASES.get(task_type, task_type)


# ---------------------------------------------------------------------------
# Modality descriptor: how to treat a task for inputs and projection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModalityInfo:
    """Describes one modality for attribution: input key, feature space, and how to get gradients."""
    task_types: tuple
    input_key: str
    feature_space: str
    # If True, gradients w.r.t. input tensor directly (e.g. pixels). If False, use model embedding layer (e.g. tokens).
    is_leaf_input: bool = True
    label: str = ""


MODALITY_REGISTRY: Dict[str, ModalityInfo] = {}

def register_modality(
    canonical_task: str,
    input_key: str,
    feature_space: str,
    is_leaf_input: bool = True,
    label: str = "",
):
    """Register a modality so methods and projection can handle it. Idempotent per key."""
    MODALITY_REGISTRY[canonical_task] = ModalityInfo(
        task_types=(canonical_task,),
        input_key=input_key,
        feature_space=feature_space,
        is_leaf_input=is_leaf_input,
        label=label or canonical_task,
    )


def get_modality_for_task(task_type: str) -> Optional[ModalityInfo]:
    """Return ModalityInfo for a given task type (after normalization), or None."""
    canonical = normalize_task_name(task_type)
    return MODALITY_REGISTRY.get(canonical)


def get_modality_for_inputs(inputs: Dict[str, Any]) -> Optional[ModalityInfo]:
    """Infer modality from input dict by checking which registered input_key is present."""
    for info in MODALITY_REGISTRY.values():
        if info.input_key in inputs:
            return info
    return None


def get_input_tensor_for_task(inputs: Dict[str, Any], task_type: str):
    """Return the primary input tensor for hashing/processing. Raises if unknown task or missing key."""
    info = get_modality_for_task(task_type)
    if info is None:
        raise ValueError(
            f"Unknown task_type for modality: {task_type}. "
            f"Supported: {list(MODALITY_REGISTRY.keys())}. "
            "Register new modalities via register_modality()."
        )
    if info.input_key not in inputs:
        raise ValueError(f"Task {task_type} requires '{info.input_key}' in inputs.")
    return inputs[info.input_key]


def supported_task_types() -> List[str]:
    """Return list of supported canonical task types (for validation messages)."""
    return list(MODALITY_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Built-in modalities (text, image, generation). Add new modalities via register_modality().
# ---------------------------------------------------------------------------
register_modality("text-classification", "input_ids", "token", is_leaf_input=False, label="Text (classification)")
register_modality("image-classification", "pixel_values", "pixel", is_leaf_input=True, label="Image (classification)")
register_modality("generation", "input_ids", "token", is_leaf_input=False, label="Text (generation)")
register_modality("image-captioning", "pixel_values", "pixel", is_leaf_input=True, label="Image (captioning / V+L)")
