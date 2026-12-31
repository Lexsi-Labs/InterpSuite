"""Tests for interpsuite.core.modality and query constants.

Pure-logic tests for the modality registry and method-name canonicalization.
CPU-only, no network.
"""

import pytest

from interpsuite.core.modality import (
    get_input_tensor_for_task,
    get_modality_for_inputs,
    get_modality_for_task,
    normalize_task_name,
    supported_task_types,
)
from interpsuite.query._constants import (
    _KIND_TO_CATEGORIES,
    _canonical_method_name,
)


# --------------------------------------------------------------------------
# normalize_task_name
# --------------------------------------------------------------------------
def test_normalize_task_name_aliases():
    assert normalize_task_name("text_classification") == "text-classification"
    assert normalize_task_name("image_classification") == "image-classification"
    assert normalize_task_name("causal_lm") == "generation"
    assert normalize_task_name("text-generation") == "generation"


def test_normalize_task_name_passthrough():
    assert normalize_task_name("text-classification") == "text-classification"
    assert normalize_task_name("unknown-task") == "unknown-task"


# --------------------------------------------------------------------------
# modality registry
# --------------------------------------------------------------------------
def test_get_modality_for_task_text():
    info = get_modality_for_task("text-classification")
    assert info is not None
    assert info.input_key == "input_ids"
    assert info.feature_space == "token"


def test_get_modality_for_task_image():
    info = get_modality_for_task("image-classification")
    assert info.input_key == "pixel_values"
    assert info.feature_space == "pixel"


def test_get_modality_for_task_alias():
    # alias resolves through normalize
    info = get_modality_for_task("text_classification")
    assert info is not None
    assert info.feature_space == "token"


def test_get_modality_for_task_unknown_returns_none():
    assert get_modality_for_task("audio-something") is None


def test_get_modality_for_inputs():
    info = get_modality_for_inputs({"input_ids": [1, 2, 3]})
    assert info is not None
    assert info.input_key == "input_ids"


def test_get_input_tensor_for_task():
    inputs = {"input_ids": [1, 2, 3]}
    assert get_input_tensor_for_task(inputs, "text-classification") == [1, 2, 3]


def test_get_input_tensor_for_task_missing_key_raises():
    with pytest.raises(ValueError):
        get_input_tensor_for_task({"pixel_values": [1]}, "text-classification")


def test_get_input_tensor_for_task_unknown_task_raises():
    with pytest.raises(ValueError):
        get_input_tensor_for_task({"x": 1}, "nonexistent-task")


def test_supported_task_types_includes_core():
    types = supported_task_types()
    assert "text-classification" in types
    assert "image-classification" in types
    assert "generation" in types


# --------------------------------------------------------------------------
# query._constants
# --------------------------------------------------------------------------
def test_canonical_method_name_aliases():
    assert _canonical_method_name("lrp") == "LRP"
    assert _canonical_method_name("ig") == "IntegratedGradients"
    assert _canonical_method_name("dlb") == "DLBacktrace"
    assert _canonical_method_name("dlbacktrace") == "DLBacktrace"


def test_canonical_method_name_passthrough():
    # unknown names pass through unchanged
    assert _canonical_method_name("SomeCustomMethod") == "SomeCustomMethod"


def test_kind_to_categories_known_kinds():
    assert _KIND_TO_CATEGORIES["mlp"] == ["MLP"]
    assert "Attention" in _KIND_TO_CATEGORIES["attention"]
    assert _KIND_TO_CATEGORIES["all"] == []
