"""Tests for interpsuite.utils — seeding, version collection, canonical values.

CPU-only, no network.
"""

import numpy as np
import pytest
import torch

from interpsuite.core.output import CanonicalOutput
from interpsuite.utils.canonical_values import (
    canonical_to_flat_numpy,
    canonical_values_for_evaluation,
    compare_canonical_flat_shape,
)
from interpsuite.utils.seeding import get_versions, set_seed, verify_randomness


# --------------------------------------------------------------------------
# seeding
# --------------------------------------------------------------------------
def test_set_seed_reproducible_torch():
    set_seed(123)
    a = torch.rand(5)
    set_seed(123)
    b = torch.rand(5)
    assert torch.allclose(a, b)


def test_set_seed_reproducible_numpy():
    set_seed(7)
    a = np.random.rand(5)
    set_seed(7)
    b = np.random.rand(5)
    np.testing.assert_allclose(a, b)


def test_set_seed_different_seeds_differ():
    set_seed(1)
    a = torch.rand(5)
    set_seed(2)
    b = torch.rand(5)
    assert not torch.allclose(a, b)


def test_verify_randomness_all_passed():
    result = verify_randomness()
    assert result["all_passed"] is True
    assert result["torch_reproducible"] is True
    assert result["numpy_reproducible"] is True
    assert result["different_seeds_different"] is True


def test_get_versions_contains_core_libs():
    versions = get_versions()
    assert "python" in versions
    assert "torch" in versions
    assert "numpy" in versions
    # values are non-empty strings
    assert all(isinstance(v, str) and v for v in versions.values())


# --------------------------------------------------------------------------
# canonical_values
# --------------------------------------------------------------------------
def test_canonical_values_for_evaluation_1d_tensor():
    co = CanonicalOutput(values=torch.tensor([1.0, 2.0, 3.0]), feature_space="token")
    out = canonical_values_for_evaluation(co)
    assert out is not None
    assert out.shape == (3,)
    assert out.dtype == torch.float32


def test_canonical_values_for_evaluation_2d_single_batch():
    co = CanonicalOutput(values=torch.tensor([[1.0, 2.0, 3.0]]), feature_space="token")
    out = canonical_values_for_evaluation(co)
    assert out.shape == (3,)


def test_canonical_values_for_evaluation_pixel_3d():
    # (C, H, W) → (H, W) summed over channels
    co = CanonicalOutput(values=torch.ones(3, 4, 5), feature_space="pixel")
    out = canonical_values_for_evaluation(co)
    assert out.shape == (4, 5)


def test_canonical_values_for_evaluation_none_values():
    co = CanonicalOutput(values=None, feature_space="token")
    assert canonical_values_for_evaluation(co) is None


def test_canonical_values_for_evaluation_empty_list():
    co = CanonicalOutput(values=[], feature_space="token")
    assert canonical_values_for_evaluation(co) is None


def test_canonical_to_flat_numpy_1d():
    co = CanonicalOutput(values=torch.tensor([4.0, 5.0, 6.0]), feature_space="token")
    arr = canonical_to_flat_numpy(co)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float64
    np.testing.assert_allclose(arr, [4.0, 5.0, 6.0])


def test_canonical_to_flat_numpy_unsupported_raises():
    co = CanonicalOutput(values="not-a-tensor", feature_space="token")
    with pytest.raises(ValueError):
        canonical_to_flat_numpy(co)


def test_compare_canonical_flat_shape_equal_lengths():
    a = CanonicalOutput(values=torch.tensor([1.0, 2.0, 3.0]), feature_space="token")
    b = CanonicalOutput(values=torch.tensor([4.0, 5.0, 6.0]), feature_space="token")
    va, vb, meta = compare_canonical_flat_shape(a, b)
    assert va.size == vb.size == 3
    assert meta["length_mismatch"] is False
    assert meta["n_compared"] == 3


def test_compare_canonical_flat_shape_mismatch_truncates():
    a = CanonicalOutput(values=torch.tensor([1.0, 2.0, 3.0, 4.0]), feature_space="token")
    b = CanonicalOutput(values=torch.tensor([5.0, 6.0]), feature_space="token")
    va, vb, meta = compare_canonical_flat_shape(a, b)
    assert meta["length_mismatch"] is True
    assert meta["n_compared"] == 2
    assert va.size == vb.size == 2

# --------------------------------------------------------------------------
# logging (configure_logging; DLBacktraceMethod(config={"debug": True}) imports it)
# --------------------------------------------------------------------------

def test_configure_logging_shows_messages_and_adds_one_handler():
    import io
    import logging

    import interpsuite
    from interpsuite.utils.logging import configure_logging

    assert interpsuite.configure_logging is configure_logging
    lg = logging.getLogger("interpsuite")
    saved = (lg.level, lg.propagate, list(lg.handlers))
    try:
        buf = io.StringIO()
        configure_logging("DEBUG", stream=buf)
        configure_logging("DEBUG", stream=buf)                        # again: still one handler
        assert sum(h.get_name() == "interpsuite-configure-logging" for h in lg.handlers) == 1
        logging.getLogger("interpsuite.core.methods.relevance").debug("hello from DLB")
        assert "hello from DLB" in buf.getvalue()
        configure_logging("WARNING", stream=buf)
        logging.getLogger("interpsuite.core").info("hidden")
        assert "hidden" not in buf.getvalue()
        with pytest.raises(ValueError):
            configure_logging("LOUD")
    finally:
        for h in list(lg.handlers):
            if h not in saved[2]:
                lg.removeHandler(h)
        lg.setLevel(saved[0])
        lg.propagate = saved[1]


def test_dlbacktrace_debug_import_resolves():
    """relevance.py imports configure_logging from interpsuite.utils.logging when debug=True; it must exist."""
    import inspect

    from interpsuite.core.methods import relevance
    assert "from interpsuite.utils.logging import configure_logging" in inspect.getsource(relevance)
    from interpsuite.utils.logging import configure_logging  # noqa: F401  (the import that used to fail)
