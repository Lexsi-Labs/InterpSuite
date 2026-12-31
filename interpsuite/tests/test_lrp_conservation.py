"""
LRP conservation: the input relevances should add up to the output being explained (Bach et al., 2015;
AttnLRP, Achtibat et al., 2024).

The check is exact only for models without biases, and even there the softmax rule leaks. So the library
records the gap in ``metadata["conservation_gap"]`` (relative: (sum - output) / |output|) instead of enforcing
it. On tiny bias-free models (Llama, Qwen3) these tests bound the MEDIAN gap over five random models: single
random models can leak a lot (see MEDIAN_GAP_TOL). Models with biases (GPT-2, BERT) only have to report a
finite gap.

Also checks that the patch / unpatch cycle around every LRP call does not change the scores: a second call
with the same LRPMethod (patch re-applied) gives the same relevances as the first.
"""
import math

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("lxt")

from interpsuite.core.methods.relevance import LRPMethod
from interpsuite.tests.test_method_correctness import _lxt_leftovers, _run, _tiny

# Largest median |relative gap| accepted over SEEDS on tiny random-weight bias-free models (float32, CPU).
# Measured with these models and inputs (transformers 4.57.6, CPU), |gap| per seed 0-4:
#   Llama: 0.04%, 42%, 1.2%, 0.8%, 2.9%  (median 1.2%)
#   Qwen3: 1.1%, 43%, 21%, 1.1%, 3.6%    (median 3.6%)
# Seed 1 loses ~0.09 of a ~0.20 logit in both: a real leak of the softmax rule, not a small denominator.
MEDIAN_GAP_TOL = 0.05
SEEDS = range(5)


def _seeded_inputs(seed):
    ids = torch.randint(3, 100, (1, 8), generator=torch.Generator().manual_seed(100 + seed))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


@pytest.fixture(autouse=True)
def _no_lxt_patch_leaks():
    yield
    leaked = sorted({x for fam in ("bert", "gpt2", "llama") for x in _lxt_leftovers(_tiny(fam)[0])})
    assert leaked == [], f"LXT patches leaked out of this test: {leaked}"


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_lrp_conserves_on_bias_free_models(family):
    gaps = []
    for seed in SEEDS:
        model, task = _tiny(family, seed=seed)
        raw = _run(model, task, LRPMethod(), inputs=_seeded_inputs(seed))
        total = float(raw.values.float().sum())
        assert math.isclose(raw.metadata["relevance_sum"], total, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isfinite(raw.metadata["conservation_gap"])
        gaps.append(abs(raw.metadata["conservation_gap"]))
    median = sorted(gaps)[len(gaps) // 2]
    assert median <= MEDIAN_GAP_TOL, (
        f"{family}: median gap {median:.1%}; per seed " + ", ".join(f"{g:.1%}" for g in gaps))


@pytest.mark.parametrize("family", ["gpt2", "bert"])
def test_lrp_reports_conservation_gap_on_models_with_biases(family):
    model, task = _tiny(family)
    raw = _run(model, task, LRPMethod())
    assert math.isfinite(raw.metadata["conservation_gap"])
    assert math.isfinite(raw.metadata["relevance_sum"])


@pytest.mark.parametrize("family", ["llama", "gpt2", "bert"])
def test_lrp_second_call_matches_first(family):
    """The patch is removed after each call and put back on the next one: the scores must not change."""
    model, task = _tiny(family)
    method = LRPMethod()
    first = _run(model, task, method)
    assert _lxt_leftovers(model) == []
    second = _run(model, task, method)
    torch.testing.assert_close(second.values, first.values)
