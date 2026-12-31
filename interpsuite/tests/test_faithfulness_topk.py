"""
Comprehensiveness / sufficiency (ERASER top-k definition, keys *_topk) must depend on the attribution.
The keys "comprehensiveness" / "sufficiency" keep their original meaning (100% deleted / inserted).

Toy "bag of words" classifier where we KNOW which token matters: token 5 pushes the score of class 1 up by 4,
every other token by ~0.1. A good attribution ranks token 5 first, a bad one ranks it last.
"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from interpsuite.evaluation.faithfulness import ERASER_BINS, FaithfulnessMetrics, _n_top


class BagOfWords(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        w = torch.randn(20, 2, generator=g) * 0.1
        w[5] = torch.tensor([0.0, 4.0])          # the one important token
        w[0] = 0.0                               # pad token contributes nothing
        self.w = nn.Parameter(w)

    def forward(self, input_ids, attention_mask=None):
        m = torch.ones_like(input_ids, dtype=torch.float) if attention_mask is None else attention_mask.float()
        return (self.w[input_ids] * m.unsqueeze(-1)).sum(1)


@pytest.fixture
def setup():
    model = BagOfWords().eval()
    ids = torch.tensor([[3, 7, 9, 5, 11, 12, 13, 14, 15, 16]])           # token 5 at position 3
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    good = np.full(10, 0.1); good[3] = 1.0                                # ranks position 3 first
    bad = np.full(10, 1.0); bad[3] = 0.0                                  # ranks position 3 last
    return model, inputs, good, bad


def test_comprehensiveness_rewards_the_right_token(setup):
    model, inputs, good, bad = setup
    g = FaithfulnessMetrics.deletion_curve(model, inputs, good, seed=0)
    b = FaithfulnessMetrics.deletion_curve(model, inputs, bad, seed=0)
    assert g["comprehensiveness_topk"] > b["comprehensiveness_topk"] + 0.3   # higher = better
    # the original key (drop after deleting 100%) cannot tell them apart: every method deletes the same tokens
    assert g["comprehensiveness"] == pytest.approx(b["comprehensiveness"])
    assert g["comprehensiveness"] == pytest.approx(g["original_confidence"] - g["confidences"][-1])


def test_sufficiency_rewards_the_right_token(setup):
    model, inputs, good, bad = setup
    g = FaithfulnessMetrics.insertion_curve(model, inputs, good, seed=0)
    b = FaithfulnessMetrics.insertion_curve(model, inputs, bad, seed=0)
    assert g["sufficiency_topk"] < b["sufficiency_topk"] - 0.3             # lower = better
    # the original key (confidence with 100% inserted) is the same for every method
    assert g["sufficiency"] == pytest.approx(b["sufficiency"])
    assert g["sufficiency"] == pytest.approx(g["confidences"][-1])


def test_bins_and_curve_unchanged(setup):
    model, inputs, good, _ = setup
    d = FaithfulnessMetrics.deletion_curve(model, inputs, good, seed=0)
    assert list(d["comprehensiveness_topk_bins"]) == list(ERASER_BINS)
    assert d["comprehensiveness_topk"] == pytest.approx(np.mean(list(d["comprehensiveness_topk_bins"].values())))
    assert len(d["confidences"]) == 11 and d["deletion_fractions"][-1] == 1.0     # full deletion curve and AUC
    assert [_n_top(k, 10) for k in ERASER_BINS] == [1, 1, 1, 2, 5]
    assert _n_top(0.5, 1) == 1


def _with_counter_evidence():
    """Token 5 supports class 1 (+4), token 6 argues against it (-3); every other token barely matters."""
    model = BagOfWords().eval()
    with torch.no_grad():
        model.w[6] = torch.tensor([0.0, -3.0])
    ids = torch.tensor([[3, 7, 9, 5, 11, 6, 13, 14, 15, 16]])           # token 5 at position 3, token 6 at 5
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    rel = np.full(10, 0.05); rel[3] = 4.0; rel[5] = -3.0                  # an exact signed attribution
    return model, inputs, rel


def test_signed_ranking_deletes_supporting_evidence_first():
    model, inputs, rel = _with_counter_evidence()
    a = FaithfulnessMetrics.deletion_curve(model, inputs, rel, seed=0)                    # default: by |score|
    s = FaithfulnessMetrics.deletion_curve(model, inputs, rel, seed=0, ranking="signed")
    assert a["ranking"] == "abs" and s["ranking"] == "signed"
    # by |score| the counter-evidence token is deleted second, which RAISES confidence; signed deletes it last
    assert s["comprehensiveness_topk"] > a["comprehensiveness_topk"] + 0.1
    si = FaithfulnessMetrics.insertion_curve(model, inputs, rel, seed=0, ranking="signed")
    ai = FaithfulnessMetrics.insertion_curve(model, inputs, rel, seed=0)
    assert si["sufficiency_topk"] < ai["sufficiency_topk"]


def test_signed_ranking_equals_abs_ranking_of_shifted_scores():
    """ranking='signed' == shift the scores so the minimum is 0, then rank by |score|."""
    model, inputs, rel = _with_counter_evidence()
    s = FaithfulnessMetrics.deletion_curve(model, inputs, rel, seed=0, ranking="signed")
    t = FaithfulnessMetrics.deletion_curve(model, inputs, rel - rel.min(), seed=0)
    assert s["confidences"] == t["confidences"] and s["comprehensiveness_topk"] == t["comprehensiveness_topk"]


def test_ranking_is_the_same_for_nonnegative_scores_and_rejects_bad_values(setup):
    model, inputs, good, _ = setup                                         # all scores >= 0, like Saliency
    a = FaithfulnessMetrics.deletion_curve(model, inputs, good, seed=0)
    s = FaithfulnessMetrics.deletion_curve(model, inputs, good, seed=0, ranking="signed")
    assert a["confidences"] == s["confidences"]
    for bad in ("Signed", "positive", None):
        with pytest.raises(ValueError):
            FaithfulnessMetrics.deletion_curve(model, inputs, good, seed=0, ranking=bad)
        with pytest.raises(ValueError):
            FaithfulnessMetrics.insertion_curve(model, inputs, good, seed=0, ranking=bad)


def test_vision_still_works():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 2, 3, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()
    inputs = {"pixel_values": torch.randn(1, 3, 8, 8)}
    rel = np.random.default_rng(0).random((8, 8))
    d = FaithfulnessMetrics.deletion_curve(model, inputs, rel, seed=0)
    i = FaithfulnessMetrics.insertion_curve(model, inputs, rel, seed=0)
    assert np.isfinite(d["comprehensiveness_topk"]) and np.isfinite(i["sufficiency_topk"])
    signed_map = np.random.default_rng(1).normal(size=(3, 8, 8))           # (C, H, W), signed
    ds = FaithfulnessMetrics.deletion_curve(model, inputs, signed_map, seed=0, ranking="signed")
    assert np.isfinite(ds["comprehensiveness_topk"]) and ds["ranking"] == "signed"


def test_evaluation_config_passes_ranking_and_bins(setup):
    """ranking and topk_bins are reachable from the evaluation config (run_metrics / YAML), not only directly."""
    from types import SimpleNamespace
    from interpsuite.evaluation.run_metrics import run_evaluation
    from interpsuite.evaluation.task_policy import allowed_faithfulness_keys
    model, inputs, good, _ = setup
    canonical = SimpleNamespace(values=torch.tensor(good, dtype=torch.float32), feature_space="token")
    cfg = {"faithfulness": {"deletion_curve": True, "insertion_curve": True,
                            "ranking": "signed", "topk_bins": [0.1, 0.5]}}
    m = run_evaluation({"raw": None, "canonical": canonical}, model, inputs, "text-classification", cfg)
    m = m["faithfulness"]
    assert m["deletion_curve"]["ranking"] == "signed"
    assert list(m["deletion_curve"]["comprehensiveness_topk_bins"]) == [0.1, 0.5]
    assert list(m["insertion_curve"]["sufficiency_topk_bins"]) == [0.1, 0.5]
    assert {"ranking", "topk_bins"} <= set(allowed_faithfulness_keys("text-classification"))

class _LinearImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(2, 3, 6, 6, generator=torch.Generator().manual_seed(1)))

    def forward(self, pixel_values):
        return torch.einsum("bchw,kchw->bk", pixel_values, self.w)


def test_signed_ranking_ranks_the_signed_view_of_image_gradients():
    """Gradient x Input on an image: canonical.values is a magnitude, so ranking='signed' must use view('signed')."""
    from interpsuite import ExplanationRun, GradientXInput, LogitTarget, Saliency
    from interpsuite.evaluation.run_metrics import run_evaluation
    model = _LinearImage().eval()
    inputs = {"pixel_values": torch.randn(1, 3, 6, 6, generator=torch.Generator().manual_seed(2))}
    faith = {"deletion_curve": True, "insertion_curve": True, "ranking": "signed",
             "deletion_steps": 4, "insertion_steps": 4}

    def run(method):
        return ExplanationRun(model, inputs, target_spec=LogitTarget(class_idx=1), method=method,
                              task_type="image-classification", seed=0).execute()

    res = run(GradientXInput())
    canonical = res["canonical"]
    assert canonical.provenance["default_view"] == "magnitude"
    m = run_evaluation(res, model, inputs, "image-classification", {"faithfulness": faith})["faithfulness"]
    assert m["deletion_curve"]["status"] == "ok" and m["deletion_curve"]["ranking_view"] == "signed"
    assert m["insertion_curve"]["ranking_view"] == "signed"
    ref = FaithfulnessMetrics.deletion_curve(model, inputs, canonical.view("signed"), steps=4, ranking="signed")
    assert m["deletion_curve"]["confidences"] == pytest.approx(ref["confidences"])
    m_abs = run_evaluation(res, model, inputs, "image-classification",
                           {"faithfulness": {**faith, "ranking": "abs"}})["faithfulness"]
    assert m_abs["deletion_curve"]["ranking_view"] == "magnitude"
    # Saliency has no sign: its magnitude is ranked, and the result says so
    m_sal = run_evaluation(run(Saliency()), model, inputs, "image-classification",
                           {"faithfulness": faith})["faithfulness"]
    assert m_sal["deletion_curve"]["ranking_view"] == "magnitude"
