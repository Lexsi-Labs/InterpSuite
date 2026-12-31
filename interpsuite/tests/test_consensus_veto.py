"""
consensus(strategy='veto' / 'strict', rank_scope='global').

'veto'   = max over methods of the normalized rank: one method ranking a neuron high keeps it.
'strict' = min over methods: important only if every method ranks it high.
rank_scope='global' ranks all layers' neurons together (the llm_pruning experiments' global Consensus).
"""
import pytest
import torch

from interpsuite.core.output import RawOutput
from interpsuite.multi.bundle import MultiMethodBundle
from interpsuite.multi.consensus import _average_ranks, _ranks_from_scores, consensus


def _bundle(*score_dicts):
    names = [f"m{i}" for i in range(len(score_dicts))]
    raws = [RawOutput(values=None, method_name=n, target_scalar_value=None, metadata={}) for n in names]
    return MultiMethodBundle(raw_outputs=raws, neuron_scores_per_method=list(score_dicts), method_names=names)


def test_veto_keeps_a_neuron_that_one_method_ranks_top():
    # n0: top for A, bottom for B; n1: middle for both; n2: bottom for A, top for B
    b = _bundle({"l": torch.tensor([10.0, 5.0, 1.0])}, {"l": torch.tensor([1.0, 5.0, 10.0])})
    veto = consensus(b, "veto")["l"]
    strict = consensus(b, "strict")["l"]
    mean = consensus(b, "rank_mean")["l"]
    torch.testing.assert_close(veto, torch.tensor([1.0, 2 / 3, 1.0]))
    torch.testing.assert_close(strict, torch.tensor([1 / 3, 2 / 3, 1 / 3]))
    assert torch.allclose(mean, mean[0].expand(3))            # averaging cannot tell the three apart
    assert int(veto.argmin()) == 1                           # veto prunes the "nobody's favourite" neuron first
    assert int(strict.argmax()) == 1                         # strict calls only the agreed-on neuron important


def test_veto_bottom_set_is_where_every_method_ranks_low():
    g = torch.Generator().manual_seed(0)
    a, c = torch.rand(400, generator=g), torch.rand(400, generator=g)
    veto = consensus(_bundle({"l": a}, {"l": c}), "veto")["l"]
    na = (400 - _average_ranks(a) + 1) / 400
    nc = (400 - _average_ranks(c) + 1) / 400
    # pruning everything with veto score <= t removes exactly the neurons BOTH methods put at or below t
    for t in (0.1, 0.3, 0.5, 0.8):
        assert torch.equal(veto <= t, (na <= t) & (nc <= t))


def test_average_ranks_matches_the_loop_version_with_ties():
    row = torch.tensor([3.0, 1.0, 3.0, 2.0, 1.0, 1.0, 5.0])
    torch.testing.assert_close(_average_ranks(row), _ranks_from_scores(row[None])[0])


def test_global_scope_ranks_across_layers():
    # layer "a" holds the 2 biggest scores of both methods; per-layer ranking cannot see that
    s1 = {"a": torch.tensor([9.0, 8.0]), "b": torch.tensor([1.0, 2.0, 3.0])}
    s2 = {"a": torch.tensor([7.0, 9.0]), "b": torch.tensor([3.0, 2.0, 1.0])}
    b = _bundle(s1, s2)
    g = consensus(b, "rank_mean", rank_scope="global")       # 5 neurons ranked together
    torch.testing.assert_close(g["a"], torch.tensor([0.9, 0.9]))
    torch.testing.assert_close(g["b"], torch.tensor([0.4, 0.4, 0.4]))
    lay = consensus(b, "rank_mean")                           # each layer ranked on its own
    torch.testing.assert_close(lay["a"], torch.tensor([0.75, 0.75]))
    torch.testing.assert_close(lay["b"], torch.tensor([2 / 3, 2 / 3, 2 / 3]))


def test_global_rank_mean_equals_llm_pruning_consensus_2():
    """The experiments' compute_consensus_2_importance: mean of (argsort(argsort(x)) + 1) / N over two methods."""
    g = torch.Generator().manual_seed(1)
    s1 = {"a": torch.rand(50, generator=g), "b": torch.rand(70, generator=g)}
    s2 = {"a": torch.rand(50, generator=g), "b": torch.rand(70, generator=g)}
    ours = consensus(_bundle(s1, s2), "rank_mean", rank_scope="global")
    f1, f2 = torch.cat([s1["a"], s1["b"]]), torch.cat([s2["a"], s2["b"]])
    N = 120
    ref = ((torch.argsort(torch.argsort(f1)).float() + 1) / N + (torch.argsort(torch.argsort(f2)).float() + 1) / N) / 2
    torch.testing.assert_close(torch.cat([ours["a"], ours["b"]]), ref)


def test_global_veto_and_strict_shapes_and_bounds():
    g = torch.Generator().manual_seed(2)
    s = [{"a": torch.rand(10, generator=g), "b": torch.rand(4, 3, generator=g)} for _ in range(3)]
    for strat in ("veto", "strict", "borda"):
        out = consensus(_bundle(*s), strat, rank_scope="global")
        assert out["a"].shape == (10,) and out["b"].shape == (12,)
    v = consensus(_bundle(*s), "veto", rank_scope="global")
    st = consensus(_bundle(*s), "strict", rank_scope="global")
    for k in ("a", "b"):
        assert (v[k] >= st[k]).all() and (v[k] <= 1).all() and (st[k] > 0).all()


def test_bad_arguments_raise():
    b = _bundle({"l": torch.tensor([1.0, 2.0])}, {"l": torch.tensor([2.0, 1.0])})
    with pytest.raises(ValueError):
        consensus(b, "median")
    with pytest.raises(ValueError):
        consensus(b, "veto", rank_scope="model")
