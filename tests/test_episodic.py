"""Event boundaries, bounded lookahead and atomic publication in Flat."""
from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language import episodic as ep
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


@pytest.fixture
def core():
    axis = torch.eye(64, dtype=torch.float64)
    axis[2] = -axis[1]
    ids = {"alpha": 4, "beta": 5, "is": 10, "new": 11, "other": 12,
           "p": 1, "q": 2, "r": 3, "noise": 7, ",": 13,
           "in": 14, "hill": 15, "lake": 16, "north": 17}
    return SimpleNamespace(
        learning_enabled=True, online_learning_enabled=True,
        external_online_learning_allowed=True, _evaluation_depth=0,
        vsa_encoder=SimpleNamespace(project_token_to_cortex=lambda i: axis[i]),
        encode_text=lambda s: [ids[w] for w in s.replace(",", " , ").split()],
        clause_content_ids=lambda seq: [i for i in seq if i not in (10, 13)],
        decode_token=lambda i: "," if i == 13 else " x",
        multiscale_basis=axis[[1, 3]], reciprocal_context=axis[10])


feed = Flat.observe_episodic_stream


def visit(t, owner, token=0, sign=1):
    return ep.Visit(t, owner, (token,) if token else (), torch.tensor([float(sign)]))


def test_return_to_context_in_reverse_order_and_split_words(core):
    text = ("in north hill, alpha is new p. in north lake, alpha is other p. "
            "in north lake, alpha is p!" + "noise?" * 20 + "in north hill, alpha is q")
    split = SimpleNamespace(**vars(core))
    ref = feed(core, text, final=True)
    actual = []
    for c in text:
        receipt = feed(split, c)
        assert not receipt["batches"] and not hasattr(split, "operator_memory")
        actual.extend(receipt["events"])
    end = feed(split, "", final=True)
    assert actual + end["events"] == ref["events"]
    assert end["batches"] == ref["batches"]
    batch, = end["batches"]
    assert [g["pairs"] for g in batch["episodes"]] == [[[1, 24]], [[2, 3]]]
    assert split.operator_memory == core.operator_memory == {
        "version": 1, "rows": [[[12], 1, 1.], [[11], 1, -1.]]}
    assert not hasattr(split, "external_operator_stream")


def test_context_collision_and_orthogonal_axis_do_not_learn(core):
    r = feed(core, "hill, alpha is new p. hill, alpha is q. hill, alpha is p."
             "lake, alpha is new p. lake, alpha is r.", final=True)
    b, = r["batches"]
    assert all(g["status"] == "unresolved" for g in b["episodes"])
    assert b["discarded"] == [1, 2, 3, 4, 5]
    assert not hasattr(core, "operator_memory")


def test_boundary_on_repeat_and_pause():
    obs = [visit(1, 1, 11), visit(2, 1), visit(3, 2), visit(4, 2, 11),
           visit(12, 1), visit(13, 1, 11), visit(30, 2), visit(31, 2, 11)]
    pairs, info = ep.plan(obs)
    assert len(pairs) == 4
    assert [s["pairs"] for s in info["episodes"]] == [
        [[1, 2], [4, 3]], [[13, 12]], [[31, 30]]]


def test_short_repeat_causes_boundary_even_without_pause():
    rows = [v for i in range(4) for v in (
        visit(4*i+1, 1, 11), visit(4*i+2, 2), visit(4*i+3, 1), visit(4*i+4, 2, 12))]
    pairs, report = ep.plan(rows)
    assert len(pairs) == 8 and len(report["episodes"]) == 4
    assert all(len(s["pairs"]) == 2 for s in report["episodes"])


def test_same_owner_rivals_and_isolated_pair_in_crowd():
    rows = [visit(1, 1, 11), visit(2, 1), visit(3, 2, 11), visit(4, 2, 12),
            visit(5, 2), visit(6, 3)]
    pairs, report = ep.plan(rows)
    assert not pairs and report["episodes"][0]["status"] == "isolated"
    assert not ep.plan(rows[2:])[0]


def test_sparse_and_dense_horizons_and_fragmentation():
    a = visit(1, 1, 11)
    assert ep.plan([a, visit(9, 1)])[0]
    assert not ep.plan([a, visit(10, 1)])[0]
    assert ep._align([a, visit(17, 1)])
    assert not ep._align([a, visit(18, 1)])
    pairs, info = ep.plan([a, visit(2, 1)] + [visit(i, 1) for i in range(3, 9)])
    assert not pairs and info["coverage"] == .25
    assert info["episodes"][0]["status"] == "fragmented"


@pytest.mark.parametrize("heads,signs,swap", [
    ([2, 3, 4], [-1, -1, -1], True),
    ([2, 3, 4], [-1, -1, 1], False),
    ([2, 2, 3], [-1, -1, -1], False),
    ([1, 2, 3], [-1, -1, -1], False),
])
def test_revision_requires_consensus_across_other_owners(heads, signs, swap):
    pairs = {1: [(visit(1, 1, 11), visit(2, 1)), (visit(3, 1, 12), visit(4, 1, sign=-1))]}
    for i, (h, s) in enumerate(zip(heads, signs, strict=True)):
        pairs.setdefault(h, []).append((visit(30+i*2, h, 11), visit(31+i*2, h, sign=s)))
    assert bool(ep._revise(pairs)) == swap
    assert [b.at for _, b in pairs[1][:2]] == ([4, 2] if swap else [2, 4])


def test_window_overlap_no_reuse_across_commits(core):
    # The first pair crosses the cutoff, the second crosses the window.
    prefix = "noise?" * 95 + "alpha is new p. alpha is q." + "noise?" * 30 + "beta is new q."
    r = feed(core, prefix)
    b, = r["batches"]
    assert b["cutoff"] == 96 and b["retained"] == [128]
    assert [(w["claim"], w["fact"]) for w in b["writes"]] == [(96, 97)]
    s = feed(core, "beta is p." + "noise?" * 95)
    assert s["clock"] == 224
    assert s["batches"][0]["retained"] == []
    assert not feed(core, "", final=True)["batches"]
    assert core.operator_memory["rows"] == [[[11], 2, -1.]]


def test_bad_chunk_rolls_back_even_after_internal_commit(core):
    feed(core, "alpha is new p.")
    with pytest.raises(KeyError):
        feed(core, "alpha is q." + "noise?" * 126 + "bogus.", final=True)
    assert core.external_operator_stream.clock == 1
    assert not hasattr(core, "operator_memory")
    feed(core, "alpha is q.", final=True)
    assert core.operator_memory["rows"] == [[[11], 1, -1.]]


def test_switch_requires_finalization_and_disable_flushes(core):
    feed(core, "alpha is new p. alph")
    with pytest.raises(ValueError):
        Flat.observe_operator_stream(core, "a is q.")
    with pytest.raises(ValueError):
        feed(core, "", revise=False)
    Flat.configure_online_learning(core, enabled=False)
    assert not hasattr(core, "external_operator_stream")
    with pytest.raises(RuntimeError):
        feed(core, "alpha is q.")
    Flat.configure_online_learning(core, enabled=True)
    Flat.observe_operator_stream(core, "alpha is q.")
    with pytest.raises(ValueError):
        feed(core, "alpha is new p.")


@pytest.mark.parametrize("k,v", [("_evaluation_depth", 1), ("learning_enabled", False),
                                 ("online_learning_enabled", False),
                                 ("external_online_learning_allowed", False)])
def test_eval_cannot_advance_clock_or_flush(core, k, v):
    feed(core, "alpha is new p.")
    setattr(core, k, v)
    with pytest.raises(RuntimeError):
        feed(core, "alpha is q.", final=True)
    assert core.external_operator_stream.clock == 1
    assert not hasattr(core, "operator_memory")


def test_oversize_unit_and_types(core):
    for text, opts in [(b"", {}), ("", {"final": 1}), ("", {"revise": 0})]:
        with pytest.raises(TypeError):
            feed(core, text, **opts)
    r = feed(core, "x" * 257 + "alpha is new p. alpha is q.", final=True)
    assert [e["status"] for e in r["events"]] == ["overflow", "stored"]
    assert not hasattr(core, "operator_memory")
