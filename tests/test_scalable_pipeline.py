from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import tools.scalable_learning as io
import tools.scalable_reduce as reduce


def test_distributed_receipts_reassemble_in_physical_order():
    parts = [{"b":(0,1,6,9,"bb")},{"a":(0,0,0,6,"aa")}]
    assert reduce.verify_chain(["a","b"],parts,{"a":"aa"})=={"a":"aa","b":"bb"}
    for bad in ([parts[0],parts[0]],parts+parts,[parts[1]], [{"b":(0,1,5,9,"bb")},parts[1]]):
        with pytest.raises(ValueError):
            reduce.verify_chain(["a","b"],bad,{})
    for prev in ({"a":"other"},{"a":"aa","b":"bb"}):
        with pytest.raises(ValueError):
            reduce.verify_chain(["a","b"],parts,prev)


def test_episodes_cover_long_answer_without_duplicate_eos():
    class Core:
        eos_token_id = 99

        def encode_text(self, _text):
            return [1, 2, 3, 4, 5]

        def decode_tokens(self, ids):
            return ",".join(map(str, ids))

    row = SimpleNamespace(answer="answer", prompt="question", cursor=20)
    got = list(io.episodes(Core(), row, 2))
    assert [tokens for _, tokens in got] == [[1, 2], [3, 4], [5, 99]]
    assert got[0][0] == "question"
    assert got[1][0] == "question\n1,2"
    assert got[2][0] == "question\n3,4"
    assert sum(len(tokens) - (tokens[-1] == 99) for _, tokens in got) == 5


def _shard():
    group = "0000000000000001" + "0000000000000002"
    basis={"features": 2,"vocab":io.key([10,11])}
    plan = {"representation": io.key(basis), "split": "train", "world": 2}
    return {
        "plan": plan, "basis": basis, "ids": [10, 11], "rank": 0,
        "index": 0, "start": 0, "cursor": 8,
        "x": torch.zeros((3, 2)), "y": torch.tensor([10, 11, 10]),
        "fresh": torch.tensor([True, False, True]),
        "ticks": torch.tensor([[1, 1, 1, 1, 1], [2, 2, 1, 0, 0], [3, 3, 1, 1, 1]]),
        "receipts": [(group, 8, 0, 0, 3)],
    }, plan


def test_validate_accepts_minimal_contiguous_owned_shard():
    shard, plan = _shard()
    reduce.validate(shard, plan, 0, 0, 0, io.key)


@pytest.mark.parametrize("change", ["gap", "owner"])
def test_validate_rejects_gap_or_wrong_group_owner(change):
    shard, plan = _shard()
    if change == "gap":
        shard["start"] = 1
    else:
        shard["receipts"] = [("0000000000000001" + "0000000000000003", 8, 0, 0, 3)]
    with pytest.raises(ValueError):
        reduce.validate(shard, plan, 0, 0, 0, io.key)


def test_transition_mask_excludes_cross_receipt_edge_and_silent_position():
    group = "0123456789abcdef" + "0000000000000001"
    shard = {
        "y": torch.tensor([1, 2, 1, 2, 3]),
        "fresh": torch.tensor([True, True, True, False, True]),
        "receipts": [(group, 1, 0, 0, 2), (group, 2, 0, 2, 5)],
    }
    mask = reduce.transition_mask(shard, {1})
    assert mask.tolist() == [False, True, False, False, True]


def test_unpack_expands_shared_unseen_column_for_new_vocabulary_ids():
    model = {
        "format": "zsl-1", "ids": [10, 11, 12], "basis": {"features": 2},
        "active": torch.tensor([1]), "W": torch.tensor([[2.0], [3.0]]),
        "counts": torch.tensor([1]),
        "unseen": torch.tensor([[7.0], [8.0]]),
    }
    weights = reduce.unpack(model, torch.device("cpu"))
    assert weights.shape == (2, 3)
    assert torch.equal(weights[:, 0], torch.tensor([7.0, 8.0]))
    assert torch.equal(weights[:, 1], torch.tensor([2.0, 3.0]))
    assert torch.equal(weights[:, 2], torch.tensor([7.0, 8.0]))


def test_rebased_weights_are_bound_to_live_parents_and_exact_representation():
    state=dict(format="zsl-rebase-1",parent="live",fit="fit",basis={"features":1},
               ids=[3,8,2],tick=32,counts=torch.tensor([1]),active=torch.tensor([1]),
               W=torch.tensor([[1.]]),unseen=torch.tensor([[-.5]]))
    args=("live","fit",state["basis"],32,state["ids"])
    w=reduce.rebase_weights(state,*args)
    assert torch.equal(w,torch.tensor([[-.5,1.,-.5]]))
    for k in ("parent","fit","basis","tick","ids","format"):
        with pytest.raises(ValueError):
            reduce.rebase_weights(dict(state,**{k:"changed"}),*args)
    with pytest.raises(ValueError):
        reduce.rebase_weights(dict(state,active=torch.tensor([-1])),*args)
