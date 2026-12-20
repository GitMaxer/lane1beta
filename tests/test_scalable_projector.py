"""Contracts for the scalable batched LocalProjector API."""

from types import SimpleNamespace

import pytest
import torch

from ziwago.cognition.language.local_projector import LocalProjector


IDS = (17, 29, 43)


def _loop(width, ids=IDS):
    return SimpleNamespace(
        d_features=width, token_ids=list(ids),
        w_projector=torch.zeros(width, len(ids)),
    )


def _data():
    x = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., .5], [.5, -1.]])
    y = torch.tensor([17, 29, 43, 17, 29])
    return x, y


@pytest.mark.parametrize("ids", [(17,29,43), (17,5,29,1000,43,2)])
def test_folded_solver_matches_every_column_including_unsupported(ids):
    p = LocalProjector(2,ids)
    x,y = _data()
    p.observe_batch(x, y, torch.ones(len(y),dtype=torch.bool))
    full = _loop(2,ids)
    p.commit(full,require_full_support=False)
    idx,w,common = p.solve_support(block_size=2)
    assert idx.tolist() == [i for i,t in enumerate(ids) if t in IDS]
    decoded = common.expand(-1,len(ids)).clone()
    decoded[:,idx] = w
    torch.testing.assert_close(decoded,full.w_projector,rtol=1e-6,atol=1e-7)


def test_observe_batch_matches_sequential_and_commit_is_streaming():
    x, y = _data()
    seq, bat = LocalProjector(2, IDS), LocalProjector(2, IDS)
    loop = _loop(2)
    loop.last_spike_nonzero = True
    for xi, yi in zip(x, y):
        loop.last_features = xi
        assert seq.observe(loop, int(yi))
    assert bat.observe_batch(x, y, torch.ones(len(y), dtype=torch.bool)) == len(y)
    a, b = _loop(2), _loop(2)
    seq.commit(a)
    bat.commit(b, block_size=2)
    torch.testing.assert_close(b.w_projector, a.w_projector)
    assert bat.counts.tolist() == seq.counts.tolist()


def test_validation_is_atomic_and_nonfresh_rows_are_ignored():
    p = LocalProjector(2, IDS)
    x, y = _data()
    x[0] = 0
    x[1, 0] = float("nan")
    assert p.observe_batch(x, y, torch.zeros(len(y), dtype=torch.bool)) == 0
    before = p.state_dict()
    fresh = torch.tensor([True, False, False, False, False])
    with pytest.raises(ValueError):
        p.observe_batch(x, y, fresh)
    for k in ("gram", "cross", "counts"):
        assert torch.equal(p.state_dict()[k], before[k])
    x, y = _data()
    y[0] = 999
    with pytest.raises(ValueError):
        p.observe_batch(x, y, torch.ones(len(y), dtype=torch.bool))


def test_repeated_ids_orientation_no_grad_and_resume_extension():
    x = torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 2.]])
    y = torch.tensor([17, 29, 17, 29])
    p = LocalProjector(2, IDS)
    with torch.enable_grad():
        assert p.observe_batch(x.requires_grad_(), y, torch.ones(4, dtype=torch.bool)) == 4
    assert p.gram.shape == (2, 2) and p.cross.shape == (2, 3)
    assert not p.gram.requires_grad and not p.cross.requires_grad
    assert p.counts.tolist() == [2, 2, 0]
    with pytest.raises(ValueError):
        LocalProjector.resume(_loop(2), p.state_dict())
    p2 = p
    x3, y3 = _data()
    assert p2.observe_batch(x3, y3, torch.ones(len(y3), dtype=torch.bool)) == len(y3)
    extended = _loop(2, (*IDS, 71))
    # Historical support needs every old column and at least one observation
    # for the appended token before commit.
    state = p2.state_dict()
    p3 = LocalProjector.resume(extended, state)
    p3.observe_batch(torch.tensor([[1., 2.]]), torch.tensor([71]), torch.tensor([True]))
    assert p3.cross.shape == (2, 4)
    p3.commit(extended, block_size=1)
    ref = LocalProjector(2, extended.token_ids)
    ref.observe_batch(torch.cat([x,x3,torch.tensor([[1.,2.]])]), torch.cat([y,y3,torch.tensor([71])]),
                      torch.ones(10, dtype=torch.bool))
    expected = _loop(2, extended.token_ids)
    ref.commit(expected)
    torch.testing.assert_close(extended.w_projector,expected.w_projector)
