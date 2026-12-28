"""Small Torch contracts for realized native-footprint admission."""
import numpy as np
import pytest
import torch

from tools.probes.frontier_native_readout_trial import (
    Abstain, NativeFootprint, NAMES,
)
from ziwago.organism.trainer_handoff import data_sha256


def matrices():
    before = {name: torch.zeros(4, 5) for name in NAMES}
    after = {name: x.clone() for name, x in before.items()}
    after[NAMES[0]][0, 0] = .25
    after[NAMES[0]][1, 1] = -.125
    after[NAMES[1]][2, 0] = .5
    after[NAMES[1]][3, 2] = .75
    return before, after


def test_native_exact_stock_zero_and_disjoint_actual_footprint():
    before, after = matrices()
    f = NativeFootprint(before, after, 3, 0)
    assert f.report()["dimension"] == 4
    assert f.report()["coordinates"] == 4
    stock, norm = f.images(f.proposal)
    assert norm == pytest.approx(np.linalg.norm(f.proposal))
    zero, norm = f.images(np.zeros(4))
    assert norm == 0
    for name in NAMES:
        assert data_sha256(stock[name]) == data_sha256(after[name])
        assert data_sha256(zero[name]) == data_sha256(before[name])
    candidate,norm = f.images(np.array([.01,-.02,.03,.04]))
    assert norm == pytest.approx(np.linalg.norm([.01,.02,.03,.04]),rel=1e-6)
    for name in NAMES:
        untouched = after[name] == before[name]
        assert torch.equal(candidate[name][untouched],before[name][untouched])


def test_native_padding_and_no_write_and_nonfinite_refused():
    before, after = matrices()
    after[NAMES[0]][0,4] = 1
    with pytest.raises(Abstain,match="padding"):
        NativeFootprint(before,after,3,0)
    with pytest.raises(Abstain,match="no realized"):
        NativeFootprint(before,before,3,0)
    before,after=matrices()
    after[NAMES[0]][0,1]=float("nan")
    with pytest.raises(Abstain,match="nonfinite"):
        NativeFootprint(before,after,3,0)


def test_native_signed_zero_and_unrepresentable_footprint_refused():
    before, after = matrices()
    after[NAMES[0]][0, 3] = -0.0
    with pytest.raises(Abstain,match="representable"):
        NativeFootprint(before,after,3,0)
