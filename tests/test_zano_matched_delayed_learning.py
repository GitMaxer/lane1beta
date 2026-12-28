"""Actual native learning fixture with exact represented drift/paid controls."""
from fractions import Fraction
from random import Random

import pytest
import torch

from tools.probes.zano_research_criticality_b0481df.matched_delayed_learning import (
    GRID, PRICE, MATCH, _apportion, _schedule, qualify)


@pytest.fixture(autouse=True)
def one_thread():
    before=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_integer_apportion_no_overallocation_deterministic():
    rng=Random(72)
    for _ in range(200):
        caps=[rng.randrange(100) for _ in range(8)]
        target=rng.randrange(1+sum(caps))
        a=_apportion(caps,target)
        assert sum(a)==target
        assert all(0<=x<=cap for x,cap in zip(a,caps))
        assert a==_apportion(caps,target)
    assert _apportion([1,1,1],2)==[1,1,0]
    with pytest.raises(ValueError):
        _apportion([1],2)


def test_noise_schedule_same_inputs_and_truth_balanced_conflicting_labels():
    l,a=_schedule(71,"switching",4)
    other,b=_schedule(71,"noisy_switching",4)
    assert l==other and all(sum(d.values())==3 for d in l)
    assert all(l[0][q]==1-l[1][q] for q in set(l[0])&set(l[1]))
    for x,y in zip(a,b):
        assert {k:v for k,v in vars(x).items() if k!="teaching"}=={
                k:v for k,v in vars(y).items() if k!="teaching"}
    assert any(x.teaching!=y.teaching for x,y in zip(a,b))


def test_actual_matched_native_awake_learning_cut_reverse_and_shams():
    r=qualify(seed=71,regime="reliable",repeats=2)
    assert r["receipt_count"]==24 and r["zero_matched_visits"]==0
    assert r["summary"]["history"]["balanced_accuracy"]>.5
    assert r["summary"]["reverse"]["balanced_accuracy"]<.5
    for m in ("zero","trace_off"):
        assert r["summary"][m]["cumulative_actual_l1"]==0.
        assert r["summary"][m]["balanced_accuracy"]==.5
    for v in r["receipts"]:
        target=v["matched_quanta"]
        expected=Fraction(2*target,GRID)
        for m in MATCH:
            arm=v["arms"][m]
            paid=arm["paid"]
            assert Fraction(paid["actual_l1"])==expected
            assert Fraction(paid["cost"])==Fraction(PRICE)*expected
            assert arm["native"]["bounded_proposal_l1"]<=.035
            assert paid["cost"]<=paid["disposable_atp_debit"]+1e-16
            assert target<=arm["native_grid_capacity"]
            for z in paid["zones"]:
                assert 0<=z["cost"]<=z["debit"]<=z["limit"]
                assert z["after"]>=.2
        for m in ("zero","trace_off"):
            assert v["arms"][m]["paid"]["actual_l1"]==0.
    # Shared labels score the identical native pattern; complementary
    # accuracy survives the remap, ties split half (not order bias).
    for epoch in r["snapshots"].values():
        for m,d in epoch.items():
            assert d["0:0:shared"]["accuracy"]+d["1:0:shared"]["accuracy"]==1.
            assert abs(d["0:0:shared"]["margin"]+d["1:0:shared"]["margin"])<1e-12


@pytest.mark.parametrize("kw",[{"seed":-1},{"repeats":9},{"regime":"unknown"}])
def test_bounded_controls(kw):
    with pytest.raises(ValueError):
        qualify(**kw)
