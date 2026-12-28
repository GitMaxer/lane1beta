"""Finite controller state, selected-only probe receipts and native controls."""
import pytest
import torch

from tools.probes.zano_research_criticality_b0481df.matched_metaplasticity import Selector, RemapBook, Consensus
from tools.probes.zano_research_criticality_b0481df.matched_delayed_learning import qualify, MATCH, META_MODES


def test_selected_only_finite_probe_and_invalid_receipt():
    s=Selector()
    with pytest.raises(ValueError):
        s.choose(ticks=0,first_gain=.9,late_gain=.4)
    for i in range(100):
        c=s.choose(ticks=12,first_gain=.9,late_gain=.4)
        with pytest.raises(ValueError):
            s.choose(ticks=12,first_gain=.9,late_gain=.4)
        if c.probe:
            utility={"history":0.,"dual":.1,"history_chemical":.5,"dual_chemical":.2}[c.arm]
            with pytest.raises(ValueError):
                s.complete(c)
            s.complete(c,utility)
        else:
            with pytest.raises(ValueError):
                s.complete(c,1.)
            s.complete(c)
        with pytest.raises(ValueError):
            s.complete(c,0.)
    e=s.report()["contexts"]["0:1"]
    assert e["probes"]==32
    assert sum(e["counts"].values())==32
    assert e["incumbent"]=="history_chemical"
    assert sum(s.report()["selected"].values())==100
    c=s.choose(ticks=4,first_gain=.5,late_gain=.5)
    assert c.arm=="history"
    s.complete(c)
    assert len(s.report()["contexts"])==2


def test_remap_requires_repeated_challenge_and_bounded_lru():
    r=RemapBook()
    k=(0,2)
    assert r.strength(k,0,.2)==(.2,"normal")
    assert r.strength(k,1,.2)==(.03,"challenge")
    assert r.strength(k,0,.2)==(.2,"normal")
    assert r.confirmed==0
    assert r.strength(k,1,.2)==(.03,"challenge")
    assert r.strength(k,1,.2)==(0.,"confirmed")
    assert r.confirmed==1
    assert r.strength(k,1,.2)==(.03,"lease")
    assert r.strength(k,1,.2)==(.03,"lease")
    assert r.strength(k,1,.2)==(.2,"normal")
    for zone in range(2):
        for source in range(18):
            r.strength((zone,source),1,.2)
    assert len(r.keys)==32


def test_consensus_is_actual_stored_delta_and_only_zonal():
    b=torch.tensor([[[.5,.5]]])
    a=torch.tensor([[[.625,.375]]])
    c=Consensus(b)
    trace=(torch.ones_like(b),torch.ones(1,2))
    t=torch.tensor([[[0,1]]])
    credit=torch.tensor([-.6,.6])
    untouched=c.protect(trace,t,credit,.8)
    assert torch.equal(untouched[0],trace[0])
    c.observe_actual(b,a)
    opposed=c.protect(trace,t,credit,.8)
    assert bool((opposed[0]<trace[0]).all())
    assert torch.equal(opposed[1],trace[1])
    agree=c.protect(trace,t,-credit,.8)
    assert torch.equal(agree[0],trace[0])


def test_native_selected_probe_budget_and_exact_matching():
    n=torch.get_num_threads();torch.set_num_threads(1)
    try:
        r=qualify(seed=4703,regime="reliable",repeats=2,adaptive_panel=True)
    finally:
        torch.set_num_threads(n)
    assert r["adaptive_panel"] and r["zero_matched_visits"]==0
    for v in r["receipts"]:
        paid=[v["arms"][m]["paid"] for m in MATCH+META_MODES]
        assert len({x["actual_l1"] for x in paid})==1
        assert len({x["disposable_atp_debit"] for x in paid})==1
        for m in ("adaptive_no_protection","adaptive_full"):
            meta=v["arms"][m]["meta"]
            assert 0<=meta["probe_calls"]<=3
            assert (meta["utility"] is None)==(meta["probe_calls"]==0)
            assert meta["selected"] in ("history","dual","history_chemical","dual_chemical")
    for m in ("adaptive_no_protection","adaptive_full"):
        report=r["meta"][m]
        cells=report["selector"]["contexts"]
        assert report["probe_calls"]<=3*sum(v["probes"] for v in cells.values())
        assert all(v["probes"]<=32 and sum(v["counts"].values())==v["probes"] for v in cells.values())
        assert report["retained_anchors"]<=16
