import torch
import pytest
from ziwago.research.factor_credit_log import FactorCreditLog,witness_singleton,reconstruct
from tools.probes.deep_research_v_factor_credit import capture


def test_factor_native_singleton_formula_and_budget():
    mask=torch.eye(8,dtype=torch.bool);x=torch.ones(1,8);z=torch.zeros(8)
    l,r,a=witness_singleton(x,x,x,z,.5,ach=.5)
    b=FactorCreditLog(mask)
    assert b.byte_count()==252
    b.observe(1,l,r,a,mask);b.observe(3,l,r,a,mask)
    assert b.query(2,mask) is None
    assert torch.allclose(b.query(1,mask),reconstruct(l,r,a,mask))
    assert not b.query(1,mask)[~mask].count_nonzero()
    with pytest.raises(ValueError):b.query(4,mask)
    with pytest.raises(ValueError):b.query(1,~mask)
    before=b.ticks.clone()
    with pytest.raises(ValueError):b.observe(3,l,r,a,mask)
    assert torch.equal(b.ticks,before)


@pytest.mark.parametrize("policy",["first","recent","spread","hash"])
def test_fixed_capacity_and_unobserved_time(policy):
    m=torch.ones(2,3,dtype=torch.bool);b=FactorCreditLog(m,capacity=2,policy=policy)
    for t in (1,3,7,10):
        b.observe(t,torch.ones(2)*t,torch.ones(3),.75,m)
    assert len(b.ticks.nonzero())==2 and b.query(4,m) is None
    for t in b.ticks.tolist():assert torch.equal(b.query(t,m),torch.full((2,3),t*.75))


def test_native_witness_on_observed_events_with_varying_ach_sleep():
    rows,receipt=capture(607,0,40,adjacent=True)
    assert len(receipt["events"])==5
    assert all(r["exact_aged_add"] for r in receipt["events"])
    assert next(r for r in rows if r["arm"]=="all")["covered"]
    assert all(r["no_false_missing"] for r in rows)
