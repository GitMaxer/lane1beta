from dataclasses import replace
import math
import pytest

from tools.probes.zano_research.emission_ring import (
    Contact,EmissionRing,Snapshot,audit)


def test_dynamic_receipt_identity_duplicate_contacts_and_signed_zero():
    r=EmissionRing(3,3,4)
    contacts=(Contact(0,1,3,.25),Contact(0,1,3,.5),Contact(1,2,2,-0.))
    assert r.step(0,(1.,1.,0.),contacts)==()
    changed=(Contact(0,2,1,1.25),Contact(0,1,1,.75),Contact(1,0,1,1.,False))
    assert r.step(1,(1.,0.,0.),changed)==()
    d=r.step(2,(0.,0.,0.),changed)
    assert [(e.emission_tick,e.contact_id,e.target,e.payload) for e in d]==[(0,2,2,-0.),(1,0,2,1.25),(1,1,1,.75)]
    assert math.copysign(1,d[0].payload)==-1
    d=r.step(3,(0.,0.,0.),changed)
    assert [(e.emission_tick,e.contact_id,e.target,e.payload) for e in d[:2]]==[(0,0,1,.25),(0,1,1,.5)]


def test_atomic_invalid_overflow_and_restore_bounds():
    r=EmissionRing(1,2,3)
    c=(Contact(0,0,2,.25),Contact(0,0,3,-0.))
    r.step(0,(1.,),c)
    before=r.snapshot()
    for tick,amp,contacts in ((2,(1.,),c),(1,(float('nan'),),c),(1,(10**1000,),c),
        (1,(1e308,),(Contact(0,0,2,1.),Contact(0,0,1,1e308))),(1,(1.,),(Contact(0,0,0,1.),c[1]))):
        with pytest.raises(ValueError):r.step(tick,amp,contacts)
        assert r.snapshot()==before
    b=list(before.buckets)
    b[2]=(replace(b[2][0],payload=.5),)
    with pytest.raises(ValueError):r.restore(replace(before,buckets=tuple(b)))
    assert r.snapshot()==before
    b=list(before.buckets);b[2]=b[2]+b[2]
    with pytest.raises(ValueError):r.restore(replace(before,buckets=tuple(b)))
    assert r.snapshot()==before
    other=EmissionRing(1,2,3);other.restore(before)
    assert other.snapshot()==before
    other.step(1,(0.,),c)
    assert r.snapshot()==before


def test_actual_native_falsification_and_independent_random_heap():
    out=audit()
    assert out["cases"]==36 and out["ticks"]==3456
    assert out["delivered_receipts"]==167049
    x=out["fixed_scco"]
    assert x["actual_weighted_arrival"]==x["emission_receipt_arrival"]
    x=out["dynamic_weight_scco"]
    assert x["actual_weighted_arrival"][3]==1.25
    assert x["emission_receipt_arrival"][3]==.25
    assert x["actual_native_spikes"][3]==1
    x=out["dynamic_delay_scco"]
    assert x["actual_weighted_arrival"][1]==.25 and x["emission_receipt_arrival"][1]==0.
    assert x["actual_weighted_arrival"][3]==0. and x["emission_receipt_arrival"][3]==.25
    assert out["actual_lag_router"]["held_delay_transfer"]==0.
    assert out["actual_lag_router"]["changed_delay_transfer"]>0.
    assert out["duplicate_csr_rounding"]["exact_equal"] is False
