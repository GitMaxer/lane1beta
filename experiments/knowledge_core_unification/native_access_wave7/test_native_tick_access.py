from dataclasses import replace
import pytest
from native_tick_access import Window,QUALIFIED

def drive(mode,events,states=None):
    o=object();w=Window(o,mode,6);states=states or [QUALIFIED]*4
    for i,(sp,st) in enumerate(zip(events,states)):
        d=w.next(o,6+i,st);w.record(d,7+i,sp,0)
    return [r['cap']for r in w.finish()]

def test_early_releases_on_actual_routed_cortical_spike():
    assert drive('early4',[0,2,0,0])==[4,4,20,20]
    assert drive('early4',[0,0,0,0])==[4]*4
    assert drive('always4',[0,2,0,0])==[4]*4
    assert drive('stock',[0,2,0,0])==[20]*4

def test_latch_no_current_source_or_unobserved_edge():
    assert drive('always4',[0,0,0,0],[QUALIFIED,('STALE_FACT_PERMIT','NOT_CHECKED'),QUALIFIED,QUALIFIED])==[4,20,20,20]
    assert drive('early4',[0,0,0,0],[('QUALIFIED','UNKNOWN'),QUALIFIED,QUALIFIED,QUALIFIED])==[20]*4

def test_actual_receipt_foreign_duplicate_or_wrong_clock_refuse():
    o=object();w=Window(o,'early4',0);d=w.next(o,0,QUALIFIED)
    for dd,t,n in [(replace(d),1,0),(d,2,0),(d,1,True),(d,1,-1)]:
        with pytest.raises(RuntimeError):w.record(dd,t,n,0)
    with pytest.raises(RuntimeError):w.next(o,0,QUALIFIED)
    with pytest.raises(RuntimeError):w.finish()
    w.record(d,1,1,1)
    with pytest.raises(RuntimeError):w.record(d,1,1,1)
    with pytest.raises(RuntimeError):w.next(object(),1,QUALIFIED)
