from types import SimpleNamespace
from dataclasses import replace
import pytest
from conditional_access import SourcePermit,AccessWindow,scoped_cap

def permit(o,**kw):return SourcePermit(o,'input-source',1,'scope','giver','person','id-1','context','QUALIFIED','OBSERVED',**kw)
def execute(w,o,p,events):
    for i,n in enumerate(events):
        d=w.next(o,p,i);w.record(d,i+1,n)
    return [r[1] for r in w.finish()]

def test_silence_then_release():
    o=object();p=permit(o)
    assert execute(AccessWindow(o,p,0,lambda a,b:a is o and b is p),o,p,[0,3,0,0])==[20,4,20,20]
    assert execute(AccessWindow(o,p,0,lambda a,b:True),o,p,[0,0,0,0])==[20,4,4,4]
    assert execute(AccessWindow(o,p,0,lambda a,b:True),o,p,[1,0,0,0])==[20]*4

def test_unsupported_conflict_unknown_foreign():
    a,b=object(),object();p=permit(a)
    for q in (None,replace(p,fact='CONFLICT'),replace(p,edge='UNKNOWN'),replace(p,owner=b)):
        w=AccessWindow(a,q,0,lambda *_:True);assert execute(w,a,q,[0,0,0,0])==[20]*4
    w=AccessWindow(a,p,0,lambda *_:True);assert execute(w,a,replace(p,identity='other'),[0,0,0,0])==[20]*4

def test_revoke_no_revival():
    o=object();p=permit(o);auth=[True];w=AccessWindow(o,p,0,lambda *_:auth[0]);d=w.next(o,p,0);w.record(d,1,0);auth[0]=False;d=w.next(o,p,1);assert d.cap==20;w.record(d,2,0);auth[0]=True
    for i in (2,3):d=w.next(o,p,i);assert d.cap==20;w.record(d,i+1,0)
    assert len(w.finish())==4

def test_exact_receipt_clock_and_no_duplicate():
    o=object();p=permit(o);w=AccessWindow(o,p,10,lambda *_:True);d=w.next(o,p,10)
    for dd,t,n in [(replace(d),11,0),(d,12,0),(d,11,True),(d,11,-1)]:
        with pytest.raises(RuntimeError):w.record(dd,t,n)
    with pytest.raises(RuntimeError):w.next(o,p,10)
    with pytest.raises(RuntimeError):w.finish()
    w.record(d,11,0)
    with pytest.raises(RuntimeError):w.record(d,11,0)

def test_scoped_restore_on_failure():
    p=SimpleNamespace()
    with pytest.raises(RuntimeError):
        with scoped_cap(p,4):assert p.basal_rise_cap_ms==4.;raise RuntimeError('injected')
    assert not hasattr(p,'basal_rise_cap_ms')
    p.basal_rise_cap_ms=20
    with scoped_cap(p,4):assert p.basal_rise_cap_ms==4.
    assert p.basal_rise_cap_ms==20 and type(p.basal_rise_cap_ms)is int
    p.basal_rise_cap_ms=3
    with pytest.raises(RuntimeError):
        with scoped_cap(p,4):pass
