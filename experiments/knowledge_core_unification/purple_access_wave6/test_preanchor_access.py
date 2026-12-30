from dataclasses import replace
import pytest
from conditional_access import SourcePermit
from trajectory_access import PhysicalFrame
from preanchor_access import PrepReceipt,PreanchorWindow,EarlyWindow

def make(spikes=(False,False)):
    o=object();p=SourcePermit(o,'src',1,'scope','role','class','id','context','QUALIFIED','OBSERVED');a=PhysicalFrame(o,7,(1,2),(True,True),spikes,(-2.,-3.),(-30.,-40.));b=replace(a,tick=8,spike=(True,False));return o,p,PrepReceipt('SOURCE_ANCHOR',p,a),PrepReceipt('MOTOR',None,b)
def test_source_anchor_early_without_motor_proxy():
    o,p,a,b=make();w=PreanchorWindow(o,p,8,lambda *_:True,a,b);d=w.next(o,p,8);assert d.cap==4;w.record(d,9,1);d=w.next(o,p,9);assert d.cap==20
    o,p,a,b=make((True,False));w=PreanchorWindow(o,p,8,lambda *_:True,a,b);d=w.next(o,p,8);assert d.cap==20;w.record(d,9,0);assert w.next(o,p,9).cap==20

def test_motor_as_anchor_and_foreign_consecutive_refuse():
    o,p,a,b=make()
    for aa,bb in ((b,a),(a,replace(b,frame=replace(b.frame,tick=9))),(a,replace(b,frame=replace(b.frame,owner=object()))),(replace(a,permit=replace(p,identity='other')),b)):
        with pytest.raises(RuntimeError):PreanchorWindow(o,p,8,lambda *_:True,aa,bb)
    with pytest.raises(ValueError):replace(b,permit=p)

def test_missing_or_revoked_prep_never_early():
    o,p,a,b=make();w=PreanchorWindow(o,p,8,lambda *_:True,None,b);assert w.next(o,p,8).cap==20
    valid=[True];w=PreanchorWindow(o,p,8,lambda *_:valid[0],a,b);valid[0]=False;assert w.next(o,p,8).cap==20

def test_early_positive_control_no_anchor():
    o,p,_,_=make();w=EarlyWindow(o,p,8,lambda *_:True);assert w.next(o,p,8).cap==4
