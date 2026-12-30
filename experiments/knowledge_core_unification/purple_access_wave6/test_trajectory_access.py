from dataclasses import replace
import pytest
from conditional_access import SourcePermit
from trajectory_access import PhysicalFrame,TrajectoryWindow,progress

def permit(o):return SourcePermit(o,'src',1,'scope','role','class','id','context','QUALIFIED','OBSERVED')
def frame(o,t,g,b,spike=(False,False),act=(True,True)):return PhysicalFrame(o,t,(0,1),act,spike,tuple(map(float,g)),tuple(map(float,b)))
def test_progress_same_cell_not_aggregate():
    o=object();a=frame(o,1,(-3,-8),(-40,-35));b=frame(o,2,(-2,-9),(-41,-34));assert progress(a,b)==0
    c=frame(o,2,(-2,-9),(-39,-34));assert progress(a,c)==1
    assert progress(a,replace(c,active=(False,True)))==0
    with pytest.raises(RuntimeError):progress(a,replace(c,cells=(1,0)))
    with pytest.raises(RuntimeError):progress(a,replace(c,tick=3))
def test_actual_two_ticks_and_release():
    o=object();p=permit(o);w=TrajectoryWindow(o,p,0,lambda *_:True);d=w.next(o,p,0);assert d.cap==20;w.record_frame(d,frame(o,1,(-9,-5),(-40,-30)))
    d=w.next(o,p,1);assert d.cap==20;w.record_frame(d,frame(o,2,(-8,-5),(-39,-31)))
    d=w.next(o,p,2);assert d.cap==4;w.record_frame(d,frame(o,3,(-5,-1),(-35,-30),spike=(True,False)))
    d=w.next(o,p,3);assert d.cap==20;w.record_frame(d,frame(o,4,(-3,-1),(-34,-30)));assert len(w.finish())==4

def test_foreign_and_nonfinite_refused_without_commit():
    o=object();p=permit(o);w=TrajectoryWindow(o,p,0,lambda *_:True);d=w.next(o,p,0)
    with pytest.raises(RuntimeError):w.record_frame(d,frame(object(),1,(-1,-2),(-3,-4)))
    with pytest.raises(ValueError):frame(o,1,(float('nan'),-2),(-3,-4))
    w.record_frame(d,frame(o,1,(-1,-2),(-3,-4)))
    assert w.n==1
