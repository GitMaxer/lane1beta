"""Observed correction rate, future-blind acquisition exposure."""
import pytest
from ziwago.research.cam_context import FactKey,FactVersion,VersionLedger
from ziwago.research.cam_relation_prior import relation_hazards

def test_acquisition_cutoff_no_future_leakage():
    a=FactKey("a","volatile","c");b=FactKey("b","stable","c")
    rs=(FactVersion("a0",a,"x",0,0,None,"s"),FactVersion("b0",b,"y",0,0,None,"s"),
        FactVersion("a1",a,"z",10,0,None,"s",("a0",)),FactVersion("a2",a,"x",20,0,None,"s",("a1",)))
    old=relation_hazards(VersionLedger(rs[:3]),15);full=relation_hazards(VersionLedger(rs),15)
    assert old==full and full["volatile"]["events"]==1 and full["stable"]["events"]==0
    assert full["volatile"]["rate"]>full["stable"]["rate"]
    assert full["stable"]["exposure"]==15

def test_only_correction_counts_not_repeat():
    a=FactKey("a","r","c");rows=(FactVersion("a",a,"x",1,0,None,"a"),FactVersion("b",a,"x",2,0,None,"b"))
    r=relation_hazards(VersionLedger(rows),3)
    assert r["r"]["events"]==0 and r["r"]["exposure"]==2


def test_observed_only_prior_preserves_scores():
    from ziwago.research.cam_relation_prior import observed_relation_choose
    a=[(11,.5),(12,.6),(13,.7)]
    assert observed_relation_choose(a,{11:1.,12:1.,13:.2},2)==[(11,.5),(12,.6)]
    assert observed_relation_choose(a,{11:1.,12:1.,13:.2},2,True)==[(12,.6),(13,.7)]
