from ziwago.research.visual_selective_gate import Policy,fit,evaluate,paired
import pytest
def row(target,arm="channel_fast",ep=1,score=.7):
    return dict(seed=1,index="sample",kind="base",target=target,arm=arm,refused=False,soft4_top5=[ep,2],soft4_scores=[score,.2],soft2_top5=[ep],top5=[ep],native_top5=[ep])
def test_consensus_and_abstention():
    a=row(1);b=row(1,"raw",ep=2)
    assert Policy("soft2",.5,.1).select(a,b)==1
    assert Policy("raw_soft",.5,.1).select(a,b) is None
    p,_=fit([(a,b),(row(None,score=.7),row(None,"raw",ep=2))])[0]
    assert evaluate(p,[(a,b)])["correct"]==0
def test_matched_receipts():
    assert len(paired([row(1),row(1,"raw")]))==1
    with pytest.raises(ValueError):paired([row(1)])
    with pytest.raises(ValueError):paired([row(1),row(2,"raw")])
