from ziwago.research.anchor_clock_consensus import Policy,matched,fit,evaluate
import pytest
def row(clock,ep,target=1):
    return dict(modality="vision",seed=1,index="a",kind="base",target=target,clock=clock,available_anchors=3,top5=[[ep,.7],[9,.2]])
def test_conflicting_clocks_abstain():
    x=[row("cusum",1),row("overlap",2),row("novel_overlap",1)];d=matched(x)[0]
    assert Policy("unanimous_nonempty",.4,.1).select(d) is None
    assert Policy("consensus2",.4,.1).select(d) is None
    assert Policy("novel_overlap",.4,.1).select(d)==1
def test_fit_zero_false():
    d=matched([row("cusum",1,None),row("overlap",1,None),row("novel_overlap",1,None)])
    (p,r),n=fit(d);assert n==440 and evaluate(p,d)["novel_false"]==0
    with pytest.raises(ValueError):matched([row("cusum",1)])
