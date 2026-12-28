from ziwago.research.causal_anchor_clock import AnchorClock
def indices(stream,mode):
    c=AnchorClock(mode,(1,3));return [(i,k) for i,x in enumerate(stream) if (k:=c.step(x)) is not None]
def test_causal_onset_and_event_clock():
    x=[True,True,False,True,True]
    assert indices([False]*3+x,"onset")==[(i+3,k) for i,k in indices(x,"onset")]
    assert indices([False]*3+x,"event")==[(i+3,k) for i,k in indices(x,"event")]
    assert indices(x,"event")==[(0,0),(3,1)]
    assert indices(x,"physical")==[(1,0),(3,1)]

def test_confirmed_onset_no_backdate_and_isolated_prelude():
    x=[True,False,False,True,True,True,True,True,True]
    c=AnchorClock("confirmed_onset",(1,3),confirm_steps=3)
    hits=[(i,k) for i,v in enumerate(x) if (k:=c.step(v)) is not None]
    assert hits==[(6,0),(8,1)]
