from ziwago.research.temporal_exit_policy import TemporalExitPolicy,select
def test_causal_stable_exit():
    p=TemporalExitPolicy(2,.1,.2)
    rows=[dict(winner=1,margin=.5),dict(winner=2,margin=.5),dict(winner=2,margin=.6),dict(winner=3,margin=.3)]
    assert select(p,rows)==2
    assert select(TemporalExitPolicy(3,.1,.2),rows)==3
