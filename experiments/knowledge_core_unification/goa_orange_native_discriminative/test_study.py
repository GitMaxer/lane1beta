from .study import schedule,SEEDS,ARMS,stock_gate
from .aggregate import localization


def fake(prompt,target,positive,held=False):
    return dict(prompt=prompt,qualification=dict(qualified=positive,expected=target),tokens=[target]if positive else [],finish='learned_eos'if positive else 'no_mesh_event',held=held)


def test_qualify_distinct_actual_targets_and_retention_only():
    a=[fake('a',6,True),fake('b',7,True)]
    b=[*a,fake('c',6,True,True),fake('d',7,True,True)]
    assert stock_gate(a,b)['qualified']
    assert not stock_gate(a[:1],b)['qualified']
    assert not stock_gate(a,b[1:])['qualified']
    assert not stock_gate(a,b[:3])['qualified']
    assert not stock_gate([fake('x',7,True),fake('y',7,True)],b)['qualified']
    assert not stock_gate([],b)['old_exact_retention']


def test_original_schedule_frozen():
    assert len(SEEDS)==3 and ARMS==('adaptive4','full4')
    for s in SEEDS:
        r=list(schedule(s));assert [x[0]for x in r]==list(range(1,11));assert [x[1]for x in r]==['A']*6+['B']*4
        assert sorted(x[2]for x in r[:6])==[(0,2,4)]*3+[(1,3,4)]*3
        assert sorted(x[2]for x in r[6:])==[(0,3,5)]*2+[(1,2,5)]*2


def test_eventless_pairs_not_confused_with_actual_feature_collision():
    def row(t,event):
        s=dict(position=0,prefix=[],event=event,winner=8 if event else None,ids=list(range(9)),score_values=[0.]*8+[1.],score_sha='same')
        f=dict(position=0,prefix=[],event=event,raw_feature_sha='same',decoder_feature_sha='same',feature_norm=1. if event else 0.)
        return dict(input_sha=str(t),ca3_sha='same',qualification=dict(expected=t),physical=[dict(position=0,presented='same',frames=[])],scores=[s],features=[f])
    x=localization([row(6,True),row(7,False)])
    assert x['all_pairs']['equal']['ca3']==1 and x['eventful_pairs']['n']==0
    y=localization([row(6,True),row(7,True)])
    assert y['eventful_pairs']['equal']['feature']==1
