import numpy as np
from .benchmark_observed_orientation import features,future,split_batches,PSD,Constant
from ..orange_morphogenesis.hapt_observed_transitions import PHRASES

def test_observed_future_is_not_an_input_and_groups_are_disjoint():
    rng=np.random.default_rng(5153);events={}
    for u in range(9):
        for k in PHRASES:
            events[u,k]=dict(source=f'{u}:{k}',before=rng.normal(size=(64,6)),motion=rng.normal(size=(64,6)),after=rng.normal(size=(64,6)))
    x=features(events[0,7]);y=future(events[0,7]);events[0,7]['after']+=100
    assert np.array_equal(x,features(events[0,7])) and not np.array_equal(y,future(events[0,7]))
    a,b,c=split_batches(events,(range(3),range(3,6),range(6,9)),7,'fixture')
    assert set(a.source_groups).isdisjoint(b.source_groups) and set(b.source_groups).isdisjoint(c.source_groups)
    assert len(a.left)==60 and len(b.left)==60 and len(c.left)==90
    assert all(':7|'not in x for x in a.evidence_ids+b.evidence_ids)
    assert all(np.isfinite(p).all() and (p>=-1e-10).all()for p in (PSD(a,.2).predict(c),Constant(a).predict(c)))
    for group in set(a.source_groups):
        np.testing.assert_allclose(a.group_weights()[np.array(a.source_groups)==group].sum(),1.)

def test_cross_device_pairs_keep_participant_groups_and_omit_cal_activity():
    from .benchmark_crossdevice_orientation import pairs
    rng=np.random.default_rng(5159)
    rows=[dict(person=u,activity=k,phone_invariant=rng.normal(size=(2,12)),watch_invariant=rng.normal(size=(2,12)))for u in range(9)for k in 'ABCD']
    a,b,c=pairs(rows,(range(3),range(3,6),range(6,9)),'A',5159)
    assert len(a.left)==18 and len(b.left)==18 and len(c.left)==36
    assert all(':A:'not in x for x in a.evidence_ids+b.evidence_ids)
    assert all(np.isfinite(x).all()for x in (a.left,b.right,c.effect_squared))
    assert set(a.source_groups).isdisjoint(b.source_groups) and set(b.source_groups).isdisjoint(c.source_groups)
