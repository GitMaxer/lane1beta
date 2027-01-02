import numpy as np
import pytest
from .phase_resonance_screen import build_phase_archive,exact_phase_screen
from .phase_arc_geometry import TAU

def test_exact_topk_all_modes_tiers_and_near_ties():
    rng=np.random.default_rng(26001)
    for d in (32,128):
        p=rng.random((64,d));p[1]=p[0];p[2]=np.nextafter(p[0],1.);q=p[0]
        truth=np.mean(np.cos(TAU*(p-q[None])),axis=-1);order=np.lexsort((np.arange(len(p)),-truth))[:5]
        for mode in ('phase','box','circle_box'):
            a=build_phase_archive(p,mode)
            assert a.numeric_nbytes==3*len(p)*d//2
            for tier in (1,2,3):
                r=exact_phase_screen(a,q,lambda ids:p[list(ids)],source_sha=a.source_sha,k=5,max_tiers=tier)
                assert r.indices==tuple(order) and r.scores==tuple(truth[order]) and not r.execution_permitted
                assert r.exact_rows>=5 and r.exact_bytes==r.exact_rows*d*8

def test_exact_budget_refusal_source_mismatch_and_all_ties():
    p=np.zeros((10,32));a=build_phase_archive(p,'phase')
    calls=[]
    def read(ids):calls.append(ids);return p[list(ids)]
    r=exact_phase_screen(a,p[0],read,source_sha=a.source_sha,k=2,max_exact_rows=1)
    assert r.status=='exact_budget_refused' and not calls and not r.indices
    r=exact_phase_screen(a,p[0],read,source_sha=a.source_sha,k=2)
    assert r.indices==(0,1) and r.exact_rows==10
    with pytest.raises(ValueError):exact_phase_screen(a,p[0],read,source_sha='other',k=2)
    with pytest.raises(ValueError):exact_phase_screen(a,p[0],lambda ids:np.full((len(ids),32),.5),source_sha=a.source_sha,k=2)
