from dataclasses import replace
import numpy as np
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from .test_observed_ball_atlas import setup
from .observed_mixed_atlas import MixedGroup
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall
from .observed_compact_mixed_atlas import observed_compact_mixed_intersection
from .current_phase_ranking import observed_phase_ranking
from .current_phase_image import PhaseBasis
from .current_geometry_batch import CompactMixedPlan,PhaseRankPlan,execute_current_geometry_batch

def test_actual_heterogeneous_pool_exact_results_source_calls_and_revision(monkeypatch):
    b,z,r=setup();ns=b._owner.namespace;raw=b.dumps()
    pos=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),))
    m=CompactMixedPlan(z,pos,r[4:],(3,3),mode='joint')
    a=PhaseBasis(np.tile([.3,.1,0.,0.],(32,1)),np.zeros(32))
    p=PhaseRankPlan(z,replace(r[0],packet=b' '+r[0].packet+b' '),r[4:],a,(3,3),k=1)
    old=KnowledgeBody.read;reads=[]
    def count(owner,packet,*a,**kw):reads.append(packet);return old(owner,packet,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',count)
    m0=observed_compact_mixed_intersection(b,namespace=ns,spec=z,positive=pos,candidates=r[4:],precision=(3,3),mode='joint',engine='vectorized')
    p0=observed_phase_ranking(b,namespace=ns,spec=z,query=p.query,candidates=r[4:],basis=a,depths=(3,3),k=1)
    assert len(reads)==7;reads.clear()
    batch=execute_current_geometry_batch(b,namespace=ns,plans=(m,p,m))
    assert batch.results==(m0,p0,m0) and batch.logical_calls==11 and batch.actual_calls==len(reads)==4 and batch.frame_serializations==4
    assert batch.actual_source_bytes<batch.logical_source_bytes and b.dumps()==raw and not batch.execution_permitted
    reads.clear();refused=execute_current_geometry_batch(b,namespace=ns,plans=(m,p),max_reads=3)
    assert refused.actual_calls==0 and not reads
    with pytest.raises(ValueError):execute_current_geometry_batch(b,namespace=ns,plans=(m,replace(p,depths=(3,))))
    assert not reads
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:partial')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=execute_current_geometry_batch(b,namespace=ns,plans=(m,p,m))
    assert fresh.binding_sha!=batch.binding_sha and fresh.results[0].rows[0].decision_sha!=batch.results[0].rows[0].decision_sha

def test_observed_write_mid_batch_refuses_no_stale_result(monkeypatch):
    b,z,r=setup();ns=b._owner.namespace;raw=b.dumps()
    pos=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),))
    m=CompactMixedPlan(z,pos,r[4:],(3,3),mode='joint')
    a=PhaseBasis(np.tile([.3,.1,0.,0.],(32,1)),np.zeros(32));p=PhaseRankPlan(z,r[0],r[4:],a,(3,3),k=1)
    old=KnowledgeBody.read;calls=[]
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:partial')
    def changed(owner,packet,*a,**kw):
        f=old(owner,packet,*a,**kw);calls.append(packet)
        if len(calls)==2:owner.write(encode(dict(obs,revision=1)),expected_prior=0)
        return f
    monkeypatch.setattr(KnowledgeBody,'read',changed)
    with pytest.raises(ValueError,match='current source changed'):execute_current_geometry_batch(b,namespace=ns,plans=(m,p))

def test_private_scope_cache_checks_closed_or_changed_pool():
    from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
    b,z,r=setup();ns=b._owner.namespace
    template=_CurrentFacetScope(b,ns,z,(),(r[0],),1)
    pool=_CurrentFramePool(b,ns,template.packets.values())
    scope=_CurrentFacetScope(b,ns,z,(),(r[0],),1,pool)
    assert scope.current(r[0])[1]is None
    pool.close()
    with pytest.raises(ValueError):scope.current(r[0])
