"""Independent G90/G90+ actual heterogeneous pool lifecycle and proof parity."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,Frame
from experiments.knowledge_core_unification.hkb.contract import Query,LABELS,decode,encode
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec,_SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.observed_mixed_atlas import MixedGroup
from experiments.knowledge_core_unification.goa_orange_integration.observed_constraint_atlas import AnchorComparison
from experiments.knowledge_core_unification.goa_orange_integration.observed_ball_atlas import AnchorBall
from experiments.knowledge_core_unification.goa_orange_integration.observed_compact_mixed_atlas import observed_compact_mixed_intersection
from experiments.knowledge_core_unification.goa_orange_integration.current_phase_image import PhaseBasis,issue_current_phase_pair
from experiments.knowledge_core_unification.goa_orange_integration.current_phase_ranking import observed_phase_ranking
from experiments.knowledge_core_unification.goa_orange_integration.multi_scope_phase_expression import ScopedPhaseAtom,issue_multi_scope_phase_expression
from experiments.knowledge_core_unification.goa_orange_integration.current_facet_scope import _CurrentFramePool,_CurrentFacetScope
from experiments.knowledge_core_unification.goa_orange_integration import current_geometry_batch as g

def fixture(seed=None):
    names=tuple('abcd');b=KnowledgeBody('n44-native-independent' if seed is None else f'n44-{seed}',(*names,*(f'src:{n}'for n in names)),{'loc':('observer','object')})
    rng=None if seed is None else np.random.default_rng(seed)
    for i,n in enumerate(names):
        point=np.array([[.25+.1*i,.25,.5-.1*i],[.3,.3,.4]])@_SIMPLEX
        if rng is not None:point=rng.dirichlet([.8,.9,1.2],size=2)@_SIMPLEX
        if n=='d':point=point[:1] # Partial second facet
        for j in range(2):
            o=decode(witness('target',f'src:{n}',n,point.ravel(),f'{n}:{j}',labels=LABELS[:len(point)],source=f'{n}:{j}'))
            b.write(encode(dict(o,before=o['after'])))
    def side(reverse):
        refs=[]
        for n in names:
            pk=packet('target',n if reverse else f'src:{n}',reverse=reverse);f=b.read(pk)
            assert f.status=='observed';refs.append(FacetRequest(f.anchor,f.identity,pk))
        return RegionSpec('reverse' if reverse else 'forward','scope','target',1,LABELS[:2],tuple(r.packet for r in refs)),tuple(refs)
    s,r=side(False);t,u=side(True)
    basis=PhaseBasis(np.tile([.1,.2,-.1,.05],(8,1)),np.zeros(8))
    pos=MixedGroup((AnchorComparison(r[0],r[1]),),(AnchorBall(r[0],.1),))
    m=g.CompactMixedPlan(s,pos,r[2:],(3,3),mode='joint')
    f=g.PhaseRankPlan(s,replace(r[0],packet=b' '+r[0].packet+b'\n'),r[2:],basis,(3,3),k=1)
    rev=g.PhaseRankPlan(t,u[0],u[1:3],basis,(3,3),k=1)
    return b,s,r,t,u,basis,m,f,rev

def compact(b,p):
    return observed_compact_mixed_intersection(b,namespace=b._owner.namespace,spec=p.spec,positive=p.positive,candidates=p.candidates,precision=p.precision,mode=p.mode,engine=p.engine)

def rank(b,p):
    return observed_phase_ranking(b,namespace=b._owner.namespace,spec=p.spec,query=p.query,candidates=p.candidates,basis=p.basis,depths=p.depths,k=p.k)

def test_legacy_actual_union_role_distinction_exact_binding_and_global_cap(monkeypatch):
    b,s,r,t,u,basis,m,f,rev=fixture();raw=b.dumps();ns=b._owner.namespace
    old=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def count(owner,p,*a,**kw):
        x=old(owner,p,*a,**kw);reads.append((owner,p,x));return x
    def wire(self,*a,**kw):frames.append(self);return fw(self,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',count);monkeypatch.setattr(Frame,'wire',wire)
    expected=(compact(b,m),rank(b,f),rank(b,rev),rank(b,rev));assert len(reads)==13
    reads.clear();frames.clear();actual=g.execute_current_geometry_batch(b,namespace=ns,plans=(m,f,rev,rev));trace=list(reads)
    assert actual.results==expected and actual.actual_calls==len(reads)==len(frames)==actual.frame_serializations==7
    assert actual.logical_calls==13 and actual.logical_source_bytes==sum(x.source_bytes for x in expected)
    assert actual.actual_source_bytes==sum(len(p)+len(fw(f))for _,p,f in trace)
    assert actual.actual_source_inspected==sum(f.inspected for _,_,f in trace)
    assert len({p for _,p,_ in trace})==7 and not actual.execution_permitted and b.dumps()==raw
    # Forward and reverse typed queries may have identical underlying pins,
    # but never share a pooled Frame merely by source or numeric geometry.
    assert expected[1].query_source.pins==expected[2].query_source.pins
    assert expected[1].query_source.role!=expected[2].query_source.role
    assert expected[1].query_source.frame_sha!=expected[2].query_source.frame_sha
    rows=tuple(dict(recipe=x.recipe_sha,model=x.model_sha,status=x.status,decision=getattr(x,'decision_sha',None),
                    rows=tuple((a.source.frame_sha,getattr(a,'decision_sha',None),getattr(a,'binding_sha',None),a.reason)for a in x.rows))for x in expected)
    seal=sha256(encode(dict(version='goa.current-geometry-batch.v1',namespace=ns,results=rows,
         current_frames=tuple(sorted((sha256(p).hexdigest(),sha256(fw(f)).hexdigest())for _,p,f in trace)),
         calls=7,bytes=actual.actual_source_bytes))).hexdigest()
    assert actual.binding_sha==seal
    cold=KnowledgeBody.loads(raw);assert g.execute_current_geometry_batch(cold,namespace=ns,plans=(m,f,rev,rev))==actual
    reads.clear();deny=g.execute_current_geometry_batch(b,namespace=ns,plans=(m,f,rev),max_reads=6)
    assert deny.status=='insufficient_global_read_budget'and not reads and not deny.results
    with pytest.raises(ValueError):g.execute_current_geometry_batch(b,namespace=ns,plans=(m,replace(rev,depths=(3,))))
    assert not reads
    assert g.execute_current_geometry_batch(b,namespace='foreign',plans=(m,f)).actual_calls==0 and not reads
    # Aggregate raw before any per-plan parse.
    huge=replace(s,packets=(b' '* (9<<20)+r[0].packet,))
    def forbidden(*a,**kw):raise AssertionError('global raw cap did query parse')
    monkeypatch.setattr(Query,'parse',forbidden)
    with pytest.raises(ValueError,match='global raw packet cap'):g.execute_current_geometry_batch(b,namespace=ns,plans=(replace(m,spec=huge),replace(f,spec=huge)))


def test_closed_cached_scope_and_refused_actual_frame_revision_binding(monkeypatch):
    b,s,r,t,u,basis,m,f,rev=fixture();ns=b._owner.namespace;raw=b.dumps();pk=Query.parse(r[0].packet).wire()
    pool=_CurrentFramePool(b,ns,(pk,));scope=_CurrentFacetScope(b,ns,s,(),(r[0],),1,pool)
    assert scope.current(r[0])[1]is None
    pool.close()
    with pytest.raises(ValueError):scope.current(r[0])
    with pytest.raises(ValueError):pool.get(pk)
    with pytest.raises(ValueError):_CurrentFacetScope(b,ns,s,(),(r[0],),1,pool)
    pool=_CurrentFramePool(b,ns,(pk,));scope=_CurrentFacetScope(b,ns,s,(),(r[0],),1,pool);scope.current(r[0])
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='a:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    with pytest.raises(ValueError,match='current source changed'):scope.current(r[0])
    pool.close()
    # Partial query cannot authorize ranking; exact attempted frame still
    # participates in batch binding even when model/decision unavailable.
    refused=g.PhaseRankPlan(s,r[3],(r[0],r[1]),basis,(3,3),k=1)
    a=g.execute_current_geometry_batch(b,namespace=ns,plans=(refused,))
    assert a.results[0].status=='unqualified_exact_query' and a.results[0].model_sha is None and a.actual_calls==1
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='d:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    z=g.execute_current_geometry_batch(b,namespace=ns,plans=(refused,))
    assert z.results[0].model_sha is None and z.results[0].status==a.results[0].status
    assert z.results[0].query_source!=a.results[0].query_source and z.binding_sha!=a.binding_sha
    # Mutation after last read and before final result is still caught.
    old=g.observed_phase_ranking
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='c:0')
    def changed(*args,**kw):
        result=old(*args,**kw);b.write(encode(dict(obs,revision=1)),expected_prior=0);return result
    monkeypatch.setattr(g,'observed_phase_ranking',changed)
    with pytest.raises(ValueError,match='current source changed'):g.execute_current_geometry_batch(b,namespace=ns,plans=(m,f))


def test_extended_pair_and_multi_scope_exact_individual_outputs_one_read_per_canonical(monkeypatch):
    b,s,r,t,u,basis,m,f,rev=fixture();raw=b.dumps();ns=b._owner.namespace
    pair=g.PhasePairPlan(s,r[0],basis,basis,(3,3),ratio=(1,2))
    q=ScopedPhaseAtom('q',s,r[0],basis,'explicit',(3,3))
    c=ScopedPhaseAtom('c',t,u[0],basis,'explicit',(3,3))
    ctx=ScopedPhaseAtom('ctx',s,r[2],basis,'explicit',(3,3))
    alias=replace(ctx,name='alias',request=replace(ctx.request,packet=b' '+ctx.request.packet+b'\n'))
    # Same canonical query and different chart: shared physical Frame,
    # distinct representation, no implied source correlation.
    other=replace(q,name='other',spec=replace(s,key='different-chart'))
    atoms=(q,c,ctx,alias,other);qt=(('q',1),('ctx',1),('other',1));ct=(('c',1),('alias',1),('other',1))
    multi=g.MultiScopePhasePlan('explicit',8,atoms,qt,ct)
    def pair_direct(p):
        return issue_current_phase_pair(b,namespace=ns,spec=p.spec,request=p.request,basis_a=p.basis_a,basis_b=p.basis_b,depths=p.depths,ratio=p.ratio,missing=p.missing)
    def multi_direct(p):
        return issue_multi_scope_phase_expression(b,namespace=ns,convention=p.convention,planes=p.planes,atoms=p.atoms,query_terms=p.query_terms,candidate_terms=p.candidate_terms,missing=p.missing)
    old=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def count(owner,p,*a,**kw):
        x=old(owner,p,*a,**kw);reads.append((owner,p,x));return x
    def wire(self,*a,**kw):frames.append(self);return fw(self,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',count);monkeypatch.setattr(Frame,'wire',wire)
    expected=(compact(b,m),rank(b,f),pair_direct(pair),multi_direct(multi),rank(b,rev))
    assert len(reads)==14
    reads.clear();frames.clear();plans=(m,f,pair,multi,rev)
    x=g.execute_current_geometry_batch(b,namespace=ns,plans=plans)
    assert x.results==expected and x.logical_calls==14 and x.actual_calls==len(reads)==len(frames)==7
    assert x.logical_source_bytes==sum(a.source_bytes for a in expected)
    assert x.actual_source_bytes==sum(len(p)+len(fw(f))for _,p,f in reads)
    assert x.results[3].source_calls==3 and len(x.results[3].atoms)==4
    assert x.results[3].atoms[0].source.frame_sha==x.results[3].atoms[-1].source.frame_sha and x.results[3].atoms[0].scope_sha!=x.results[3].atoms[-1].scope_sha
    assert not x.execution_permitted and b.dumps()==raw
    cold=KnowledgeBody.loads(raw);assert g.execute_current_geometry_batch(cold,namespace=ns,plans=plans)==x
    # Refused pair still returns exactly standalone None, charges its actual
    # attempted logical read and binds current source frame even without result.
    denied=replace(pair,request=r[3],missing='refuse')
    assert pair_direct(denied)is None
    reads.clear();frames.clear();z=g.execute_current_geometry_batch(b,namespace=ns,plans=(denied,denied))
    assert z.results==(None,None) and z.logical_calls==2 and z.actual_calls==len(reads)==len(frames)==1
    assert z.logical_source_bytes==2*z.actual_source_bytes and z.binding_sha
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='d:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=g.execute_current_geometry_batch(b,namespace=ns,plans=(denied,denied))
    assert fresh.results==(None,None) and fresh.binding_sha!=z.binding_sha
    reads.clear()
    malformed=replace(multi,atoms=(*atoms[:-1],replace(other,convention='wrong')))
    with pytest.raises(ValueError):g.execute_current_geometry_batch(b,namespace=ns,plans=(m,pair,malformed))
    assert not reads
    with pytest.raises(ValueError):g.execute_current_geometry_batch(b,namespace=ns,plans=(m,multi,replace(pair,depths=(3,))))
    assert not reads
    assert g.execute_current_geometry_batch(b,namespace=ns,plans=plans,max_reads=6).actual_calls==0 and not reads

def test_pool_foreign_disallowed_and_mid_serialization_mutation(monkeypatch):
    b,s,r,_,_,_,m,f,_=fixture();raw=b.dumps();ns=b._owner.namespace
    pk=Query.parse(r[0].packet).wire();other=Query.parse(r[1].packet).wire()
    pool=_CurrentFramePool(b,ns,(pk,))
    with pytest.raises(ValueError):pool.qualify(KnowledgeBody.loads(raw),ns,(pk,))
    with pytest.raises(ValueError):pool.qualify(b,'foreign',(pk,))
    with pytest.raises(ValueError):pool.get(other)
    assert pool.source_calls==0
    pool.close()
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='a:0')
    stock=Frame.wire;seen=[]
    def changed(self,*a,**kw):
        raw=stock(self,*a,**kw)
        if not seen:
            seen.append(True);b.write(encode(dict(obs,revision=1)),expected_prior=0)
        return raw
    monkeypatch.setattr(Frame,'wire',changed)
    with pytest.raises(ValueError,match='current source changed'):g.execute_current_geometry_batch(b,namespace=ns,plans=(m,f))
    assert seen
