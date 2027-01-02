"""Actual HKB typed multi-chart source correlation and independent full phase oracle."""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import cos,pi,fsum
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,Frame
from experiments.knowledge_core_unification.hkb.contract import Query,LABELS,decode,encode
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec,_SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.current_phase_image import PhaseBasis
from experiments.knowledge_core_unification.goa_orange_integration.current_phase_expression import PhaseSourceAtom,issue_current_phase_expression
from experiments.knowledge_core_unification.goa_orange_integration.multi_scope_phase_expression import (
    ScopedPhaseAtom,issue_multi_scope_phase_expression as issue,verify_multi_scope_phase_expression as verify,
)

def sha(x):return sha256(encode(x)).hexdigest()

def fixture(seed=43101):
    rng=np.random.default_rng(seed)
    point=np.array([[.55,.25,.20],[.21,.32,.47]])@_SIMPLEX
    b=KnowledgeBody(f'n43-{seed}',('sensor','target','partial','other'),{'loc':('observer','object'),'touch':('agent','patient')})
    events=(('east',1,'loc','scope','sensor','target',2,'a'),
            ('east',2,'loc','scope','sensor','target',2,'b'),
            ('east',1,'touch','scope','sensor','target',2,'c'),
            ('west',1,'loc','scope','sensor','partial',1,'d'),
            ('east',1,'loc','other-scope','sensor','target',2,'e'))
    refs=[]
    for ctx,time,pred,scope,left,right,d,sid in events:
        for j in range(2):
            o=decode(witness(ctx,left,right,point[:d].ravel(),f'{sid}:{j}',time=time,labels=LABELS[:d],
                             source=f'{sid}:{j}',event=sid))
            b.write(encode(dict(o,predicate=pred,scope=scope,before=o['after'])))
        q=decode(packet(ctx,left,time=time,scope=scope))
        if pred=='touch':q['orientations'][0].update(predicate=pred,from_role='agent',to_role='patient')
        pk=encode(q);f=b.read(pk);assert f.status=='observed'
        refs.append((RegionSpec(f'chart:{sid}',scope,ctx,time,LABELS[:2],(pk,)),FacetRequest(f.anchor,f.identity,pk)))
    pk=packet('east','target',reverse=True);f=b.read(pk);assert f.status=='observed'
    refs.append((RegionSpec('chart:reverse','scope','east',1,LABELS[:2],(pk,)),FacetRequest(f.anchor,f.identity,pk)))
    # Declared local phase maps; identical values in some source charts
    # are not grounds for assuming factual/semantic alignment.
    A=rng.normal(size=(8,4))*.5
    basis=PhaseBasis(A,np.full(8,.125));small=PhaseBasis(A[:,:2],np.zeros(8))
    def atom(name,i,k=(2,2),basis0=basis,ratio=(1,1)):
        s,r=refs[i];return ScopedPhaseAtom(name,s,r,basis0,'common-phase-v1',k,ratio)
    return b,refs,basis,small,atom

def actual_point(b,a):
    f=b.read(a.request.packet);claims={k:v for k,status,v,_ in f.facets if status=='observed'}
    return np.array([claims.get(k,[np.nan]*3)for k in a.spec.labels])

def actual_phase(a,p):
    return (a.basis.matrix@(p@_SIMPLEX).ravel()+a.basis.bias)*Fraction(*a.ratio).numerator/Fraction(*a.ratio).denominator

def oracle(aa,qt,ct,points):
    by_name={a.name:a for a in aa};ph={n:actual_phase(a,points[n])for n,a in by_name.items()}
    terms=[]
    for d in range(len(next(iter(ph.values())))):
        v=sum(Fraction.from_float(float(ph[n][d]))*k for n,k in qt)-sum(Fraction.from_float(float(ph[n][d]))*k for n,k in ct)
        terms.append(cos(2*pi*float(v%1)))
    return fsum(terms)/len(terms)

def test_actual_multiscoped_source_union_proof_hashes_oracle_and_cold_owner(monkeypatch):
    b,refs,basis,small,atom=fixture();raw=b.dumps();ns=b._owner.namespace
    q=atom('query',0);c=atom('candidate',1);ctx=atom('context',2,ratio=(1,2))
    alias=replace(ctx,name='context-alias',spec=replace(ctx.spec,packets=(b' '+ctx.request.packet+b'\n',)),
                  request=replace(ctx.request,packet=b' '+ctx.request.packet+b'\n'),ratio=(2,4))
    aa=(q,c,ctx,alias);qt=(('query',1),('context',2));ct=(('candidate',1),('context-alias',2))
    kw=dict(namespace=ns,convention='common-phase-v1',planes=8,atoms=aa,query_terms=qt,candidate_terms=ct)
    stock=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def count(owner,p,*a,**kw):
        f=stock(owner,p,*a,**kw);reads.append((owner,p,f));return f
    def wire(self,*a,**kw):frames.append(self);return fw(self,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',count);monkeypatch.setattr(Frame,'wire',wire)
    x=issue(b,**kw);trace=list(reads)
    assert x.status=='current_explicit_multi_scope_expression' and x.source_calls==len(reads)==len(frames)==3
    assert len(x.atoms)==3 and x.atoms[-1].names==('context','context-alias')
    assert x.unique_coordinate_bits==sum(a.logical_bits for a in x.atoms)==24
    assert x.coordinate_wire_bytes==sum(len(a.cell_packet)for a in x.atoms)
    assert x.source_bytes==sum(len(p)+len(fw(f))for _,p,f in trace)
    assert not x.execution_permitted and all(not a.execution_permitted for a in x.atoms)
    assert x.shared_score[1]-x.shared_score[0]<x.independent_score[1]-x.independent_score[0]
    # q and candidate have same anchor and observed geometry, but distinct
    # time/actual source proof. They must not be silently correlated.
    assert x.atoms[0].anchor==x.atoms[1].anchor and x.atoms[0].cell_packet==x.atoms[1].cell_packet
    assert x.atoms[0].source.role!=x.atoms[1].source.role and x.atoms[0].source.pins!=x.atoms[1].source.pins
    assert x.shared_score[0]<.999
    for ev,(owner,p,f)in zip(x.reads,trace,strict=True):
        query=Query.parse(p);o=query.orientations[0]
        assert owner is b and (ev.query_sha,ev.status,ev.frame_sha,ev.pins,ev.role)==(
            sha256(p).hexdigest(),f.status,sha256(fw(f)).hexdigest(),f.pins,(query.scope,query.context,query.time,o.predicate,o.from_role,o.identity,o.to_role))
    for ev,read in zip(x.atoms,x.reads,strict=True):
        assert (ev.source.frame_sha,ev.source.pins,ev.source.role)==(read.frame_sha,read.pins,read.role)
    assert x.source_sha==sha(dict(version='goa.scoped-phase-sources.v1',namespace=ns,reads=tuple((a.query_sha,a.status,a.frame_sha,a.pins,a.role)for a in x.reads)))
    assert x.basis_sha==sha(dict(version='goa.scoped-phase-bases.v1',convention=kw['convention'],planes=8,
        manifest=tuple((a.name,next(e.scope_sha for e in x.atoms if a.name in e.names),(a.spec.key,a.spec.scope,a.spec.context,a.spec.time,a.spec.labels),a.basis.digest)for a in aa)))
    assert x.model_sha==sha(dict(version='goa.scoped-phase-model.v1',recipe=x.recipe_sha,bases=x.basis_sha,sources=x.source_sha,
        atoms=tuple(dict(names=a.names,scope=a.scope_sha,chart=a.chart,query=a.query_sha,anchor=a.anchor,identity=a.identity,basis=a.basis_sha,
            requested=a.requested_depths,actual=a.actual_depths,ratio=a.ratio,frame=a.source.frame_sha,pins=a.source.pins,role=a.source.role,wire=a.cell_packet.hex(),
            lift=a.lift,center=a.center,radius=a.radius)for a in x.atoms)))
    assert x.decision_sha==sha(dict(version='goa.scoped-phase-decision.v1',model=x.model_sha,independent=x.independent_score,shared=x.shared_score))
    points={a.name:actual_point(b,a)for a in aa};truth=oracle(aa,qt,ct,points)
    assert x.independent_score[0]<=truth<=x.independent_score[1] and x.shared_score[0]<=truth<=x.shared_score[1]
    clone=KnowledgeBody.loads(raw);reads.clear();frames.clear()
    assert verify(clone,receipt=x,**kw)==x and len(reads)==len(frames)==3 and all(a[0]is clone for a in reads)
    assert clone._owner is not b._owner and b.dumps()==raw
    # Same-value revision requalifies model/source, never historical hash.
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='c:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0);fresh=issue(b,**kw)
    assert fresh.basis_sha==x.basis_sha and fresh.recipe_sha==x.recipe_sha and fresh.shared_score==x.shared_score
    assert fresh.source_sha!=x.source_sha and fresh.model_sha!=x.model_sha and fresh.decision_sha!=x.decision_sha
    assert verify(b,receipt=x,**kw)is None and verify(clone,receipt=x,**kw)==x
    assert verify(b,receipt=replace(fresh,shared_score=(-1.,1.)),**kw)is None
    b.revoke(b.read(ctx.request.packet).pins[0]);denied=issue(b,**kw)
    assert denied.status.startswith('unqualified_phase_source:')and denied.model_sha is None and denied.decision_sha is None
    assert denied.source_calls==3 and len(denied.atoms)==2 and len(denied.reads)==3
    assert verify(b,receipt=fresh,**kw)is None


def test_same_packet_different_scope_representation_and_roles_never_cancel():
    b,refs,basis,small,atom=fixture(43103);ns=b._owner.namespace
    a=atom('a',0);alias=replace(a,name='b',request=replace(a.request,packet=b' '+a.request.packet))
    def run(x,y):
        return issue(b,namespace=ns,convention='common-phase-v1',planes=8,atoms=(x,y),query_terms=(('a',1),),candidate_terms=(('b',1),))
    yes=run(a,alias)
    assert yes.source_calls==1 and len(yes.atoms)==1 and yes.shared_score[0]>.99999999
    # Same exact native source Frame but distinct declared chart/view.
    other=replace(alias,spec=replace(alias.spec,key='different-chart'))
    no=run(a,other);assert no.source_calls==1 and len(no.atoms)==2 and no.shared_score[0]<.999
    assert no.atoms[0].source.frame_sha==no.atoms[1].source.frame_sha and no.atoms[0].scope_sha!=no.atoms[1].scope_sha
    # Same canonical query and chart but two precision/phase representations.
    for alt in (replace(alias,depths=(3,2)),replace(alias,ratio=(2,1)),replace(alias,basis=PhaseBasis(basis.matrix+.01,basis.bias))):
        x=run(a,alt);assert x.source_calls==1 and len(x.atoms)==2 and x.shared_score[0]<.999
    # Same underlying observed source pins, different direction/typed role.
    rev=atom('b',5);x=run(a,rev)
    assert x.source_calls==2 and len(x.atoms)==2 and x.shared_score[0]<.999
    assert x.atoms[0].source.pins==x.atoms[1].source.pins and x.atoms[0].source.role!=x.atoms[1].source.role
    assert x.atoms[0].cell_packet==x.atoms[1].cell_packet
    # Different namespace scope, same numerical anchor/geometry distinct.
    x=run(a,atom('b',4));assert x.source_calls==2 and len(x.atoms)==2 and x.shared_score[0]<.999
    # Different local chart dimension allowed only explicit common mapping.
    small_view=replace(alias,spec=replace(alias.spec,key='small-view',labels=(LABELS[0],)),basis=small,depths=(2,))
    x=run(a,small_view);assert x.source_calls==1 and len(x.atoms)==2
    pts={'a':actual_point(b,a),'b':actual_point(b,small_view)}
    truth=oracle((a,small_view),(('a',1),),(('b',1),),pts)
    assert x.shared_score[0]<=truth<=x.shared_score[1]
    # G87 exact common-chart control, source proofs and scores remain exact.
    # Different time cannot be represented in G87 one spec; use same
    # explicit canonical packet alias as compatibility baseline.
    g87=issue_current_phase_expression(b,namespace=ns,spec=a.spec,basis=basis,
        atoms=(PhaseSourceAtom('a',a.request,a.depths),PhaseSourceAtom('b',alias.request,alias.depths)),
        query_terms=(('a',1),),candidate_terms=(('b',1),))
    assert yes.shared_score==g87.shared_score and yes.independent_score==g87.independent_score
    assert yes.source_calls==g87.source_calls and yes.atoms[0].source==g87.atoms[0].source


def test_missing_partial_source_full_phase_completions_and_all_preflight_caps(monkeypatch):
    b,refs,basis,small,atom=fixture(43105);ns=b._owner.namespace
    a=atom('a',0);c=atom('b',3,ratio=(3,2));aa=(a,c)
    kw=dict(namespace=ns,convention='common-phase-v1',planes=8,atoms=aa,query_terms=(('a',2),),candidate_terms=(('b',-1),))
    x=issue(b,**kw)
    assert x.status=='current_explicit_multi_scope_expression'and x.atoms[1].actual_depths==(2,0)
    pa=actual_point(b,a);pc=actual_point(b,c)
    for i,j in product(range(9),repeat=2):
        if i+j>8:continue
        p=pc.copy();p[1]=[i/8,j/8,(8-i-j)/8]
        truth=oracle(aa,kw['query_terms'],kw['candidate_terms'],{'a':pa,'b':p})
        assert x.shared_score[0]<=truth<=x.shared_score[1] and x.independent_score[0]<=truth<=x.independent_score[1]
    strict=issue(b,**kw,missing='refuse')
    assert strict.status=='missing_requested_facet'and strict.source_calls==2 and len(strict.atoms)==1
    assert strict.model_sha is None and strict.decision_sha is None
    old_source=b.dumps();obs=next(o for op,o in decode(old_source)['actions']if op=='write'and o['source']=='e:0')
    unknown_packet=packet('west','unregistered');u=replace(c,request=replace(c.request,packet=unknown_packet),spec=replace(c.spec,packets=(unknown_packet,)))
    denied=issue(b,**dict(kw,atoms=(a,u)));assert denied.status.startswith('unqualified_phase_source:') and denied.source_calls==2 and len(denied.reads)==2 and len(denied.atoms)==1 and denied.decision_sha is None
    b.write(encode(dict(obs,revision=1)),expected_prior=0);assert issue(b,**kw)==x
    def forbidden(*args,**kwargs):raise AssertionError('malformed explicit scope performed HKB read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    for alt in (
        dict(atoms=(a,replace(c,convention='other'))),
        dict(atoms=(a,replace(c,basis=small))),
        dict(planes=9),dict(atoms=(a,replace(c,depths=(1,17)))),dict(atoms=(a,replace(c,ratio=(1,17)))),
        dict(atoms=(a,replace(c,name='a'))),
        dict(atoms=(a,replace(c,request=replace(a.request,identity=c.request.identity),spec=a.spec))),
        dict(query_terms=(('unknown',1),)),dict(query_terms=(('a',16),),candidate_terms=(('a',-16),('b',1))),
        dict(max_reads=129),dict(missing='unknown'),
    ):
        with pytest.raises(ValueError):issue(b,**dict(kw,**alt))
    for pp in (packet('east','sensor',time=3),packet('east','sensor',scope='other')):
        with pytest.raises(ValueError):issue(b,**dict(kw,atoms=(replace(a,request=replace(a.request,packet=pp),spec=replace(a.spec,packets=(pp,))),c)))
    # Global aggregate raw budget before any Query.parse/source read.
    huge=replace(a,request=replace(a.request,packet=b' '* (16<<20)+a.request.packet))
    with pytest.raises(ValueError):issue(b,**dict(kw,atoms=(huge,c)))
    # Requested representation bit cap honors independent different representations.
    atoms=tuple(replace(a,name=f'a{i}',spec=replace(a.spec,key=f'chart:{i}',labels=LABELS[:64]),basis=PhaseBasis(np.zeros((8,128)),np.zeros(8)),depths=(16,)*64)for i in range(5))
    with pytest.raises(ValueError):issue(b,**dict(kw,atoms=atoms,query_terms=tuple((x.name,1)for x in atoms[:3]),candidate_terms=tuple((x.name,1)for x in atoms[3:])))
    assert issue(b,**dict(kw,max_reads=1)).source_calls==0
    assert issue(b,**dict(kw,namespace='foreign')).source_calls==0
