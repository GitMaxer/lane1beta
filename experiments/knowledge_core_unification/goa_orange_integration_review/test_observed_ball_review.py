"""N31 independent current HKB ball radius/source and aggregate work checks."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import LABELS,Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec,_SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.observed_ball_atlas import AnchorBall,observed_ball_intersection
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_ball_atlas import setup
from experiments.knowledge_core_unification.goa_orange_integration.role_batch_fixture import world_batch


def current(b,s,g,c,**kw):return observed_ball_intersection(b,namespace=b._owner.namespace,spec=s,positive=g,candidates=c,**kw)


def values(b,s,r,reader=KnowledgeBody.read):
    f=reader(b,r.packet);d={k:v for k,status,v,_ in f.facets if status=='observed'}
    return np.array([d[k]if k in d else [np.nan]*3 for k in s.labels])


def test_exact_measured_radius_current_source_alias_clone_revision_and_revocation(monkeypatch):
    b,s,r=setup();raw=b.dumps();w=np.array([3.5,.25]);stock=KnowledgeBody.read;reads=[]
    def counted(owner,p,*a,**kw):f=stock(owner,p,*a,**kw);reads.append((owner,p,f));return f
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    center,ref=values(b,s,r[0],stock),values(b,s,r[3],stock);radius=sum(ww*float(np.dot(x-y,x-y))for x,y,ww in zip(center,ref,w,strict=True))+.013
    measured=AnchorBall(r[0],radius_from=r[3],slack=.013);g=(measured,)
    base=current(b,s,g,r[4:],weights=w,mode='dual');trace=list(reads)
    assert base.scope_complete and base.source_calls==len(trace)==4 and abs(base.radii2[0][0]-radius)<1e-14
    assert base.source_bytes==sum(len(p)+len(f.wire())for _,p,f in trace)and base.source_inspected==sum(f.inspected for _,_,f in trace)
    for ev,(owner,p,f)in zip((*base.anchors,*(x.source for x in base.rows)),trace,strict=True):
        q=Query.parse(p);o=q.orientations[0]
        assert owner is b and (ev.frame_sha,ev.pins,ev.role,ev.status)==(sha256(f.wire()).hexdigest(),f.pins,(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role),f.status)
    explicit=current(b,s,(AnchorBall(r[0],radius2=base.radii2[0][0]),),r[4:],weights=w,mode='dual')
    assert explicit.rows==base.rows and explicit.source_calls==3 and explicit.recipe_sha!=base.recipe_sha and len(explicit.anchors)==1
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n');ra=replace(r[3],packet=b'\t'+r[3].packet);ca=replace(r[4],packet=b' '+r[4].packet)
    altered=replace(measured,center=alias,radius_from=ra)
    # Center/radius canonical anchors may also appear in exclusion groups;
    # one proof per distinct canonical source, recipe/output invariant.
    ex=((AnchorBall(r[0],radius_from=r[3]),),)
    a=current(b,s,g,r[4:],exclusions=ex,weights=w,mode='pair');x=current(b,s,(altered,),(ca,r[5]),exclusions=((AnchorBall(alias,radius_from=ra),),),weights=w,mode='pair')
    assert a==x and len(a.anchors)==2 and a.source_calls==4
    clone=KnowledgeBody.loads(raw);reads.clear();assert current(clone,s,g,r[4:],weights=w,mode='dual')==base and all(q[0]is clone for q in reads)and len(reads)==4
    assert clone._owner is not b._owner
    # Same-value radius revision changes exact source receipt, not geometry.
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:q');b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=current(b,s,g,r[4:],weights=w,mode='dual')
    assert fresh.radii2==base.radii2 and fresh.recipe_sha==base.recipe_sha and fresh.rows==base.rows
    assert fresh.anchors[0]==base.anchors[0]and fresh.anchors[1]!=base.anchors[1]
    # Actual source value revision on both radius witnesses changes the
    # measured geometry, never the explicit caller numeric value/proof.
    for op,o in decode(b.dumps())['actions']:
        if op=='write'and o['left']=='src:q' and o['revision']==(1 if o['source']==obs['source']else 0):
            v=dict(o['after']);v[s.labels[0]]=[.2,.3,.5];b.write(encode(dict(o,after=v,revision=o['revision']+1)),expected_prior=o['revision'])
    new=current(b,s,g,r[4:],weights=w,mode='dual');newref=values(b,s,r[3],stock)
    expected=sum(ww*float(np.dot(x-y,x-y))for x,y,ww in zip(center,newref,w,strict=True))+.013
    assert abs(new.radii2[0][0]-expected)<1e-14 and new.radii2!=fresh.radii2
    assert current(b,s,(AnchorBall(r[0],radius2=base.radii2[0][0]),),r[4:],weights=w,mode='dual')==explicit
    # Radius anchor revocation blocks measured query, explicit radius still
    # only caller geometry not evidence of that revoked radius source.
    f=stock(b,r[3].packet);b.revoke(f.pins[0]);reads.clear();denied=current(b,s,g,r[4:],weights=w,mode='dual')
    assert denied.status=='unqualified_ball_anchor'and denied.source_calls==2 and not denied.rows and len(reads)==2
    assert current(b,s,(AnchorBall(r[0],radius2=base.radii2[0][0]),),r[4:],weights=w,mode='dual')==explicit
    assert not denied.execution_permitted and not explicit.execution_permitted


def distinct_fixture():
    names=('a','b','c','q','p1','p2','known');b=KnowledgeBody('g65-independent',(*names,*(f'src:{n}'for n in names)),{'loc':('observer','object')});vertices=.96*np.eye(3)+.04/3;coords=np.stack((vertices[0],vertices[1],vertices[2],np.ones(3)/3,np.ones(3)/3,np.ones(3)/3,vertices[0]));req=[]
    for i,k in enumerate(names):
        point=np.array([coords[i],np.ones(3)/3])@_SIMPLEX;keep=(1,)if k in('p1','p2')else(0,1)
        for g in range(2):b.write(witness('target',f'src:{k}',k,point[list(keep)].ravel(),f'{k}:{g}',labels=tuple(LABELS[j]for j in keep),source=f'{k}:{g}'))
        p=packet('target',f'src:{k}');f=b.read(p);req.append(FacetRequest(f.anchor,f.identity,p))
    return b,RegionSpec('target','scope','target',1,LABELS[:2],tuple(x.packet for x in req)),tuple(req)


def test_actual_joint_pair_multi_ball_exclusion_and_aggregate_work():
    b,s,r=distinct_fixture();raw=b.dumps();cands=r[4:];pair=tuple(AnchorBall(x,.2)for x in r[:2]);triple=tuple(AnchorBall(x,.5)for x in r[:3])
    full=current(b,s,pair,cands,mode='pair');none=current(b,s,pair,cands);assert tuple(x.state for x in full.rows)==(-1,-1,-1)and tuple(x.state for x in none.rows)==(0,0,-1)
    assert full.pair_checks==2 and full.source_calls==none.source_calls==5 and full.scope_complete
    limited=current(b,s,pair,cands,mode='pair',max_pair_checks=1);assert tuple(x.state for x in limited.rows)==(-1,0,-1)and limited.pair_checks==1 and limited.source_calls==5
    assert limited.anchors==full.anchors and all(x.source==y.source for x,y in zip(limited.rows,full.rows,strict=True))
    t=current(b,s,triple,cands,mode='dual');p=current(b,s,triple,cands,mode='pair');assert tuple(x.state for x in t.rows)==(-1,-1,-1)and tuple(x.state for x in p.rows)==(0,0,-1)
    assert t.dual_calls==2 and t.source_calls==p.source_calls==6
    limited=current(b,s,triple,cands,mode='dual',max_dual_calls=1);assert tuple(x.state for x in limited.rows)==(-1,0,-1)and limited.dual_calls==1
    broad=(AnchorBall(r[0],3.),);x=current(b,s,broad,cands,exclusions=(pair,),mode='pair');assert tuple(q.state for q in x.rows)==(1,1,1)
    assert all(not q.execution_permitted for q in x.rows)and not x.execution_permitted
    assert b.dumps()==raw
    # Current source scope includes explicit frames, not complete facets.
    extra=replace(s,packets=(*s.packets,packet('target','unregistered-src')))
    assert current(b,extra,pair,cands,mode='pair')==full
    f=b.read(r[4].packet);b.revoke(f.pins[0]);denied=current(b,s,pair,cands,mode='pair');assert denied.status=='partial_scope'and denied.rows[0].state is None and not denied.scope_complete


def test_measured_complete_geometry_and_preflight_refusals(monkeypatch):
    b,z,_=world_batch(seed=23273,n=12,nq=2,B=1);k=z[0][0];r=(k.query,*k.candidates);w=np.array([.5,2.,4.]);g=(AnchorBall(r[0],radius_from=r[1],slack=.01),AnchorBall(r[2],radius_from=r[3],slack=.02));c=r[4:]
    a=current(b,k.spec,g,c,weights=w,mode='dual');assert a.source_calls==4+len(c) and a.scope_complete and a.dual_calls==0
    centers=[values(b,k.spec,x.center)for x in g];radii=[sum(ww*float(np.dot(u-v,u-v))for u,v,ww in zip(center,values(b,k.spec,ball.radius_from),w,strict=True))+ball.slack for center,ball in zip(centers,g,strict=True)]
    for row,req in zip(a.rows,c,strict=True):
        p=values(b,k.spec,req);d=max(sum(ww*float(np.dot(u-v,u-v))for u,v,ww in zip(p,center,w,strict=True))-rad for center,rad in zip(centers,radii,strict=True))
        assert abs(d)>1e-8 and row.state==(1 if d<0 else -1)
    b,s,r=setup();ns=b._owner.namespace;g=(AnchorBall(r[0],radius_from=r[3]),);before=b.dumps();reads=[];stock=KnowledgeBody.read
    def counted(owner,p,*a,**kw):reads.append(p);return stock(owner,p,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    assert observed_ball_intersection(b,namespace='foreign',spec=s,positive=g,candidates=r[4:]).source_calls==0
    assert current(b,s,g,r[4:],max_reads=3).source_calls==0
    for p in (packet('target','src:known',scope='other'),packet('target','src:known',time=2),packet('target','src:known',reverse=True),packet('other','src:known'),packet('target','src:known',uncertain=True)):
        cand=replace(r[5],packet=p);sp=replace(s,packets=(*s.packets,p))
        with pytest.raises(ValueError):current(b,sp,g,(r[4],cand))
    with pytest.raises(ValueError):current(b,s,g,(r[4],replace(r[5],packet=b' '+r[0].packet,identity='wrong')))
    for bad in (AnchorBall(r[0]),AnchorBall(r[0],1.,r[3]),AnchorBall(r[0],-1.),AnchorBall(r[0],1e9,slack=1.),AnchorBall(r[0],float('nan')),AnchorBall(r[0],radius_from=r[3],slack=True)):
        with pytest.raises(ValueError):current(b,s,(bad,),r[4:])
    for kw in (dict(weights=[1.]),dict(weights=[1.,-1.]),dict(max_reads=True),dict(max_pair_checks=65537),dict(max_dual_calls=257),dict(exclusions=(g,)*9),dict(exclusions=((g[0],)*16,(g[0],)*16)),dict(mode='other')):
        with pytest.raises(ValueError):current(b,s,g,r[4:],**kw)
    assert not reads and b.dumps()==before
    # Missing observed center/radius cannot become a guessed prototype.
    for bad in (AnchorBall(r[4],.1),AnchorBall(r[0],radius_from=r[4]),AnchorBall(replace(r[0],identity='wrong'),.1)):
        x=current(b,s,(bad,),r[5:]);assert x.status=='unqualified_ball_anchor'and not x.rows
    x=current(b,s,g,(r[4],replace(r[5],identity='wrong')));assert x.status=='partial_scope'and x.rows[1].state is None
    # Oversized raw and declared scope before parser/read.
    def forbidden(*a,**kw):raise AssertionError('oversized explicit scope attempted parse/read')
    monkeypatch.setattr(Query,'parse',forbidden);monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    def pad(p):return p+b' '*(65536-len(p))
    fake=tuple(FacetRequest(f'anchor{i}',f'id{i}',pad(packet('target',f'fake{i}')))for i in range(256))
    with pytest.raises(ValueError):current(b,s,g,fake)
    with pytest.raises(ValueError):current(b,replace(s,packets=(pad(s.packets[0]),)*257),g,r[4:])


def test_metric_copy_before_source_reads(monkeypatch):
    b,s,r=setup();w=np.array([3.5,.25]);g=(AnchorBall(r[0],radius_from=r[3],slack=.013),)
    before=current(b,s,g,r[4:],weights=w,mode='dual');original=KnowledgeBody.read;reads=[]
    def mutate_caller_metric(owner,p,*a,**kw):
        if not reads:w[:]=[99.,100.]
        reads.append(p);return original(owner,p,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',mutate_caller_metric)
    after=current(b,s,g,r[4:],weights=w,mode='dual')
    assert np.array_equal(w,[99.,100.])and after==before and len(reads)==4
