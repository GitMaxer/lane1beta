"""Independent G77 actual current compact source and geometric scope proof."""
from dataclasses import replace
from hashlib import sha256
from itertools import product
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode,LABELS
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec,_SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.observed_mixed_atlas import MixedGroup,observed_mixed_intersection
from experiments.knowledge_core_unification.goa_orange_integration.observed_constraint_atlas import AnchorComparison
from experiments.knowledge_core_unification.goa_orange_integration.observed_ball_atlas import AnchorBall
from experiments.knowledge_core_unification.goa_orange_integration.observed_compact_mixed_atlas import observed_compact_mixed_intersection as compact
from experiments.knowledge_core_unification.goa_orange_integration import triangular_facet_wire as tri,quantized_facet_wire as box
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_ball_atlas import setup
from experiments.knowledge_core_unification.goa_orange_integration_review.test_observed_ball_review import distinct_fixture,values

def direct_group(b,s,g,w):
    comparisons=tuple((values(b,s,x.near),values(b,s,x.far),x.slack)for x in g.comparisons)
    balls=tuple((values(b,s,x.center),x.radius2 if x.radius_from is None else float(np.sum(np.sum((values(b,s,x.center)-values(b,s,x.radius_from))**2,axis=-1)*w)),x.slack)for x in g.balls)
    def inside(p):
        for a,z,slack in comparisons:
            if np.sum(((p-a)@_SIMPLEX)**2)-np.sum(((p-z)@_SIMPLEX)**2)>slack:return False
        for c,radius,slack in balls:
            if np.sum(np.sum((p-c)**2,axis=-1)*w)>radius+slack:return False
        return True
    return inside

def check_completions(b,s,positive,exclusions,candidates,w,out):
    tests=(direct_group(b,s,positive,w),*(direct_group(b,s,g,w)for g in exclusions))
    grid=np.array([(i/8,j/8,(8-i-j)/8)for i in range(9)for j in range(9-i)])
    n=0
    for request,row in zip(candidates,out.rows,strict=True):
        if row.state not in (-1,1):continue
        point=values(b,s,request);missing=np.flatnonzero(~np.isfinite(point).all(-1))
        for completion in product(grid,repeat=len(missing)):
            p=point.copy()
            for i,z in zip(missing,completion,strict=True):p[i]=z
            yes=tests[0](p)and not any(f(p)for f in tests[1:])
            assert (1 if yes else -1)==row.state
            n+=1
    return n

def test_exact_source_union_missing_free_vs_refuse_and_sampled_completions(monkeypatch):
    b,s,r=distinct_fixture();raw=b.dumps();weights=np.array([.5,3.]);c=r[4:]
    impossible=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),))
    broad=MixedGroup((AnchorComparison(r[0],r[1],slack=10.),),(AnchorBall(r[0],3.),))
    stock=KnowledgeBody.read;reads=[]
    def count(owner,p,*a,**kw):
        f=stock(owner,p,*a,**kw);reads.append((owner,p,f));return f
    monkeypatch.setattr(KnowledgeBody,'read',count)
    kw=dict(namespace=b._owner.namespace,spec=s,positive=broad,exclusions=(impossible,),candidates=c,weights=weights)
    full=observed_mixed_intersection(b,**kw,mode='dual')
    reads.clear();out=compact(b,**kw,precision=(3,3),mode='joint');trace=list(reads)
    assert out.source_calls==full.source_calls==len(trace)==5 and out.anchors==full.anchors
    assert out.source_bytes==full.source_bytes==sum(len(p)+len(f.wire())for _,p,f in trace)
    assert out.source_inspected==full.source_inspected==sum(f.inspected for _,_,f in trace)
    assert out.original_recipe_sha==full.recipe_sha and out.scope_complete and not out.execution_permitted
    assert tuple(q.state for q in out.rows)[:2]==(1,1)
    assert tuple(q.actual_precision for q in out.rows)==((0,3),(0,3),(3,3))
    assert tuple(q.logical_bits for q in out.rows)==(6,6,12)
    assert out.logical_bits==sum(q.logical_bits for q in out.rows)and out.coordinate_wire_bytes==sum(len(q.cell_packet)for q in out.rows)
    for ev,(owner,p,f)in zip((*out.anchors,*(q.source for q in out.rows)),trace,strict=True):
        query=Query.parse(p);o=query.orientations[0]
        assert owner is b and (ev.frame_sha,ev.pins,ev.role)==(sha256(f.wire()).hexdigest(),f.pins,(query.scope,query.context,query.time,o.predicate,o.from_role,o.identity,o.to_role))
    for req,row,fullrow in zip(c,out.rows,full.rows,strict=True):
        assert row.source==fullrow.source and not row.execution_permitted
        candidate_binding=sha256(encode(dict(version='goa.compact-mixed-candidate.v1',recipe=out.recipe_sha,query=sha256(Query.parse(req.packet).wire()).hexdigest(),anchor=req.anchor,identity=req.identity,frame=row.source.frame_sha,wire=row.cell_packet.hex()))).hexdigest()
        assert row.binding_sha==candidate_binding
        assert tri.decode_triangle_wire(row.cell_packet).depths==row.actual_precision
    assert out==compact(b,**kw,precision=(3,3),mode='joint',engine='vectorized')
    strict=compact(b,**kw,precision=(3,3),mode='joint',missing='refuse')
    assert strict.status=='partial_scope' and tuple(q.state for q in strict.rows)[:2]==(None,None)
    assert strict.source_calls==out.source_calls and strict.anchors==out.anchors
    assert all(x.cell_packet is None and x.binding_sha is None and x.actual_precision==() and x.reason=='missing_requested_facet' for x in strict.rows[:2])
    assert strict.logical_bits==12
    zero=compact(b,**kw,precision=(0,3),mode='joint',missing='refuse')
    assert zero.scope_complete and tuple(x.actual_precision for x in zero.rows)==((0,3),)*3
    bx=compact(b,**kw,precision=(2,2),codec='box')
    assert bx.logical_bits==out.logical_bits and bx.source_calls==out.source_calls and bx.anchors==out.anchors
    assert all(box.decode_precision(q.cell_packet)[1]==q.actual_precision for q in bx.rows)
    # Strict compact decisions must agree on every independently completed source sample.
    checked=0
    for pos,ex in ((broad,(impossible,)),(impossible,()),(broad,()),(broad,(broad,))):
        for codec,precision,mode in (('box',(2,2),'independent'),('triangle',(3,3),'independent'),('triangle',(3,3),'joint'),('triangle',(16,16),'joint')):
            a=compact(b,**dict(kw,positive=pos,exclusions=ex),precision=precision,codec=codec,mode=mode)
            checked+=check_completions(b,s,pos,ex,c,weights,a)
    assert checked>=270 and b.dumps()==raw
    print('independently checked strict source completions',checked)

def test_binding_scope_revision_caps_and_owner_boundary(monkeypatch):
    b,s,r=setup();raw=b.dumps();ns=b._owner.namespace;weights=np.array([1.,.5])
    pos=MixedGroup((AnchorComparison(r[0],r[1],slack=10.),),(AnchorBall(r[0],radius_from=r[3],slack=.00001),))
    c=(r[1],r[4],r[5]);kw=dict(namespace=ns,spec=s,positive=pos,candidates=c,weights=weights,precision=(16,16),mode='joint')
    a=compact(b,**kw);clone=KnowledgeBody.loads(raw)
    assert compact(clone,**kw)==a and clone._owner is not b._owner
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n')
    assert compact(b,**dict(kw,positive=replace(pos,balls=(replace(pos.balls[0],center=alias),))))==a
    extra=replace(s,packets=(*s.packets,packet('target','unknown-src')))
    assert compact(b,**dict(kw,spec=extra))==a
    # Candidate cell binding is not current model/decision authority.
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:q')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=compact(b,**kw)
    assert fresh.recipe_sha==a.recipe_sha and fresh.radii2==a.radii2 and fresh.anchors!=a.anchors
    assert all(x.binding_sha==y.binding_sha for x,y in zip(fresh.rows,a.rows))
    # Actual new measured radius changes strict status on the first candidate
    # while that candidate's exact Frame/wire and cell hash do not change.
    for op,o in decode(b.dumps())['actions']:
        if op=='write'and o['left']=='src:q' and o['revision']==(1 if o['source']==obs['source']else 0):
            after=dict(o['after']);after[s.labels[0]]=[0.,1.,0.]
            b.write(encode(dict(o,after=after,revision=o['revision']+1)),expected_prior=o['revision'])
    revised=compact(b,**kw)
    assert revised.radii2!=fresh.radii2 and revised.anchors!=fresh.anchors
    assert revised.rows[0].state!=fresh.rows[0].state and revised.rows[0].binding_sha==fresh.rows[0].binding_sha
    assert revised.rows[0].source==fresh.rows[0].source and revised.rows[0].cell_packet==fresh.rows[0].cell_packet
    assert revised.model_sha!=fresh.model_sha and revised.rows[0].decision_sha!=fresh.rows[0].decision_sha
    # Revision of candidate itself changes cell binding even with equal coordinates.
    obs2=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:partial')
    b.write(encode(dict(obs2,revision=1)),expected_prior=0);new=compact(b,**kw)
    assert new.rows[1].cell_packet==revised.rows[1].cell_packet and new.rows[1].binding_sha!=revised.rows[1].binding_sha
    assert not new.execution_permitted and all(not row.execution_permitted for row in new.rows)
    # Measured reference revocation blocks entire model; explicit numeric radius does not claim it.
    explicit=replace(pos,balls=(AnchorBall(r[0],radius2=new.radii2[0][0]),))
    b.revoke(b.read(r[3].packet).pins[0]);denied=compact(b,**kw)
    assert denied.status=='unqualified_mixed_anchor' and not denied.rows
    assert denied.model_sha is None
    ep=compact(b,**dict(kw,positive=explicit));assert ep.scope_complete and ep.rows[0].state==new.rows[0].state
    b.revoke(b.read(r[4].packet).pins[0]);refused=compact(b,**dict(kw,positive=explicit))
    assert refused.status=='partial_scope' and refused.rows[1].state is None and refused.rows[1].binding_sha is None
    def forbidden(*a,**kw):raise AssertionError('malformed explicit scope read source')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    for alt in (dict(precision=(1.,2.)),dict(precision=(1,17)),dict(codec='box',mode='joint'),dict(max_solver_calls=257),dict(exclusions=(pos,)*9),dict(positive=replace(pos,comparisons=(pos.comparisons[0],)*16)),dict(exclusions=(replace(pos,balls=(AnchorBall(r[0],radius2=-.1),)),))):
        with pytest.raises(ValueError):compact(b,**dict(kw,**alt))
    for pp in (packet('target','src:known',time=2),packet('target','src:known',scope='other'),packet('target','src:known',reverse=True)):
        with pytest.raises(ValueError):compact(b,**dict(kw,spec=replace(s,packets=(*s.packets,pp)),candidates=(r[4],replace(r[5],packet=pp))))
    contrad=replace(r[1],packet=b' '+r[1].packet,identity=r[5].identity)
    with pytest.raises(ValueError):compact(b,**dict(kw,candidates=(contrad,r[4])))
    assert compact(b,**dict(kw,namespace='foreign')).source_calls==0
    assert compact(b,**dict(kw,max_reads=3)).source_calls==0

def verify_model_decision_hashes(b,s,positive,exclusions,candidates,weights,out,codec,mode,cap=256):
    geometry=[]
    for group,radii in zip((positive,*exclusions),out.radii2,strict=True):
        A=[];lo=[];hi=[]
        for comp in group.comparisons:
            a=(values(b,s,comp.near)@_SIMPLEX).ravel();z=(values(b,s,comp.far)@_SIMPLEX).ravel()
            normal=2*(z-a);high=float(z@z-a@a+float(comp.slack))
            low=min(float(np.min(normal.reshape(-1,2)@_SIMPLEX.T,axis=-1).sum())-1.,high-1.)
            A.append(normal.tolist());lo.append(low);hi.append(high)
        centers=[values(b,s,ball.center).tolist()for ball in group.balls]
        geometry.append((A,lo,hi,centers,list(radii)))
    model=sha256(encode(dict(version='goa.compact-mixed-model.v1',recipe=out.recipe_sha,
        anchors=tuple((a.frame_sha,a.pins,a.role)for a in out.anchors),radii=out.radii2,geometry=tuple(geometry)))).hexdigest()
    assert model==out.model_sha
    used=0
    for row in out.rows:
        if row.state is None:
            assert row.decision_sha is None;continue
        cert=[]
        for d in row.decisions:
            if codec=='triangle':cert.append(dict(state=d.state,method=d.method,lower=d.certified_lower,weights=d.certificate_weights,solvers=d.solver_calls))
            else:cert.append(dict(state=d.state,linear_lower=tuple(map(float,d.linear_lower)),linear_upper=tuple(map(float,d.linear_upper)),ball_lower=tuple(map(float,d.ball_lower)),ball_upper=tuple(map(float,d.ball_upper))))
        expected=sha256(encode(dict(version='goa.compact-mixed-decision.v1',cell=row.binding_sha,model=model,mode=mode,solver_budget=cap-used,decisions=cert,state=row.state))).hexdigest()
        assert row.decision_sha==expected
        if codec=='triangle':used+=sum(d.solver_calls for d in row.decisions)
    assert used==out.solver_calls

def test_distinct_model_and_decision_bindings_and_aggregate_solver_budget():
    b,s,r=distinct_fixture();raw=b.dumps();weights=np.array([.5,3.]);c=r[4:]
    impossible=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),))
    broad=MixedGroup((AnchorComparison(r[0],r[1],slack=10.),),(AnchorBall(r[0],3.),))
    kw=dict(namespace=b._owner.namespace,spec=s,positive=broad,exclusions=(impossible,),candidates=c,weights=weights)
    a=compact(b,**kw,precision=(3,3),mode='joint')
    verify_model_decision_hashes(b,s,broad,(impossible,),c,weights,a,'triangle','joint')
    limited=compact(b,**kw,precision=(3,3),mode='joint',max_solver_calls=3)
    verify_model_decision_hashes(b,s,broad,(impossible,),c,weights,limited,'triangle','joint',cap=3)
    assert limited.solver_calls==3 and limited.model_sha==a.model_sha
    assert tuple(x.state for x in limited.rows)[:2]==(1,0)
    assert all(x.binding_sha==y.binding_sha and x.decision_sha!=y.decision_sha for x,y in zip(limited.rows,a.rows))
    assert limited.source_calls==a.source_calls and limited.anchors==a.anchors
    ind=compact(b,**kw,precision=(3,3),mode='independent')
    verify_model_decision_hashes(b,s,broad,(impossible,),c,weights,ind,'triangle','independent')
    assert ind.model_sha==a.model_sha and all(x.binding_sha==y.binding_sha and x.decision_sha!=y.decision_sha for x,y in zip(ind.rows,a.rows))
    bx=compact(b,**kw,precision=(2,2),codec='box')
    verify_model_decision_hashes(b,s,broad,(impossible,),c,weights,bx,'box','independent')
    assert bx.model_sha!=a.model_sha
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:a')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=compact(b,**kw,precision=(3,3),mode='joint')
    verify_model_decision_hashes(b,s,broad,(impossible,),c,weights,fresh,'triangle','joint')
    assert fresh.model_sha!=a.model_sha and fresh.radii2==a.radii2
    assert all(x.binding_sha==y.binding_sha and x.decision_sha!=y.decision_sha and x.state==y.state for x,y in zip(fresh.rows,a.rows))
    assert compact(b,**kw,precision=(3,3),mode='joint',engine='vectorized')==fresh
    b.revoke(b.read(r[0].packet).pins[0]);denied=compact(b,**kw,precision=(3,3),mode='joint')
    assert denied.model_sha is None and not denied.rows
