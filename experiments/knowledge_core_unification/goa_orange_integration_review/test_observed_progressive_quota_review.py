"""Independent G80/G82 typed-source quota, decoded stages and model binding."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.cross_space import _SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet
from experiments.knowledge_core_unification.goa_orange_integration.observed_mixed_atlas import MixedGroup,observed_mixed_intersection
from experiments.knowledge_core_unification.goa_orange_integration.observed_constraint_atlas import AnchorComparison
from experiments.knowledge_core_unification.goa_orange_integration.observed_ball_atlas import AnchorBall
from experiments.knowledge_core_unification.goa_orange_integration.observed_progressive_mixed_atlas import observed_progressive_mixed_intersection as progressive
from experiments.knowledge_core_unification.goa_orange_integration.progressive_triangle_wire import decode_triangle_prefix_stream
from experiments.knowledge_core_unification.goa_orange_integration.sparse_triangle_stream import decode_sparse_triangle_stream
from experiments.knowledge_core_unification.goa_orange_integration.triangular_facet_geometry import triangle_membership
from experiments.knowledge_core_unification.goa_orange_integration.region import Region,SourcePin
from experiments.knowledge_core_unification.goa_orange_integration_review.test_observed_ball_review import distinct_fixture,values
from experiments.knowledge_core_unification.goa_orange_integration_review.test_observed_compact_mixed_review import check_completions


def independent_model(b,s,groups,w,out):
    built=[]
    for group,radii in zip(groups,out.radii2,strict=True):
        A=[];lo=[];hi=[]
        for comp in group.comparisons:
            a=(values(b,s,comp.near)@_SIMPLEX).ravel();z=(values(b,s,comp.far)@_SIMPLEX).ravel()
            normal=2*(z-a);high=float(z@z-a@a+float(comp.slack))
            low=min(float(np.min(normal.reshape(-1,2)@_SIMPLEX.T,axis=-1).sum())-1.,high-1.)
            A.append(normal);lo.append(low);hi.append(high)
        centers=np.stack([values(b,s,ball.center)for ball in group.balls])
        built.append((Region(s.key,np.array(A),np.array(lo),np.array(hi),(SourcePin('independent','test'),)),centers,np.array(radii)))
    geometry=tuple((reg.a.tolist(),reg.lo.tolist(),reg.hi.tolist(),c.tolist(),r.tolist())for reg,c,r in built)
    model=sha256(encode(dict(version='goa.progressive-mixed-model.v1',recipe=out.original_recipe_sha,
        anchors=tuple((x.frame_sha,x.pins,x.role)for x in out.anchors),radii=out.radii2,geometry=geometry))).hexdigest()
    assert model==out.model_sha
    return built


def verify_stages(b,s,groups,w,reqs,out,decoder):
    models=independent_model(b,s,groups,w,out)
    callbacks=bits=bytes_=0
    for req,row in zip(reqs,out.rows,strict=True):
        if row.state is None:
            assert row.path_stream is None and row.decision_sha is None and not row.stages;continue
        cells=decoder(row.path_stream)
        assert not row.execution_permitted and len(cells)==row.stages[-1].callbacks
        callbacks+=len(cells);bits+=cells[-1].logical_bits;bytes_+=len(row.path_stream)
        cert=[]
        for stage in row.stages:
            e=cells[stage.callbacks-1]
            assert e.depths==stage.depths and e.logical_bits==stage.logical_bits<=stage.effective_budget<=stage.budget
            expected=tuple(triangle_membership(reg,c,r,e,weights=w)for reg,c,r in models)
            assert expected==stage.decisions
            state=min((expected[0].state,*(-d.state for d in expected[1:])))
            assert state==stage.state
            cert.append(dict(budget=stage.budget,effective_budget=stage.effective_budget,bits=stage.logical_bits,state=stage.state,callbacks=stage.callbacks,depths=stage.depths,
                 groups=tuple(dict(state=x.state,linear_lower=tuple(map(float,x.linear_lower)),linear_upper=tuple(map(float,x.linear_upper)),ball_lower=tuple(map(float,x.ball_lower)),ball_upper=tuple(map(float,x.ball_upper)))for x in stage.decisions)))
        binding=sha256(encode(dict(version='goa.progressive-mixed-decision.v1',recipe=out.recipe_sha,model=out.model_sha,
                 query=sha256(Query.parse(req.packet).wire()).hexdigest(),anchor=req.anchor,identity=req.identity,frame=row.source.frame_sha,
                 stream=row.path_stream.hex(),stages=tuple(cert)))).hexdigest()
        assert binding==row.decision_sha and row.state==row.stages[-1].state
        assert all(x.logical_bits<=y.logical_bits and x.callbacks<=y.callbacks for x,y in zip(row.stages,row.stages[1:]))
    assert (callbacks,bits,bytes_)==(out.callbacks,out.logical_bits,out.path_wire_bytes)


def test_current_observed_quota_nested_dense_sparse_exact_stage_oracle(monkeypatch):
    b,s,r=distinct_fixture();raw=b.dumps();weights=np.array([.5,3.]);c=r[4:]
    p=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),))
    kw=dict(namespace=b._owner.namespace,spec=s,positive=p,candidates=c,weights=weights,budgets=(4,8,16,24,32,64),round_facets=1)
    stock=KnowledgeBody.read;reads=[]
    def count(owner,packet,*a,**kw):
        f=stock(owner,packet,*a,**kw);reads.append((owner,packet,f));return f
    monkeypatch.setattr(KnowledgeBody,'read',count)
    full=observed_mixed_intersection(b,namespace=kw['namespace'],spec=s,positive=p,candidates=c,weights=weights,mode='dual')
    reads.clear();a=progressive(b,**kw,budget_basis='observed',stream_codec='dense',policy='active');trace=list(reads)
    assert a.source_calls==full.source_calls==len(trace)==5 and a.source_bytes==full.source_bytes
    assert a.anchors==full.anchors and a.original_recipe_sha==full.recipe_sha and a.scope_complete
    for ev,(owner,packet0,f)in zip((*a.anchors,*(q.source for q in a.rows)),trace,strict=True):
        q=Query.parse(packet0);o=q.orientations[0]
        assert owner is b and (ev.frame_sha,ev.pins,ev.role)==(sha256(f.wire()).hexdigest(),f.pins,(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role))
    for row in a.rows[:2]:
        assert tuple(q.effective_budget for q in row.stages)==(2,4,8,12,16,32)
        assert tuple(q.logical_bits for q in row.stages)==(2,4,8,12,16,32)
        assert all(q.depths[0]==0 for q in row.stages)
    for row in a.rows[2:]:assert tuple(q.effective_budget for q in row.stages)==kw['budgets']
    verify_stages(b,s,(p,),weights,c,a,decode_triangle_prefix_stream)
    for policy in ('uniform','static','active'):
        for basis in ('requested','observed'):
            d=progressive(b,**kw,budget_basis=basis,stream_codec='dense',policy=policy)
            q=progressive(b,**kw,budget_basis=basis,stream_codec='sparse',policy=policy)
            assert d.model_sha==q.model_sha==a.model_sha and d.recipe_sha!=q.recipe_sha
            assert d.source_calls==q.source_calls==a.source_calls and d.anchors==q.anchors==a.anchors
            for x,y in zip(d.rows,q.rows,strict=True):
                assert x.source==y.source and x.stages==y.stages and x.decision_sha!=y.decision_sha
                assert decode_triangle_prefix_stream(x.path_stream)==decode_sparse_triangle_stream(y.path_stream)
                assert len(y.path_stream)<=len(x.path_stream)
            verify_stages(b,s,(p,),weights,c,q,decode_sparse_triangle_stream)
            check_completions(b,s,p,(),c,weights,q)
    limited=progressive(b,**kw,budget_basis='observed',policy='active',max_callbacks=8)
    for row in limited.rows[:2]:
        assert row.stages[-1].logical_bits==16 and row.stages[-1].callbacks==8 and row.reason=='callback_cap_unknown'
        assert row.stages[-1].effective_budget==32
    strict=progressive(b,**kw,missing='refuse')
    assert strict.status=='partial_scope'and all(x.state is None and not x.path_stream and not x.decision_sha for x in strict.rows[:2])
    assert strict.source_calls==a.source_calls and b.dumps()==raw


def test_progressive_model_source_revision_caps_scope_and_canonical_alias():
    b,s,r=distinct_fixture();raw=b.dumps();weights=np.array([1.,.5]);c=r[4:]
    p=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],radius_from=r[3],slack=.01),))
    kw=dict(namespace=b._owner.namespace,spec=s,positive=p,candidates=c,weights=weights,budgets=(4,12,24),budget_basis='observed',stream_codec='sparse')
    a=progressive(b,**kw);clone=KnowledgeBody.loads(raw)
    assert progressive(clone,**kw)==a and clone._owner is not b._owner
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n')
    assert progressive(b,**dict(kw,positive=replace(p,balls=(replace(p.balls[0],center=alias),))))==a
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:q')
    b.write(encode(dict(obs,revision=1)),expected_prior=0);fresh=progressive(b,**kw)
    assert fresh.model_sha!=a.model_sha and fresh.radii2==a.radii2 and fresh.recipe_sha==a.recipe_sha
    assert all(x.path_stream==y.path_stream and x.decision_sha!=y.decision_sha for x,y in zip(fresh.rows,a.rows))
    obs2=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:p1')
    b.write(encode(dict(obs2,revision=1)),expected_prior=0);new=progressive(b,**kw)
    assert new.model_sha==fresh.model_sha and new.rows[0].path_stream==fresh.rows[0].path_stream and new.rows[0].decision_sha!=fresh.rows[0].decision_sha
    assert new.rows[1:]==fresh.rows[1:]
    b.revoke(b.read(r[3].packet).pins[0]);denied=progressive(b,**kw)
    assert denied.status=='unqualified_mixed_anchor'and denied.model_sha is None and not denied.rows
    ep=replace(p,balls=(AnchorBall(r[0],radius2=new.radii2[0][0]),))
    b.revoke(b.read(r[4].packet).pins[0]);denied=progressive(b,**dict(kw,positive=ep))
    assert denied.status=='partial_scope'and denied.rows[0].state is None and denied.rows[0].decision_sha is None
    def forbidden(*a,**kw):raise AssertionError('malformed explicit scope read')
    from unittest.mock import patch
    with patch.object(KnowledgeBody,'read',forbidden):
        for alt in (dict(budgets=(2,4)),dict(budgets=(4,4)),dict(budgets=(4,3)),dict(budgets=(4,66)),dict(budgets=tuple(range(4,38,2))),dict(max_callbacks=17),dict(round_facets=3),dict(budget_basis='unknown'),dict(stream_codec='unknown'),dict(exclusions=(p,)*9)):
            with pytest.raises(ValueError):progressive(b,**dict(kw,**alt))
        for pp in (packet('target','src:known',time=2),packet('target','src:known',scope='other'),packet('target','src:known',reverse=True)):
            with pytest.raises(ValueError):progressive(b,**dict(kw,spec=replace(s,packets=(*s.packets,pp)),candidates=(r[4],replace(r[6],packet=pp))))
        assert progressive(b,**dict(kw,namespace='foreign')).source_calls==0
        assert progressive(b,**dict(kw,max_reads=3)).source_calls==0
