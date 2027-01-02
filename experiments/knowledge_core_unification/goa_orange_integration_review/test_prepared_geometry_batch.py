"""Independent actual owner/source and numeric reuse diagnostics."""
from dataclasses import replace
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,Frame
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange_integration import current_geometry_batch as g
from experiments.knowledge_core_unification.goa_orange_integration import prepared_geometry_batch as p
from experiments.knowledge_core_unification.goa_orange_integration.multi_scope_phase_expression import ScopedPhaseAtom
from experiments.knowledge_core_unification.goa_orange_integration_review.test_current_geometry_batch_pool_review import fixture


def setup(seed=None):
    b,s,r,t,u,basis,m,f,rev=fixture(seed);ns=b._owner.namespace
    pair=g.PhasePairPlan(s,r[0],basis,basis,(3,3),ratio=(1,2))
    a=ScopedPhaseAtom('a',s,r[0],basis,'explicit',(3,3));c=ScopedPhaseAtom('c',t,u[0],basis,'explicit',(3,3))
    multi=g.MultiScopePhasePlan('explicit',8,(a,c),(('a',1),),(('c',1),))
    refused=g.PhaseRankPlan(s,r[3],(r[0],r[1]),basis,(3,3),k=1)
    denied=replace(pair,request=r[3],missing='refuse')
    return b,ns,s,r,t,u,(m,f,pair,multi,rev,refused,denied)


def revision(b,source,rev=1):
    obs=next(o for op,o in decode(b.dumps())['actions']if op=='write'and o['source']==source and o['revision']==rev-1)
    b.write(encode(dict(obs,revision=rev)),expected_prior=rev-1)


def instrument(monkeypatch):
    old=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def read(owner,packet,*a,**kw):
        x=old(owner,packet,*a,**kw);reads.append((owner,packet,x));return x
    def wire(self,*a,**kw):frames.append(self);return fw(self,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',read);monkeypatch.setattr(Frame,'wire',wire)
    return reads,frames,fw


def test_exact_all_plans_hits_read_every_actual_dependency_and_preflight(monkeypatch):
    b,ns,s,r,t,u,plans=setup();raw=b.dumps();reads,frames,fw=instrument(monkeypatch)
    expected=g.execute_current_geometry_batch(b,namespace=ns,plans=plans)
    stock_reads=tuple(q for _,q,_ in reads);reads.clear();frames.clear()
    session=p.PreparedGeometryBatch(b,ns)
    first=session.execute(b,namespace=ns,plans=plans)
    assert first.batch==expected and first.numeric_hits==0 and first.numeric_computations==len(plans)
    assert first.cached_plans==len(plans) and 0<first.cached_bytes_proxy<16<<20
    assert tuple(q for _,q,_ in reads)==stock_reads and len(reads)==len(frames)==expected.actual_calls
    reads.clear();frames.clear()
    compute=p._execute_one;computed=[]
    def counted(*a,**kw):computed.append(True);return compute(*a,**kw)
    monkeypatch.setattr(p,"_execute_one",counted)
    second=session.execute(b,namespace=ns,plans=plans)
    assert not computed
    assert second.batch==expected and second.numeric_hits==len(plans) and not second.numeric_computations
    assert tuple(q for _,q,_ in reads)==stock_reads and len(reads)==len(frames)==expected.actual_calls
    assert sum(len(q)+len(fw(f))for _,q,f in reads)==second.batch.actual_source_bytes
    assert second.batch.logical_calls==expected.logical_calls and b.dumps()==raw
    assert not second.execution_permitted and not second.batch.execution_permitted
    # Cache stores detached value, not result object externally reachable.
    object.__setattr__(second.batch.results[1],'status','tampered consumer value')
    assert session.execute(b,namespace=ns,plans=plans).batch==expected
    reads.clear();frames.clear()
    with pytest.raises(ValueError):session.execute(b,namespace=ns,plans=(*plans[:-1],replace(plans[-1],depths=(3,))))
    assert not reads and not frames
    denied=session.execute(b,namespace=ns,plans=plans,max_reads=1)
    assert denied.batch.actual_calls==0 and not reads and denied.batch.status=='insufficient_read_budget'
    clone=KnowledgeBody.loads(raw)
    with pytest.raises(ValueError):session.execute(clone,namespace=ns,plans=plans)
    with pytest.raises(ValueError):session.execute(b,namespace='foreign',plans=plans)
    assert p.PreparedGeometryBatch(clone,ns).execute(clone,namespace=ns,plans=plans).batch==expected
    session.close()
    with pytest.raises(ValueError):session.execute(b,namespace=ns,plans=plans)


def test_revision_invalidates_only_actual_dependencies_alias_and_scope(monkeypatch):
    b,ns,s,r,t,u,plans=setup();session=p.PreparedGeometryBatch(b,ns)
    initial=session.execute(b,namespace=ns,plans=plans).batch
    reads,frames,fw=instrument(monkeypatch)
    # Same-value B source revision affects plans actually reading B; refused
    # D query has never read its declared candidate B and can requalify.
    revision(b,'b:0');expected=g.execute_current_geometry_batch(b,namespace=ns,plans=plans)
    stock=tuple(q for _,q,_ in reads);reads.clear();frames.clear()
    changed=session.execute(b,namespace=ns,plans=plans)
    assert changed.batch==expected and changed.batch.binding_sha!=initial.binding_sha
    assert changed.numeric_hits==5 and changed.numeric_computations==2
    assert tuple(q for _,q,_ in reads)==stock and len(frames)==len(reads)==expected.actual_calls
    # Alternate raw alias deliberately misses plan memo, still one canonical
    # physical read shared by all eligible other plans and exact old output.
    alias=replace(plans[2],request=replace(plans[2].request,packet=b' '+plans[2].request.packet+b'\n'))
    alt=(*plans[:2],alias,*plans[3:]);reads.clear();frames.clear()
    v=session.execute(b,namespace=ns,plans=alt)
    assert v.batch==expected and v.numeric_hits==6 and v.numeric_computations==1
    assert tuple(q for _,q,_ in reads)==stock
    chart=replace(alias,spec=replace(alias.spec,key='changed-chart'))
    alt=(*plans[:2],chart,*plans[3:])
    v=session.execute(b,namespace=ns,plans=alt)
    assert v.numeric_hits==6 and v.numeric_computations==1 and v.batch==g.execute_current_geometry_batch(b,namespace=ns,plans=alt)
    assert v.batch.results[2].scope_sha!=expected.results[2].scope_sha
    # Same-value revision of the refused D query invalidates its exact
    # source receipt (even when pair result remains actual None).
    revision(b,'d:0');v=session.execute(b,namespace=ns,plans=alt)
    assert v.batch==g.execute_current_geometry_batch(b,namespace=ns,plans=alt)
    assert v.batch.results[-1]is None and v.numeric_hits<7


def test_refused_changed_branch_dependency_path_and_storage_cap(monkeypatch):
    b,ns,s,r,t,u,plans=setup();only=(plans[-2],);session=p.PreparedGeometryBatch(b,ns)
    x=session.execute(b,namespace=ns,plans=only);assert x.batch.actual_calls==1
    # Change current candidate source unrelated to refused query: no candidate
    # read demanded. The old refused result genuinely requalifies.
    revision(b,'a:0');y=session.execute(b,namespace=ns,plans=only)
    assert y.numeric_hits==1 and y.batch.actual_calls==1 and y.batch==x.batch
    # Revoking sole evidence group one at a time changes refused query proof.
    b.revoke(b.read(r[3].packet).pins[0])
    z=session.execute(b,namespace=ns,plans=only)
    assert z.numeric_computations==1 and z.batch==g.execute_current_geometry_batch(b,namespace=ns,plans=only)
    no=p.PreparedGeometryBatch(b,ns,max_bytes=0)
    for _ in range(2):
        m=no.execute(b,namespace=ns,plans=plans);assert m.cached_plans==0 and m.numeric_computations==len(plans)
    tiny=p.PreparedGeometryBatch(b,ns,max_bytes=1)
    assert tiny.execute(b,namespace=ns,plans=plans).cached_bytes_proxy==0
    with pytest.raises(ValueError):p.PreparedGeometryBatch(b,ns,max_bytes=(64<<20)+1)


def test_mid_cache_revalidation_write_refusal_and_no_partial_commit(monkeypatch):
    b,ns,s,r,t,u,plans=setup();session=p.PreparedGeometryBatch(b,ns)
    x=session.execute(b,namespace=ns,plans=plans);stock=Frame.wire;seen=[]
    def changed(self,*a,**kw):
        raw=stock(self,*a,**kw)
        if not seen:seen.append(True);revision(b,'c:0')
        return raw
    monkeypatch.setattr(Frame,'wire',changed)
    with pytest.raises(ValueError,match='current source changed'):session.execute(b,namespace=ns,plans=plans)
    assert seen
    monkeypatch.setattr(Frame,'wire',stock)
    y=session.execute(b,namespace=ns,plans=plans)
    assert y.batch==g.execute_current_geometry_batch(b,namespace=ns,plans=plans) and y.numeric_computations>0
    assert session.execute(b,namespace=ns,plans=plans).numeric_hits==len(plans)


def test_actual_dependency_expansion_and_contraction_exact_no_speculative_reads(monkeypatch):
    b,ns,s,r,t,u,plans=setup();only=(plans[-2],);session=p.PreparedGeometryBatch(b,ns)
    x=session.execute(b,namespace=ns,plans=only);assert x.batch.actual_calls==1
    # Both genuine existing witnesses learn second facet; same canonical
    # query becomes complete, so formerly unread candidates are now read.
    raw=decode(b.dumps())
    for op,o in raw['actions']:
        if op=='write'and o['source']in ('d:0','d:1'):
            before=dict(o['before']);after=dict(o['after']);before[s.labels[1]]=after[s.labels[1]]=[.2,.3,.5]
            b.write(encode(dict(o,before=before,after=after,revision=1)),expected_prior=0)
    reads,frames,fw=instrument(monkeypatch)
    y=session.execute(b,namespace=ns,plans=only);seq=tuple(q for _,q,_ in reads)
    assert y.numeric_computations==1 and y.batch.actual_calls==3 and len(seq)==3
    reads.clear();assert y.batch==g.execute_current_geometry_batch(b,namespace=ns,plans=only)
    assert tuple(q for _,q,_ in reads)==seq
    # Remove supporting witness. On contraction the prior dependent candidate
    # reads are *not* pre-read after changed first query.
    b.revoke(b.read(r[3].packet).pins[0]);reads.clear()
    z=session.execute(b,namespace=ns,plans=only);seq=tuple(q for _,q,_ in reads)
    assert z.numeric_computations==1 and z.batch.actual_calls==1 and len(seq)==1
    reads.clear();assert z.batch==g.execute_current_geometry_batch(b,namespace=ns,plans=only)
    assert tuple(q for _,q,_ in reads)==seq


def test_exact_plan_policy_basis_identity_and_legacy_box_mode():
    b,ns,s,r,t,u,plans=setup();m,f,pair,multi,rev,*_=plans
    box=replace(m,codec='box',mode='independent',precision=(2,2))
    session=p.PreparedGeometryBatch(b,ns);choices=(box,f,pair,multi,rev)
    x=session.execute(b,namespace=ns,plans=choices);assert x.cached_plans==5
    assert session.execute(b,namespace=ns,plans=choices).batch==x.batch
    # Changed numeric basis, precision, role chart and solver policy all
    # produce conservative explicit plan misses even on same source frames.
    from experiments.knowledge_core_unification.goa_orange_integration.current_phase_image import PhaseBasis
    basis=PhaseBasis(pair.basis_a.matrix+.03,pair.basis_a.bias)
    changed=(replace(box,weights=(2.,.5)),replace(f,basis=basis),replace(pair,depths=(4,3)),multi,rev)
    y=session.execute(b,namespace=ns,plans=changed)
    assert y.numeric_computations==3 and y.numeric_hits==2
    assert y.batch==g.execute_current_geometry_batch(b,namespace=ns,plans=changed)
    ordered=tuple(reversed(changed));z=session.execute(b,namespace=ns,plans=ordered)
    assert z.numeric_hits==5 and z.batch==g.execute_current_geometry_batch(b,namespace=ns,plans=ordered)
    subset=(changed[0],);z=session.execute(b,namespace=ns,plans=subset)
    assert z.numeric_hits==1 and z.cached_plans==1
    z=session.execute(b,namespace=ns,plans=ordered)
    assert z.numeric_hits==1 and z.numeric_computations==4
