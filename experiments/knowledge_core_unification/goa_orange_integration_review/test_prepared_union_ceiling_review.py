"""N26 exact batch metadata and conservative star ceiling adversarial checks."""
from dataclasses import replace
from itertools import product
import sys
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,Frame
from experiments.knowledge_core_unification.hkb.contract import Query,LABELS,decode,encode
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.role_refinement import RoleBlock
from experiments.knowledge_core_unification.goa_orange_integration.role_batch_fixture import world_batch
from experiments.knowledge_core_unification.goa_orange_integration.role_refinement_batch import RoleBatchRequest,refine_role_batch
from experiments.knowledge_core_unification.goa_orange_integration.role_refinement import refine_roles
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import facet_bounds
from experiments.knowledge_core_unification.goa_orange_integration.shared_query_star import upper_star
from experiments.knowledge_core_unification.goa_orange_integration.star_improvement_ceiling import improvement_ceiling
from experiments.knowledge_core_unification.goa_orange_integration.test_shared_query_star import world_partial_query
from experiments.knowledge_core_unification.goa_orange_integration_review.test_shared_star_review import oracle


def test_exact_prepared_union_parser_and_wire_counts_mixed_aliases_revision(monkeypatch):
    b,z,_=world_batch(seed=23121,n=12,nq=4,B=3);raw=b.dumps();ns=b._owner.namespace
    # Distinct raw aliases have their own parse cache entries, while canonical
    # actual frames are shared only after stock read. Same canonical wrong
    # expected identity in a different plan remains a local refusal.
    alias=tuple(replace(k,query=replace(k.query,packet=b' '+k.query.packet+b'\n'),spec=replace(k.spec,packets=(*k.spec.packets,b'\t'+k.query.packet)))for k in z[0])
    wrong=tuple(replace(k,candidates=(replace(k.candidates[0],identity='wrong',packet=b' '+k.candidates[0].packet),*k.candidates[1:]))for k in z[2])
    req=(RoleBatchRequest(z[0],39,'fixed','reference'),RoleBatchRequest(alias,23,'candidate_fixed','prepared'),
         RoleBatchRequest(z[1],39,'best_first','prepared'),RoleBatchRequest(wrong,39,'fixed','reference'),RoleBatchRequest(z[3],17,'base_order','prepared'))
    baseline_parse=Query.parse;baseline_wire=Frame.wire;baseline_read=KnowledgeBody.read
    parses=[];wires=[];reads=[]
    def counted_parse(p):
        parses.append((sys._getframe(1).f_code.co_name,p));return baseline_parse(p)
    def counted_wire(f):
        wires.append(f.query_sha);return baseline_wire(f)
    def counted_read(owner,p,*a,**kw):
        reads.append((owner,p));return baseline_read(owner,p,*a,**kw)
    monkeypatch.setattr(Query,'parse',counted_parse);monkeypatch.setattr(Frame,'wire',counted_wire);monkeypatch.setattr(KnowledgeBody,'read',counted_read)
    def clear():parses.clear();wires.clear();reads.clear()
    def measure(engine):
        clear();r=refine_role_batch(b,namespace=ns,requests=req,engine=engine);return r,list(parses),list(wires),list(reads)
    raw_union={p for r in req for k in r.blocks for p in (*k.spec.packets,*(q.packet for q in(k.query,*k.candidates)))}
    for _ in range(2):
        ref,rp,rw,rr=measure('reference');opt,op,ow,oo=measure('prepared_union')
        assert opt==ref and opt.results[3].status=='partial_scope'and opt.results[3].separated_candidate is None
        assert rr==oo and len(oo)==opt.actual_calls and all(x[0]is b for x in oo)
        # Exactly one parse per distinct raw input during preflight, one
        # separate stock Query.parse per actual HKB read, zero repeated roles.
        assert len(op)==len(raw_union)+opt.actual_calls and len(ow)==opt.actual_calls
        assert {p for caller,p in op if caller=='parse'}==raw_union
        assert len([p for caller,p in op if caller=='read'])==opt.actual_calls
        assert not [p for caller,p in op if caller=='roles']
        assert len(rp)>len(op)and len(rw)>len(ow)
        assert b.dumps()==raw and not opt.execution_permitted
    old=opt
    original=next(d for op,d in decode(raw)['actions']if op=='write'and d['left']=='view0:q0')
    b.write(encode(dict(original,revision=1)),expected_prior=0)
    revised,pa,wi,re=measure('prepared_union');normal,*_=measure('reference')
    assert revised==normal and revised.results[0].query_evidence!=old.results[0].query_evidence
    assert revised.results[1].query_evidence!=old.results[1].query_evidence and revised.results[2:]==old.results[2:]
    assert len(pa)==len(raw_union)+revised.actual_calls and len(wi)==revised.actual_calls
    # Invalid later plan can consume pure parse metadata but no Frame/read.
    k=z[3][0];p=packet(k.spec.context,'view0:q3',time=2);bad=replace(k,query=replace(k.query,packet=p),spec=replace(k.spec,packets=(*k.spec.packets,p)))
    for engine in ('reference','prepared_union'):
        clear()
        with pytest.raises(ValueError):refine_role_batch(b,namespace=ns,requests=(*req,RoleBatchRequest((bad,*z[3][1:]),39)),engine=engine)
        assert not reads and not wires


V=np.eye(3)


def ceiling_oracle(q,b,w):
    # Separate direct extrema enumeration, never use implementation max_b.
    return sum(ww*max(float(np.dot(v-x,v-x))for v in V)for u,x,ww in zip(q,b,w,strict=True)if np.isnan(u).all() and np.isfinite(x).all())


def independent_oracle(q,a,b,w):
    # Max distance to incumbent minus min distance to rival with unrelated
    # completions of Q. A missing candidate can take any simplex vertex.
    def bounds(q,x):
        if np.isfinite(q).all()and np.isfinite(x).all():
            v=float(np.dot(q-x,q-x));return v,v
        if np.isfinite(q).all():return 0.,max(float(np.dot(v-q,v-q))for v in V)
        if np.isfinite(x).all():return 0.,max(float(np.dot(v-x,v-x))for v in V)
        return 0.,2.
    return sum(ww*(bounds(u,x)[1]-bounds(u,y)[0])for u,x,y,ww in zip(q,a,b,w,strict=True))


def test_ceiling_all_missing_cases_extremal_random_and_near_ties():
    r=np.random.default_rng(23123);checked=0
    for mask in product((False,True),repeat=3):
        for k in range(48):
            vals=r.dirichlet([.15,.7,1.3],size=3)
            if k%4==0:vals[:]=V[k%3]
            if k%5==0:vals[2]=vals[1]
            if k%7==0:vals[:]=1/3
            for i,m in enumerate(mask):
                if m:vals[i]=np.nan
            q,a,b=vals[:,None,:];w=np.array([10.**r.uniform(-12,6)])
            P=ceiling_oracle(q,b,w);gap=independent_oracle(q,a,b,w);U=oracle(q,a,b,w)
            assert gap-U<=P+1e-14*w.sum()
            actual=improvement_ceiling(q,b[None],weights=w)[0];assert abs(actual-P)<=3e-15*w.sum()
            if np.isnan(b).all():assert actual==0.
            checked+=1
    assert checked==384
    for d in (1,7,24,64):
        q=r.dirichlet([.4,.5,.9],size=d);a=r.dirichlet([.3,.8,.9],size=d);x=r.dirichlet([.5,.9,.2],size=(31,d));w=10.**r.uniform(-12,6,d)
        q[r.random(d)<.5]=np.nan;a[r.random(d)<.5]=np.nan;x[r.random((31,d))<.5]=np.nan
        hi=facet_bounds(q,a[None],weights=w)[1][0];lo=facet_bounds(q,x,weights=w)[0];u=upper_star(q,a,x,weights=w);p=improvement_ceiling(q,x,weights=w)
        for i,b in enumerate(x):
            true=oracle(q,a,b,w);ceiling=ceiling_oracle(q,b,w);gap=independent_oracle(q,a,b,w)
            assert gap-true<=ceiling+1e-14*w.sum() and abs(p[i]-ceiling)<=1e-14*w.sum()
            assert hi-lo[i]-u[i]<=p[i]+4e-8*w.sum()
            if hi-lo[i]>p[i]+4e-8*w.sum():assert true>=-1e-14*w.sum()and u[i]>=0.
    # Boundary: same unknown shared facet; independent gap ~= potential
    # plus outward FP pad. Add a tiny known-facet separation on either side
    # of the strict tolerance; ceiling must not skip the potentially winning
    # comparison. Completely unread B has zero potential.
    q=np.array([[np.nan]*3,[1.,0.,0.]]);a=np.array([[1/3]*3,[1.,0.,0.]])
    for eps in (0.,1e-12,1e-5,1e-4,2e-4,1e-3):
        b=np.array([[1/3]*3,[1-eps,eps,0.]]);w=np.array([1.,1.]);hi=facet_bounds(q,a[None],weights=w)[1][0];lo=facet_bounds(q,b[None],weights=w)[0][0];P=improvement_ceiling(q,b[None],weights=w)[0];u=upper_star(q,a,b[None],weights=w)[0]
        assert hi-lo<=P+4e-8*w.sum()
        if u<0:assert oracle(q,a,b,w)<0
    assert improvement_ceiling(q,np.full((2,2,3),np.nan)).tolist()==[0.,0.]
    assert improvement_ceiling(q,np.full((256,2,3),np.nan)).shape==(256,)
    with pytest.raises(ValueError):improvement_ceiling(q,np.full((257,2,3),np.nan))


def semantic(r):
    return replace(r,pairwise_comparisons=0,pairwise_reused=0,pairwise_ceiling_bytes=0,pairwise_ceiling_skipped=0)


def test_current_hkb_ceiling_exact_high_cap_and_unread_source_guard():
    for seed,n in ((23127,12),(23129,16),(23131,32)):
        for weighted in (False,True):
            b,z=world_partial_query(seed=seed,n=n);raw=b.dumps();ns=b._owner.namespace;budget=3*(n+1)
            if weighted:z=(replace(z[0],weights=(8.,8.)),*z[1:])
            for star in ('fresh','incremental'):
                kw=dict(namespace=ns,blocks=z,budget=budget,shared_query=True,star_engine=star,star_comparison_cap=65536)
                base=refine_roles(b,**kw);alt=refine_roles(b,**kw,star_ceiling=True);prepared=refine_roles(b,**kw,star_ceiling=True,engine='prepared')
                assert alt==prepared and semantic(base)==semantic(alt)
                assert alt.pairwise_comparisons<=base.pairwise_comparisons and alt.pairwise_ceiling_bytes==n*8
                assert alt.separated_candidate and all(u<0 for _,_,u in alt.pairwise_proofs)
                if weighted:
                    assert alt.hkb_calls==n+5 and alt.status=='separated_with_unread_roles'
                    assert any(r.unread for r in alt.rows)
                    for row in alt.rows:assert not set(row.unread)&{e.block for e in row.evidence}
            assert b.dumps()==raw
            if weighted:
                # Actual unread loser revoked, conditional certificate remains
                # explicitly incomplete; full current source refusal denies.
                loser=next(r for r in alt.rows if r.unread);j=next(j for j,k in enumerate(z)if k.spec.key==loser.unread[0]);i=next(i for i,r in enumerate(z[j].candidates)if r.anchor==loser.anchor)
                b.revoke(b.read(z[j].candidates[i].packet).pins[0]);same=refine_roles(b,**kw,star_ceiling=True,engine='prepared');assert same==alt
                full=refine_roles(b,namespace=ns,blocks=z,budget=budget,policy='fixed',shared_query=True,star_ceiling=True);assert full.status=='partial_scope'and full.separated_candidate is None


def test_ceiling_memory_and_work_caps_safe():
    b,z=world_partial_query(seed=23137);ns=b._owner.namespace;kw=dict(namespace=ns,blocks=z,budget=39,shared_query=True)
    oracle_result=refine_roles(b,**kw,star_comparison_cap=65536,star_engine='fresh');winner=oracle_result.separated_candidate;assert winner
    for cap in (1727,1728,1823,1824,2052,2147,2148,1<<20):
        for star in ('fresh','incremental'):
            x=refine_roles(b,**kw,star_byte_cap=cap,star_engine=star,star_ceiling=True,star_comparison_cap=65536)
            assert x.pairwise_value_bytes+x.pairwise_cache_bytes+x.pairwise_ceiling_bytes<=cap
            if cap<1824:assert x.pairwise_ceiling_bytes==0
            else:assert x.pairwise_ceiling_bytes==96
            if star=='incremental'and 1824<=cap<2148:assert x.pairwise_engine=='fresh_value_cap_fallback'
            if star=='incremental'and cap>=2148:assert x.pairwise_engine=='incremental'
            if x.separated_candidate:assert x.separated_candidate==winner and x.pairwise_proofs==oracle_result.pairwise_proofs
    for cap in (0,32,33,66,4096):
        for star in ('fresh','incremental'):
            x=refine_roles(b,**kw,star_comparison_cap=cap,star_engine=star,star_ceiling=True)
            assert x.pairwise_comparisons<=cap
            if x.separated_candidate:assert x.separated_candidate==winner and x.pairwise_proofs==oracle_result.pairwise_proofs
            else:assert not x.pairwise_proofs
    with pytest.raises(ValueError):refine_roles(b,**kw,star_ceiling='yes')


def test_prepared_union_does_not_alias_reverse_role_or_changed_scope_time(monkeypatch):
    b,z,_=world_batch(seed=23141);k=z[0][0];ns=b._owner.namespace
    reverse=[];other=[]
    for i,r in enumerate((k.query,*k.candidates)):
        rp=packet(k.spec.context,r.identity,reverse=True);f=b.read(rp);assert f.status=='observed';reverse.append(FacetRequest(f.anchor,f.identity,rp))
        left=f'{k.spec.context}:{r.identity}'
        for g in range(2):
            value=decode(witness(k.spec.context,left,r.identity,np.full(6,.03*i/13),f'other-{i}-{g}',labels=k.spec.labels,time=2,source=f'other-{i}-{g}'))
            value['scope']='other-scope';b.write(encode(value))
        op=packet(k.spec.context,left,scope='other-scope',time=2);f=b.read(op);assert f.status=='observed';other.append(FacetRequest(f.anchor,f.identity,op))
    def block(rs,key,scope,time):return RoleBlock(RegionSpec(key,scope,k.spec.context,time,k.spec.labels,tuple(x.packet for x in rs)),rs[0],tuple(rs[1:]),k.weights)
    rr=block(reverse,'reverse','scope',1);oo=block(other,'other','other-scope',2)
    req=(RoleBatchRequest((k,),13,'fixed','reference'),RoleBatchRequest((rr,),13,'fixed'),RoleBatchRequest((oo,),13,'fixed','reference'),RoleBatchRequest((k,),13,'fixed'))
    orig=KnowledgeBody.read;reads=[]
    def counted(owner,p,*a,**kw):reads.append(p);return orig(owner,p,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    ref=refine_role_batch(b,namespace=ns,requests=req);original=tuple(reads);reads.clear()
    alt=refine_role_batch(b,namespace=ns,requests=req,engine='prepared_union')
    assert ref==alt and tuple(reads)==original and len(reads)==39 and alt.logical_calls==52
    a,rev,o,_=alt.results
    assert a.query_evidence[0].pins==rev.query_evidence[0].pins and a.query_evidence[0].frame_sha!=rev.query_evidence[0].frame_sha
    assert a.query_evidence[0].role[:5]==('scope','view0',1,'loc','observer')
    assert rev.query_evidence[0].role[:5]==('scope','view0',1,'loc','object')
    assert o.query_evidence[0].role[:3]==('other-scope','view0',2)
