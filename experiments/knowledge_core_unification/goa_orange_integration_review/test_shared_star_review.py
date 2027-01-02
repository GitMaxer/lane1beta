"""Independent N22 exact common-variable extremum and source boundary checks."""
from dataclasses import replace
from itertools import product
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange_integration.test_shared_query_star import world_partial_query
from experiments.knowledge_core_unification.goa_orange_integration.shared_query_star import upper_star
from experiments.knowledge_core_unification.goa_orange_integration.role_refinement import refine_roles
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import rank_observed_facets

V=np.eye(3)

def oracle(q,a,b,w):
    """Independent scalar enumeration: for fixed q, max A over vertices,
    min B at q when missing. Common q extrema at vertices (quadratic cancels
    or leaves convex distance; for unknown A and known B it cancels after
    fixing A vertex). Explicit match at q handles minimum zero interior.
    """
    ans=0.
    for qq,aa,bb,ww in zip(q,a,b,w,strict=True):
        u=-np.inf
        for x in V if np.isnan(qq).all() else (qq,):
            for y in V if np.isnan(aa).all() else (aa,):
                for z in (x,) if np.isnan(bb).all() else (bb,):
                    u=max(u,float((np.dot(x-y,x-y)-np.dot(x-z,x-z))))
        ans+=ww*u
    return ans


def test_all_eight_missing_masks_and_extremal_vertex_oracle():
    r=np.random.default_rng(22921);count=0
    for mask in product((False,True),repeat=3):
        for trial in range(32):
            vals=r.dirichlet([.15,.15,.15],size=3) if trial%4 else V[(trial//4)%3:][:1].repeat(3,axis=0)
            if trial%7==0:vals[:]=[1/3]*3
            if trial%11==0:vals[1:]=vals[0]
            for x,missing in zip(vals,mask,strict=True):
                if missing:x[:]=np.nan
            q,a,b=vals[:,None,:];w=np.array([10.**r.uniform(-5,6)])
            expected=oracle(q,a,b,w);u=upper_star(q,a,b[None],weights=w)[0];pad=1e-8*w.sum()
            assert u>=expected-1e-14*w.sum()
            assert abs(u-expected-pad)<=3e-15*w.sum()
            count+=1
    assert count==256


def test_random_weighted_multi_facet_and_self_controls():
    r=np.random.default_rng(22923)
    for d in (1,9,24,64):
        q=r.dirichlet([.3,.7,1.1],size=d);rows=r.dirichlet([.4,.7,.9],size=(31,d));w=10.**r.uniform(-5,6,size=d)
        q[r.random(d)<.5]=np.nan;rows[r.random((31,d))<.5]=np.nan
        for i in (0,7,30):
            got=upper_star(q,rows[i],rows,weights=w,self_index=i)
            truth=np.array([oracle(q,rows[i],x,w)for x in rows]);truth[i]=0.
            assert got[i]==0 and np.all(got>=truth-1e-14*w.sum())
            correction=np.full(31,1e-8*w.sum());correction[i]=0.
            np.testing.assert_allclose(got-truth,correction,atol=5e-14*w.sum(),rtol=0.)
    q=np.array([[.2,.3,.5]]);a=q.copy();b=np.array([[[.3,.2,.5]],[[.2,.3,.5]]])
    for wrong in (True,-1,0,2):
        with pytest.raises(ValueError):upper_star(q,a,b,self_index=wrong)
    for wrong in (np.array([[np.nan,.5,.5]]),np.array([[2.,-1.,0.]])):
        with pytest.raises(ValueError):upper_star(q,a,wrong[None])


def frame_values(body,req,labels):
    f=body.read(req.packet);assert f.status=='observed'and (f.anchor,f.identity)==(req.anchor,req.identity)
    val=np.full((len(labels),3),np.nan);observed={k:(s,v)for k,s,v,_ in f.facets}
    for i,k in enumerate(labels):
        if k in observed and observed[k][0]=='observed':val[i]=observed[k][1]
    return val


def run(b,z,budget,**kw):
    kwargs=dict(namespace=b._owner.namespace,blocks=z,budget=budget,**kw)
    a=refine_roles(b,**kwargs);p=refine_roles(b,**kwargs,engine='prepared')
    assert a==p and not p.execution_permitted and all(not x.execution_permitted for x in p.rows)
    assert p.hkb_calls<=budget
    return p


def test_actual_star_stops_with_proof_against_each_rival_without_claiming_unread_source():
    for seed in (22921,22927,22931):
        b,z=world_partial_query(seed=seed);z=(replace(z[0],weights=(8.,8.)),*z[1:]);raw=b.dumps()
        full=run(b,z,39,policy='fixed',shared_query=True);old=run(b,z,39,policy='fixed')
        assert old.separated_candidate is None and full.separated_candidate==z[0].candidates[0].anchor
        lazy=run(b,z,39,shared_query=True)
        assert lazy.hkb_calls==17 and lazy.status=='separated_with_unread_roles'
        assert lazy.separated_candidate==full.separated_candidate and lazy.possible==(full.separated_candidate,)
        assert lazy.pairwise_method=='shared_query_star'and lazy.pairwise_comparisons==33
        assert lazy.pairwise_value_bytes==12*3*2*3*8
        assert len(lazy.pairwise_proofs)==11
        wi=next(i for i,r in enumerate(z[0].candidates)if r.anchor==lazy.separated_candidate)
        winner=next(r for r in lazy.rows if r.anchor==lazy.separated_candidate)
        assert len(winner.evidence)==3 and not winner.unread
        byanchor={r.anchor:r for r in lazy.rows}
        inventory={k.spec.key:k for k in z}
        def exact_proof(proof,req):
            fr=b.read(req.packet);q=Query.parse(req.packet);o=q.orientations[0]
            assert proof.frame_sha==sha256(fr.wire()).hexdigest()
            assert proof.pins==fr.pins and proof.status==fr.status=='observed'
            assert proof.role==(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role)
        for proof in lazy.query_evidence:exact_proof(proof,inventory[proof.block].query)
        for row in lazy.rows:
            for proof in row.evidence:
                k=inventory[proof.block];req=next(x for x in k.candidates if x.anchor==row.anchor)
                exact_proof(proof,req)
        p={r:u for a,r,u in lazy.pairwise_proofs if a==winner.anchor}
        assert set(p)==set(byanchor)-{winner.anchor}
        for i,c in enumerate(z[0].candidates):
            if i==wi:continue
            row=byanchor[c.anchor];current=0.;conditional=0.
            for block in z:
                q=frame_values(b,block.query,block.spec.labels);a=frame_values(b,block.candidates[wi],block.spec.labels);v=frame_values(b,block.candidates[i],block.spec.labels)
                w=np.asarray(block.weights);current+=oracle(q,a,v,w)
                conditional+=oracle(q,a,np.full_like(v,np.nan)if block.spec.key in row.unread else v,w)
                if block.spec.key in row.unread:assert all(x.block!=block.spec.key for x in row.evidence)
            assert current<=conditional+1e-12 and conditional<=p[c.anchor]+1e-12 and p[c.anchor]<0.
        assert b.dumps()==raw
        # Query source-only same-value revision changes lineage, not geometry.
        obs=decode(raw)['actions'][0][1];b.write(encode(dict(obs,revision=1)),expected_prior=0)
        fresh=run(b,z,39,shared_query=True)
        assert fresh.pairwise_proofs==lazy.pairwise_proofs and fresh.query_evidence!=lazy.query_evidence
        assert fresh.recipe_sha==lazy.recipe_sha
        # No unread source is silently qualified. Revoked unread role remains
        # geometric uncertainty; full scan reports actual refusal and no win.
        loser=next(r for r in fresh.rows if r.unread);j=next(j for j,k in enumerate(z)if k.spec.key==loser.unread[0]);i=next(i for i,r in enumerate(z[j].candidates)if r.anchor==loser.anchor)
        b.revoke(b.read(z[j].candidates[i].packet).pins[0]);assert run(b,z,39,shared_query=True)==fresh
        denied=run(b,z,39,policy='fixed',shared_query=True)
        assert denied.status=='partial_scope'and denied.separated_candidate is None and not denied.pairwise_proofs
        # A read winning role revoke must also remove the conditional winner.
        b.revoke(b.read(z[1].candidates[wi].packet).pins[0]);denied=run(b,z,39,shared_query=True)
        assert denied.status=='partial_scope'and denied.separated_candidate is None


def test_caps_exact_boundary_and_name_preflight(monkeypatch):
    b,z=world_partial_query(seed=22933);z=(replace(z[0],weights=(8.,8.)),*z[1:]);ns=b._owner.namespace
    baseline=run(b,z,39)
    for cap,label in ((1727,'shared_query_value_cap'),(1728,'shared_query_star')):
        x=run(b,z,39,shared_query=True,star_byte_cap=cap)
        assert x.pairwise_method==label
        if cap==1727:assert x.rows==baseline.rows and x.hkb_calls==baseline.hkb_calls and x.pairwise_value_bytes==0
        else:assert x.pairwise_value_bytes==1728 and x.hkb_calls==17
    for cap in (0,32,33,66):
        x=run(b,z,17,shared_query=True,star_comparison_cap=cap)
        assert x.pairwise_comparisons<=cap
        if cap>=33:assert x.hkb_calls==17 and x.separated_candidate
        else:assert not x.separated_candidate and x.pairwise_method=='shared_query_work_cap'
    for pol in ('fixed','candidate_fixed','base_order'):
        for budget in (15,17,25,39):run(b,z,budget,policy=pol,shared_query=True)
    for value in (True,-1,4*2**20+1):
        with pytest.raises(ValueError):run(b,z,39,shared_query=True,star_byte_cap=value)
    for value in (True,-1,65537):
        with pytest.raises(ValueError):run(b,z,39,shared_query=True,star_comparison_cap=value)
    def forbidden(*args,**kwargs):raise AssertionError('preflight attempted parse or HKB read')
    monkeypatch.setattr(Query,'parse',forbidden);monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    # Within char limit but >256 UTF-8 bytes, null/control boundary,
    # surrounding whitespace and nonstring are rejected before parsing.
    for value in ('ñ'*129,'x'*257,' x','x ','a\x00b',None):
        for engine in ('reference','prepared'):
            with pytest.raises(ValueError):refine_roles(b,namespace=value,blocks=z,budget=39,engine=engine)
            for attr in ('anchor','identity'):
                bad=replace(z[0],query=replace(z[0].query,**{attr:value}))
                with pytest.raises(ValueError):refine_roles(b,namespace=ns,blocks=(bad,*z[1:]),budget=39,engine=engine)
        with pytest.raises(ValueError):rank_observed_facets(b,namespace=value,spec=z[0].spec,queries=(z[0].query,),candidates=z[0].candidates)
        for attr in ('anchor','identity'):
            bad=replace(z[0].query,**{attr:value})
            with pytest.raises(ValueError):rank_observed_facets(b,namespace=ns,spec=z[0].spec,queries=(bad,),candidates=z[0].candidates)


def test_g55_final_reserve_and_incremental_cache_boundary():
    b,z=world_partial_query(seed=22937)
    fresh=run(b,z,39,shared_query=True,star_engine='fresh')
    inc=run(b,z,39,shared_query=True,star_engine='incremental')
    assert fresh.separated_candidate and inc.separated_candidate==fresh.separated_candidate
    assert inc.pairwise_comparisons<fresh.pairwise_comparisons and inc.pairwise_reused>0
    assert replace(inc,pairwise_engine=fresh.pairwise_engine,pairwise_cache_bytes=fresh.pairwise_cache_bytes,pairwise_reused=fresh.pairwise_reused,pairwise_comparisons=fresh.pairwise_comparisons)==fresh
    assert inc.pairwise_cache_bytes==12*3*9
    for cap,label in ((2051,'fresh_value_cap_fallback'),(2052,'incremental')):
        out=run(b,z,39,shared_query=True,star_engine='incremental',star_byte_cap=cap)
        assert out.pairwise_engine==label and out.pairwise_value_bytes+out.pairwise_cache_bytes<=cap
        assert out.pairwise_proofs==fresh.pairwise_proofs and out.read_order==fresh.read_order
    for engine in ('fresh','incremental'):
        # Reserve enough work for one final all-rival certificate. At 33
        # computations only the last state is tested; no premature win.
        for cap in (32,33,66):
            x=run(b,z,39,shared_query=True,star_engine=engine,star_comparison_cap=cap)
            assert x.pairwise_comparisons<=cap
            if cap==32:assert x.separated_candidate is None and x.pairwise_method=='shared_query_work_cap'
            else:assert x.separated_candidate==fresh.separated_candidate and x.pairwise_proofs==fresh.pairwise_proofs
    # Distinct source-only revisions must rebuild fresh call-local values;
    # cache is numeric only, no source frames reused between calls.
    raw=b.dumps();obs=decode(raw)['actions'][0][1];b.write(encode(dict(obs,revision=1)),expected_prior=0)
    after=run(b,z,39,shared_query=True,star_engine='incremental')
    assert after.query_evidence!=inc.query_evidence and after.pairwise_proofs==inc.pairwise_proofs
