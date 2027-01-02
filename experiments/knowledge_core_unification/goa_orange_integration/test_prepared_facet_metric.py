import numpy as np
from dataclasses import replace
from .prepared_facet_metric import PreparedFacetMetric
from .observed_facet_bounds import facet_bounds
from .role_refinement import refine_roles
from .test_role_refinement import world

def test_exact_plan_with_missing_and_weighted_arrays():
    rng=np.random.default_rng(21637)
    for d in (1,9,24,64):
        q=rng.dirichlet([1,1,1],size=d);x=rng.dirichlet([1,1,1],size=(129,d));w=rng.uniform(.005,4,d)
        q[rng.random(d)<.25]=np.nan;x[rng.random((129,d))<.25]=np.nan
        p=PreparedFacetMetric(q,w)
        for v,u in zip(p.evaluate(x),facet_bounds(q,x,weights=w),strict=True):np.testing.assert_array_equal(v,u)

def test_actual_hkb_exact_both_policies_current_refusal_and_aliases():
    for m in ('easy','hard','misleading'):
        b,z=world(mode=m);ns=b._owner.namespace
        for pol in ('best_first','fixed','candidate_fixed','base_order'):
            a=refine_roles(b,namespace=ns,blocks=z,budget=30,policy=pol)
            r=refine_roles(b,namespace=ns,blocks=z,budget=30,policy=pol,engine='prepared')
            assert a==r
        # Same exact packet in another independently declared view, not
        # another HKB call. Both source-frame and read-order outputs exact.
        zz=(z[0],replace(z[0],spec=replace(z[0].spec,key='subview')))
        a=refine_roles(b,namespace=ns,blocks=zz,budget=13)
        r=refine_roles(b,namespace=ns,blocks=zz,budget=13,engine='prepared')
        assert a==r and r.hkb_calls==13
        f=b.read(z[1].candidates[0].packet);b.revoke(f.pins[0])
        a=refine_roles(b,namespace=ns,blocks=z,budget=39,policy='fixed')
        r=refine_roles(b,namespace=ns,blocks=z,budget=39,policy='fixed',engine='prepared')
        assert a==r and r.status=='partial_scope'

def test_raw_alias_aggregate_budget_refuses_before_parse_or_reads(monkeypatch):
    from ..hkb.contract import Query
    import pytest
    b,z=world(n=128,blocks=2);ns=b._owner.namespace
    # Every individual JSON alias remains under canonical parser cap,
    # and declared region specs are compact. Aggregate raw requests alone
    # exceed 16 MiB. No parsing or current source access should occur.
    def pad(r):return replace(r,packet=r.packet+b' '*(65536-len(r.packet)))
    zz=tuple(replace(block,query=pad(block.query),candidates=tuple(pad(r)for r in block.candidates))for block in z)
    assert sum(len(r.packet)for block in zz for r in(block.query,*block.candidates))>16<<20
    def forbidden(*args,**kwargs):raise AssertionError('preflight must refuse before parsing')
    monkeypatch.setattr(Query,'parse',forbidden)
    for engine in ('reference','prepared'):
        with pytest.raises(ValueError,match='raw request packet byte cap'):
            refine_roles(b,namespace=ns,blocks=zz,budget=258,engine=engine)

def test_bounded_identity_namespace_preflight(monkeypatch):
    from ..hkb.contract import Query
    from .observed_facet_bounds import rank_observed_facets
    import pytest
    b,z=world(n=8);ns=b._owner.namespace
    def forbidden(*args,**kwargs):raise AssertionError('preflight must refuse before parsing')
    monkeypatch.setattr(Query,'parse',forbidden)
    for engine in ('reference','prepared'):
        with pytest.raises(ValueError,match='bounded opaque name'):
            refine_roles(b,namespace='x'*257,blocks=z,budget=27,engine=engine)
        wrong=replace(z[0],query=replace(z[0].query,identity='a'*257))
        with pytest.raises(ValueError,match='bounded opaque name'):
            refine_roles(b,namespace=ns,blocks=(wrong,*z[1:]),budget=27,engine=engine)
    with pytest.raises(ValueError,match='bounded opaque name'):
        rank_observed_facets(b,namespace=ns,spec=z[0].spec,queries=(replace(z[0].query,anchor='a'*257),),candidates=z[0].candidates)
