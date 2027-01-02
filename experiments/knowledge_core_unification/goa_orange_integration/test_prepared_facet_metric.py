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
