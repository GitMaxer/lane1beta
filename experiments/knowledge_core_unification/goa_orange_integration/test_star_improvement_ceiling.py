from dataclasses import replace
import numpy as np
from .star_improvement_ceiling import improvement_ceiling
from .observed_facet_bounds import facet_bounds
from .shared_query_star import upper_star
from .role_refinement import refine_roles
from .test_shared_query_star import world_partial_query

def test_independent_minus_star_never_exceeds_conservative_ceiling():
    rng=np.random.default_rng(21689)
    for d in (1,3,7,24,64):
        for k in range(16):
            q=rng.dirichlet([1,1,1],size=d);a=rng.dirichlet([1,1,1],size=d);x=rng.dirichlet([1,1,1],size=(31,d));w=10**rng.uniform(-5,6,d)
            q[rng.random(d)<.4]=np.nan;a[rng.random(d)<.3]=np.nan;x[rng.random((31,d))<.5]=np.nan
            _,hi,_=facet_bounds(q,a[None],weights=w);lo,_,_=facet_bounds(q,x,weights=w)
            gap=hi[0]-lo;u=upper_star(q,a,x,weights=w);P=improvement_ceiling(q,x,weights=w);margin=4e-8*w.sum()
            assert np.all(gap-u<=P+margin)
            skipped=gap>P+margin
            assert np.all(u[skipped]>=0.)
    # Entire rival unread: no physical observed facet to tighten bound.
    assert improvement_ceiling([[np.nan]*3],np.full((2,1,3),np.nan)).tolist()==[0.,0.]

def comparable(r):
    return replace(r,pairwise_comparisons=0,pairwise_reused=0,pairwise_ceiling_bytes=0,pairwise_ceiling_skipped=0)
def test_current_hkb_ceiling_exact_and_budget_fallback():
    for weighted in (False,True):
        b,z=world_partial_query(n=32);ns=b._owner.namespace;before=b.dumps()
        if weighted:z=(replace(z[0],weights=(8.,8.)),*z[1:])
        for engine in ('fresh','incremental'):
            a=refine_roles(b,namespace=ns,blocks=z,budget=99,shared_query=True,star_engine=engine,star_comparison_cap=65536)
            c=refine_roles(b,namespace=ns,blocks=z,budget=99,shared_query=True,star_engine=engine,star_comparison_cap=65536,star_ceiling=True)
            assert comparable(a)==comparable(c)
            assert c.pairwise_comparisons<=a.pairwise_comparisons and c.pairwise_ceiling_bytes==32*8
            assert b.dumps()==before
    b,z=world_partial_query(n=8);ns=b._owner.namespace
    a=refine_roles(b,namespace=ns,blocks=z,budget=27,shared_query=True,star_byte_cap=8*3*2*3*8)
    c=refine_roles(b,namespace=ns,blocks=z,budget=27,shared_query=True,star_byte_cap=8*3*2*3*8,star_ceiling=True)
    assert a==c and c.pairwise_ceiling_bytes==0

def test_public_ceiling_has_explicit_row_cap():
    import pytest
    with pytest.raises(ValueError,match='bounded triadic ceiling'):
        improvement_ceiling([[np.nan]*3],np.full((257,1,3),np.nan))
