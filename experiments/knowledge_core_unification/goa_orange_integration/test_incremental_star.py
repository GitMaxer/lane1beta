from dataclasses import replace
import numpy as np
from .shared_query_star import upper_star
from .role_refinement import refine_roles
from .test_shared_query_star import world_partial_query

def test_rowwise_star_is_bitwise_batch_shape_invariant():
    r=np.random.default_rng(21673)
    for d in (1,2,7,24,64):
        q=r.dirichlet([1,1,1],size=d);x=r.dirichlet([1,1,1],size=(129,d));a=r.dirichlet([1,1,1],size=d);w=r.uniform(.01,2,d)
        q[r.random(d)<.4]=np.nan;a[r.random(d)<.2]=np.nan;x[r.random((129,d))<.2]=np.nan
        np.testing.assert_array_equal(upper_star(q,a,x,weights=w),np.concatenate([upper_star(q,a,x[i:i+1],weights=w)for i in range(len(x))]))

def test_incremental_exact_sources_read_order_and_proof():
    for n in (8,16,32):
        b,z=world_partial_query(n=n);ns=b._owner.namespace;before=b.dumps()
        a=refine_roles(b,namespace=ns,blocks=z,budget=3*(n+1),shared_query=True,star_comparison_cap=65536)
        c=refine_roles(b,namespace=ns,blocks=z,budget=3*(n+1),shared_query=True,star_comparison_cap=65536,star_engine='incremental')
        assert replace(c,pairwise_comparisons=a.pairwise_comparisons,pairwise_engine=a.pairwise_engine,pairwise_cache_bytes=a.pairwise_cache_bytes,pairwise_reused=a.pairwise_reused)==a
        assert c.pairwise_comparisons<=a.pairwise_comparisons and c.pairwise_reused>0
        assert b.dumps()==before
    b,z=world_partial_query(n=8);ns=b._owner.namespace
    full=refine_roles(b,namespace=ns,blocks=z,budget=27,shared_query=True,star_engine='incremental',star_byte_cap=8*3*2*3*8)
    assert full.pairwise_engine=='fresh_value_cap_fallback'and full.pairwise_cache_bytes==0

def test_default_cap_incremental_never_asserts_false_candidate():
    b,z=world_partial_query(n=64);ns=b._owner.namespace
    a=refine_roles(b,namespace=ns,blocks=z,budget=195,shared_query=True)
    c=refine_roles(b,namespace=ns,blocks=z,budget=195,shared_query=True,star_engine='incremental')
    assert c.separated_candidate==z[0].candidates[0].anchor and a.separated_candidate==c.separated_candidate
    assert c.pairwise_comparisons<a.pairwise_comparisons and c.pairwise_comparisons<=4096
