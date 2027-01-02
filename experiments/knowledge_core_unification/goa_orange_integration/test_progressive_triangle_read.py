import numpy as np
import pytest
from .progressive_triangle_read import progressive_triangle_read,choose_triangle_refinement
from .triangular_facet_geometry import triangular_envelope,triangle_membership,TriangleEnvelope
from .region import Region,SourcePin
from .mixed_geometry import mixed_membership

def fixture():
    rng=np.random.default_rng(25101);q=rng.dirichlet([1,1,1],size=9);c=rng.dirichlet([1,1,1],size=(2,9))
    r=Region('x',rng.normal(size=(2,18)),[-.2,-.4],[.2,.4],(SourcePin('s','v'),));return q,c,r

def test_exact_nested_prefixes_strict_early_stop_and_same_prefix():
    q,c,r=fixture();rad=np.array([.3,.4]);w=np.ones(9)
    true=mixed_membership(r,c,rad,q,mode='independent').state
    for policy in ('uniform','static','active'):
        trace=[]
        def read(k):trace.append(k);return triangular_envelope(q,k,engine='vectorized')
        z=progressive_triangle_read(read,r,c,rad,budgets=(26,54,108),policy=policy)
        assert all(s.logical_bits<=s.budget and (s.state==0 or s.state==true)and not s.execution_permitted for s in z)
        assert all(np.all(np.array(b)>=np.array(a))for a,b in zip(trace,trace[1:]))
        if z[0].state:assert z[-1].callbacks==z[0].callbacks
    k=np.ones(9,dtype=int);e=triangular_envelope(q,k);d=triangle_membership(r,c,rad,e)
    v=(e.vertices.mean(1)+q)*.5;e2=triangular_envelope(v,k)
    assert e2.codes==e.codes
    assert choose_triangle_refinement(r,c,w,e,k,d,policy='active',count=3)==choose_triangle_refinement(r,c,w,e2,k,d,policy='active',count=3)

def test_caps_and_non_nested_response():
    q,c,r=fixture();rad=np.array([3.,3.]);calls=[]
    def bad(k):
        calls.append(k);e=triangular_envelope(q,k)
        if len(calls)==1:return e
        codes=list(e.codes);codes[0]^=1<<(2*(k[0]-1));return TriangleEnvelope(e.depths,tuple(codes))
    broad=Region('x',r.a,[-1.,-1.],[1.,1.],r.pins)
    with pytest.raises(ValueError):progressive_triangle_read(bad,broad,c,rad,budgets=(26,54,108))
    with pytest.raises(ValueError):progressive_triangle_read(lambda k:triangular_envelope(q,k),r,c,rad,budgets=(25,54))
