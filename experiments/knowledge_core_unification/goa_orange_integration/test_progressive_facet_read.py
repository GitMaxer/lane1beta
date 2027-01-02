import numpy as np
import pytest
from .progressive_facet_read import progressive_read,choose_precision
from .interval_facet_geometry import quantized_envelope,envelope_membership
from .region import Region,SourcePin

def world():
    rng=np.random.default_rng(24301);q=rng.dirichlet([1,1,1],size=9);c=rng.dirichlet([1,1,1],size=(2,9))
    reg=Region('x',rng.normal(size=(2,18)),[-.2,-.4],[.2,.4],(SourcePin('s','v'),));return q,c,reg

def test_same_prefix_and_strict_early_stop():
    q,c,r=world();w=np.ones(9);rad=np.array([.3,.4])
    for policy in ('uniform','static','active'):
        trace=[]
        def read(k):trace.append(k);return quantized_envelope(q,np.array(k))
        z=progressive_read(read,r,c,rad,budgets=(27,54,108),policy=policy)
        assert all(s.logical_bits<=s.budget and not s.execution_permitted for s in z)
        assert all(np.all(np.array(b)>=np.array(a))for a,b in zip(trace,trace[1:]))
        if z[0].state:assert z[-1].callbacks==z[0].callbacks==1
    k=np.ones(9,dtype=int);e=quantized_envelope(q,k);d=envelope_membership(r,c,rad,e)
    # Choose from same already-read prefix, not future hidden coordinates.
    v=q.copy();i=np.argmax(v[0]);j=np.argmin(v[0]);v[0,i]-=1e-5;v[0,j]+=1e-5
    e2=quantized_envelope(v,k);assert np.array_equal(e.lo,e2.lo)
    assert choose_precision(r,c,w,e,k,d,policy='active',count=3)==choose_precision(r,c,w,e2,k,d,policy='active',count=3)

def test_invalid_prefix_and_bounds():
    q,c,r=world();rad=np.array([3.,3.])
    calls=[]
    def bad(k):
        calls.append(k);p=q if len(calls)==1 else np.roll(q,1,axis=-1)
        return quantized_envelope(p,np.array(k))
    broad=Region('x',r.a,[-1.,-1.],[1.,1.],r.pins)
    with pytest.raises(ValueError):progressive_read(bad,broad,c,rad,budgets=(27,54,108))
    with pytest.raises(ValueError):progressive_read(lambda k:quantized_envelope(q,k),r,c,rad,budgets=(26,54))
