import numpy as np
from .nested_role_binding import NestedBinding

def test_full_prefix_and_queries():
    z=np.exp(1j*np.random.default_rng(42).normal(size=(4,3,256)))
    a,b,c=(NestedBinding.seeded(17,n)for n in (1,4,8))
    x,y,v=a.bundle(z[...,:32]),b.bundle(z[...,:128]),c.bundle(z)
    assert np.array_equal(x,y[:32])and np.array_equal(y,v[:128])
    q=a.query(x,{0:z[0,0,:32],1:z[0,1,:32]},2)
    p=c.query(v,{0:z[0,0],1:z[0,1]},2)
    assert np.array_equal(q,p[:32])
