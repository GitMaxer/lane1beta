import numpy as np
from .local_relation_operator import fit_local,rank_scores

def test_unitary_recovers_explicit_plane_rotation_and_norm():
    r=np.random.default_rng(21691);x=r.normal(size=(24,64));theta=r.uniform(-np.pi,np.pi,32)
    z=(x[:,0::2]+1j*x[:,1::2])*np.exp(1j*theta);y=np.empty_like(x);y[:,0::2]=z.real;y[:,1::2]=z.imag
    f=fit_local(x,y,'rotor');np.testing.assert_allclose(f.predict(x),y,rtol=0,atol=2e-15)
    np.testing.assert_allclose(np.linalg.norm(f.predict(x),axis=-1),np.linalg.norm(x,axis=-1),rtol=0,atol=4e-15)
    assert f.numeric_nbytes==32*8

def test_local_subspace_operator_shape_and_same_budget():
    r=np.random.default_rng(21697);u=np.linalg.qr(r.normal(size=(64,4)))[0];R=np.linalg.qr(r.normal(size=(4,4)))[0]
    x=r.normal(size=(24,4))@u.T;y=(x@u@R)@u.T+.05
    a=fit_local(x,y,'orthogonal',rank=4);b=fit_local(x,y,'affine',rank=4,ridge=1e-6)
    assert a.numeric_nbytes==b.numeric_nbytes
    np.testing.assert_allclose(a.predict(x),y,atol=1e-13)
    np.testing.assert_allclose(b.predict(x),y,atol=1e-6)
    c=np.stack((y,-y),axis=1);assert rank_scores(a.predict(x),c).shape==(24,2)
