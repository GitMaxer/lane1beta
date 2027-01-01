import numpy as np
import pytest
from .local_rotors import RotorField,axis_angle,act,multiply,inverse,angular_error,fit_rotation,to_matrix

def field(ids,q):
    a=np.tile([1.,0.,0.,0.],(16,1));m=np.zeros(16,bool);a[ids]=q;m[ids]=True
    return RotorField(a,tuple(map(bool,m)))

def test_noncommute_order_disjoint_and_inverse():
    A=axis_angle([1,0,0],.7);B=axis_angle([0,1,0],.6)
    assert angular_error(multiply(A,B),multiply(B,A))>.1
    F=field([0,1],A);G=field([1,6],B);v=np.random.default_rng(42).normal(size=(16,3))
    np.testing.assert_allclose(G.compose(F).apply(v),G.apply(F.apply(v)),atol=1e-14)
    np.testing.assert_allclose(G.compose(F).invert().apply(G.compose(F).apply(v)),v,atol=1e-14)
    assert np.array_equal(G.compose(F).apply(v)[[2,3,4,5,7,8,9,10,11,12,13,14,15]],v[[2,3,4,5,7,8,9,10,11,12,13,14,15]])
    H=field([8],B);assert np.array_equal(F.compose(H).values,H.compose(F).values)
    assert np.allclose(act(A,v),act(-A,v)) and angular_error(A,-A,spin=True)>6

def test_observed_fit_rank_and_matrix_control():
    rng=np.random.default_rng(14);x=rng.normal(size=(20,3));q=axis_angle([1,2,3],.8);y=act(q,x)
    z=fit_rotation(x,y);assert z.fit_rms<1e-14
    np.testing.assert_allclose(act(z.rotor,x),x@to_matrix(z.rotor).T,atol=1e-14)
    with pytest.raises(ValueError):fit_rotation(np.ones((5,3)),np.ones((5,3)))
    with pytest.raises(ValueError):RotorField(np.tile(q,(16,1)),(False,)*16)
