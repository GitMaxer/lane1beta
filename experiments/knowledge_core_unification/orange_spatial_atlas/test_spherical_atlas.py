import numpy as np
from scipy.spatial.transform import Rotation
from experiments.knowledge_core_unification.orange_spatial_atlas.spherical_atlas import SphericalBand,rotate_code,rotation_block

def test_kernel_and_rotor_representation():
    rng=np.random.default_rng(42);x=rng.normal(size=(20,3));y=rng.normal(size=(20,3))
    b=SphericalBand(0,7,(.125,)*8);X=b.encode(x);Y=b.encode(y)
    assert np.max(abs(np.linalg.norm(X,axis=1)-1))<1e-12
    assert np.max(abs(np.sum(X*Y,1)-b.kernel(x,y)))<1e-12
    A=Rotation.from_rotvec([.2,.3,.4]);B=Rotation.from_rotvec([-.4,.1,.2])
    z=rotate_code(b,rotate_code(b,X,A),B)
    assert np.max(abs(z-b.encode((B*A).apply(x))))<1e-11
    for l in (1,4,7):
        a=rotation_block(A,l);bb=rotation_block(B,l);c=rotation_block(B*A,l)
        assert np.max(abs(a@bb-c))<1e-11 and np.max(abs(a.T@a-np.eye(len(a))))<1e-11
        assert np.max(abs(a@bb-bb@a))>1e-3
