import numpy as np
from scipy.spatial.transform import Rotation
from experiments.knowledge_core_unification.orange_spatial_atlas.spherical_atlas import SphericalBand
from experiments.knowledge_core_unification.orange_spatial_atlas.spherical_offgrid import basis,jacobian,refine
def test_tangent_derivative_and_monotonic_refinement():
    b=SphericalBand(0,7,(.125,)*8)
    v=np.array([[1.,0.,0.],[0.,1.,0.]])
    C=b.encode(v);ax=basis(v);J=jacobian(b,C,ax);eps=1e-6
    for k in (0,1):
        n=(b.encode(Rotation.from_rotvec(eps*ax[:,k]).apply(v))-b.encode(Rotation.from_rotvec(-eps*ax[:,k]).apply(v)))/(2*eps)
        assert np.max(abs(n-J[:,k]))<1e-8
    target=Rotation.from_rotvec([.02,-.03,.04]).apply(v);q=np.array([.8,1.1])@b.encode(target)
    z,w,res,old,n=refine(b,v,q,5)
    assert n>0 and res@res<old*1e-3 and np.max(abs(np.linalg.norm(z,axis=1)-1))<1e-12
