import numpy as np
from scipy.spatial.transform import Rotation
from experiments.knowledge_core_unification.orange_spatial_atlas.spherical_atlas import SphericalBand,rotation_block
from experiments.knowledge_core_unification.orange_spatial_atlas.spherical_rotor_generators import generators,block,apply_band

def test_analytic_rotation_generators_against_direct_and_interpolation():
    rng=np.random.default_rng(42);x=rng.normal(size=(20,3));b=SphericalBand(0,7,(.125,)*8);X=b.encode(x)
    for r in ([.2,.3,.4],[-.4,.1,.2],[0,0,3.14159265],[.001,-.002,.0003]):
        R=Rotation.from_rotvec(r)
        a,_=apply_band(b,X,r);z,_=apply_band(b,X,r,taylor=True)
        assert np.max(abs(a-b.encode(R.apply(x))))<1e-11
        assert np.max(abs(z-a))<1e-11
        for l in (1,4,7):
            assert np.max(abs(block(l,r)-rotation_block(R,l)))<1e-11
    G=generators(7);assert np.max(abs(G[0]@G[1]-G[1]@G[0]+G[2]))<1e-12
