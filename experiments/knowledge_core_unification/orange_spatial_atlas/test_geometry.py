import numpy as np
import pytest
from .geometry import AXES,Geometry,make_geometry

@pytest.mark.parametrize("layout",["local","alternate","bridge","dense"])
def test_path_inverse_prefix_and_anchor(layout):
    rng=np.random.default_rng(42)
    a=make_geometry(7,layout);b=make_geometry(7,layout,dimension=512)
    x=rng.uniform(-.5,.5,(100,5));x[:,3]+=.5
    delta=np.array([.1,-.05,.15,0.,.4])
    v=a.encode(x);y,w=a.move(x,delta)
    np.testing.assert_allclose(w,a.encode(y),atol=3e-15,rtol=0)
    np.testing.assert_allclose(a.rotate(v,delta/3),a.rotate(a.rotate(a.rotate(v,delta/9),delta/9),delta/9),atol=3e-15,rtol=0)
    np.testing.assert_allclose(a.rotate(w,-delta),v,atol=3e-15,rtol=0)
    np.testing.assert_allclose(np.linalg.norm(v,axis=-1),1,atol=3e-15,rtol=0)
    assert np.array_equal(b.encode(x)[...,:64].view("uint64"),v.view("uint64"))
    assert np.all(a.lower_chord(x,y)<=np.linalg.norm(v-w,axis=-1)+1e-12)
    assert np.min(a.lower_chord(x,y))>0
    assert np.array_equal(a.rotate(v.astype("float32"),delta).reshape(-1,32,2)[:,~a.support(delta)].view("uint32"),v.astype("float32").reshape(-1,32,2)[:,~a.support(delta)].view("uint32"))

def test_topology_and_refusal():
    g=make_geometry(1)
    x=np.array([0.,0.,0.,.5,-np.pi]);y=x.copy();y[-1]+=2*np.pi
    assert np.array_equal(g.encode(x),g.encode(y))
    assert g.lower_chord(x,y)==0
    with pytest.raises(ValueError):g.move(x,[1.1,0.,0.,0.,0.])
    with pytest.raises(ValueError):Geometry(AXES,np.ones((32,5))*.5)
    with pytest.raises(ValueError):g.encode([0.,0.,0.,np.nan,0.])
    with pytest.raises(ValueError):g.omega[0,0]=0
