import numpy as np
from .retentive_harmonic_metric import fit_metric,plane_gap,source_rows
from ziwago.core import harmonic_microzones as h

def test_metric_qualified_and_held_veto():
    # First two planes: recovering negative margin is possible without
    # damage to old independent positive contrast. CAL and protection veto.
    f=np.zeros((4,32));f[0,:2]=[1,-1.1];f[1,:2]=[1,-1.2];f[2,:2]=[1,0];f[3,2]=1
    p=np.zeros((2,32));p[:,2]=1
    r=fit_metric(f,f.copy(),p);assert r.status=='selected' and r.fit_gain==2 and r.cal_gain==2
    assert abs(sum(r.weights)-32)<1e-8 and min(r.weights)>=.25-1e-10
    q=np.zeros((2,32));q[:,:2]=[-1,1.1]
    r=fit_metric(f,f.copy(),q);assert r.status=='retention_rejected' and r.weights==(1.,)*32
    r=fit_metric(f,q,p);assert r.status=='cal_rejected' and r.weights==(1.,)*32

def test_rotation_invariance_plane_metric():
    x=np.arange(40).reshape(1,8,5);y=x+5;z=x+11;s=np.arange(8)*13
    np.testing.assert_allclose(plane_gap(x,y,z),plane_gap(h.shift_bins(x,s),h.shift_bins(y,s),h.shift_bins(z,s)),atol=1e-15,rtol=0)
    assert source_rows(x,y,z).shape==(0,32)
