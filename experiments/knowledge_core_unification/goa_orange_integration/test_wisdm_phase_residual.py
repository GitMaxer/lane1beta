import numpy as np
from .benchmark_wisdm_phase_residual import rank_quantile,radii_from,error,metrics

def test_group_max_not_window_count_and_small_group():
    s=np.array([.01]*40+[.2,.3]);g=np.array([0]*40+[1,2])
    q,n,k=rank_quantile(s,g)
    assert q is None and n==3 and k==4
    q,n,k=rank_quantile(np.arange(9)/20,np.arange(9))
    assert n==9 and k==9 and q==.4

def test_wrap_radius_and_material_information():
    e=error(np.array([[.99,.1],[.5,.4]]),np.array([[.01,.2],[0,.4]]))
    r=radii_from(.25,np.array([1.,2.]),2,np.array([[False,True],[False,False]]))
    assert e[0,0]<.021 and r[0,1]==.5
    m=metrics(e,r,np.array([0,1]))
    assert m['row_covered']==1 and m['material_planes']==2 and m['material_rows']==0
