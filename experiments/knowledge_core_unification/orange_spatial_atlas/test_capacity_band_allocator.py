import numpy as np
from .capacity_band_allocator import floor_allocate,utility_allocate,monotonic_curve
def test_floor_and_curve_contract():
    c=[24,1,1,1]
    assert floor_allocate(c,4)==(1,1,1,1)
    assert sum(floor_allocate(c,8))==8 and min(floor_allocate(c,8))==1
    curve=np.array([[0,.8,.9,.95,1],[0,.6,.7,.85,.9],[0,.1,.2,.3,.4]])
    q=utility_allocate(c,4,[1,4,32],curve);assert q==(1,1,1,1)
    a=monotonic_curve([[0,.8,.7],[0,.9,.6],[0,.4,.5]])
    assert np.all(np.diff(a,axis=0)<=0)and np.all(np.diff(a,axis=1)>=0)
