import numpy as np
from .contrastive_orientation import ContrastiveOrientation
from .directed_vertex_bounds import certify_vertices

def test_exact_support_bounds_actual_pairs_and_cap():
    r=np.random.default_rng(540);d=3
    for t in range(12):
        W=r.normal(size=(d,d));p=r.uniform(0,2,d);p[0]=0
        m=ContrastiveOrientation('cross_full','x','y',d,tuple(np.r_[W.ravel(),p]),.1,1,True)
        l=r.normal(size=d);h=l+r.uniform(0,.8,d);a=r.normal(size=(5,d));b=a+r.uniform(0,.8,a.shape)
        v=certify_vertices(m,l,h,a,b)
        assert v.vertices==8 and not v.execution_permitted
        for i in range(40):
            x=r.uniform(l,h);y=r.uniform(a,b);s=m.score(x[None],y,source_view='x',target_view='y')[0];g=s[:,None]-s[None,:]
            assert ((g>=v.pair_lower)&(g<=v.pair_upper)).all()
            assert np.argmin(s)in v.possible
        assert certify_vertices(m,l,h,a,b,cap_vertices=4).vertices==0

def test_exact_vertices_recover_shared_support_noncorner_target_minimum():
    m=ContrastiveOrientation('cross_full','x','y',2,(1.,0.,0.,1.,1.,1.),.1,1,True)
    lo=np.array([0.,0.]);hi=np.array([.01,.01]);a=np.array([[-.1,-.1],[1.,1.]]);b=np.array([[.1,.1],[1.2,1.2]])
    c=certify_vertices(m,lo,hi,a,b)
    assert c.winner==0 and c.possible==(0,) and c.pair_upper[0][1]<0
