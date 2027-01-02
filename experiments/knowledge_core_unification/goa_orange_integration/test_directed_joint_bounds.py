import numpy as np
from .contrastive_orientation import ContrastiveOrientation
from .directed_joint_bounds import bound_directed_joint
from .directed_joint_refinement import refine_directed_joint,replay_joint_prefix

def test_full_numeric_containment_and_replay():
    rng=np.random.default_rng(42);d=5
    m=ContrastiveOrientation('cross_full','a','b',d,tuple(np.r_[rng.normal(size=d*d),rng.uniform(0,2,d)]),.1,1,True)
    for k in range(12):
        l=rng.normal(size=d);h=l+rng.uniform(0,.5,d);a=rng.normal(size=(4,d));z=a+rng.uniform(0,.5,a.shape)
        b=bound_directed_joint(m,l,h,a,z)
        for t in range(30):
            x=rng.uniform(l,h);y=rng.uniform(a,z);s=m.score(x[None],y,source_view='a',target_view='b')[0];g=s[:,None]-s[None,:]
            assert ((s>=b.ratio_lower)&(s<=b.ratio_upper)).all()
            assert ((g>=b.pair_lower)&(g<=b.pair_upper)).all()
            if b.pair_winner is not None:assert np.argmin(s)==b.pair_winner
        for pol in ('uniform','linear','pivot_linear'):
            x=rng.uniform(l,h);y=rng.uniform(a,z);r=refine_directed_joint(m,l,h,a,z,x,y,budget_bits=32,policy=pol)
            assert replay_joint_prefix(l,h,a,z,r.records)==(r.query_lower,r.query_upper,r.target_lower,r.target_upper)
            assert np.argmin(m.score(x[None],y,source_view='a',target_view='b')[0]) in r.possible
            # strict tie refusal
    a=np.ones((2,d));l=np.ones(d);b=bound_directed_joint(m,l,l,a,a);assert b.pair_winner is None and b.pair_possible==(0,1)
