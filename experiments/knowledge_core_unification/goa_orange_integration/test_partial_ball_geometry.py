import numpy as np
from .partial_ball_geometry import partial_ball_membership,partial_ball_query

def test_joint_pair_and_three_way_incompatibility():
    vertices=np.eye(3)[:,None,:];unknown=[[np.nan]*3]
    assert partial_ball_membership(vertices[:2],[.2,.2],unknown).state==0
    d=partial_ball_membership(vertices[:2],[.2,.2],unknown,mode='pair');assert d.state==-1 and d.certified_lower>0.29
    # Each pair overlaps (squared distance midpoint .5), triple has no
    # completion at radius .55 (barycenter squared distance 2/3).
    assert partial_ball_membership(vertices,[.55]*3,unknown,mode='pair').state==0
    d=partial_ball_membership(vertices,[.55]*3,unknown,mode='dual')
    assert d.state==-1 and d.certified_lower>.11 and not d.execution_permitted
    assert partial_ball_membership(vertices,[2/3]*3,unknown,mode='dual').state==0

def test_random_mixed_completion_never_false_strict():
    rng=np.random.default_rng(21731)
    for k in range(72):
        D=(1,3,9,24,64)[k%5];q=rng.dirichlet([1,1,1],size=D);c=rng.dirichlet([1,1,1],size=(6,D));w=10**rng.uniform(-5,5,D)
        d=np.sum(np.sum((q-c)**2,axis=-1)*w,axis=-1);r=np.maximum(0,d+rng.uniform(-.1,.1,6)*max(1.,w.sum()))
        p=q.copy();p[rng.random(D)<.4]=np.nan
        true=partial_ball_membership(c,r,q,weights=w)
        for mode in ('independent','pair','dual'):
            out=partial_ball_membership(c,r,p,weights=w,mode=mode)
            assert out.state==0 or out.state==true.state

def test_exclusion_and_caps():
    c=np.eye(3)[:,None,:];q=[[np.nan]*3]
    pos=(c[:1],[3.]);exc=(c[:2],[.2,.2])
    assert partial_ball_query(pos,(exc,),q)[0]==0
    assert partial_ball_query(pos,(exc,),q,mode='pair')[0]==1
    assert partial_ball_membership(c,[.2]*3,q,mode='pair',max_pairs=0).state==0
