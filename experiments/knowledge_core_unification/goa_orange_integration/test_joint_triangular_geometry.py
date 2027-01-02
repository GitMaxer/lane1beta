import numpy as np
from .joint_triangular_geometry import joint_triangle_membership,_prepare,_cert
from .triangular_facet_geometry import triangular_envelope
from .region import Region,SourcePin
from ..goa_orange.cross_space import _SIMPLEX
from .mixed_geometry import mixed_membership

def test_joint_incompatible_and_cap():
    c=np.eye(3)[:1,None];p=np.full((1,3),np.nan);e=triangular_envelope(p,[0])
    r=Region('x',[_SIMPLEX[0]],[-1.],[-.2],(SourcePin('s','v'),))
    assert joint_triangle_membership(r,c,[.1],e,mode='independent').state==0
    assert joint_triangle_membership(r,c,[.1],e,mode='separate').state==0
    d=joint_triangle_membership(r,c,[.1],e,mode='joint')
    assert d.state==-1 and d.certified_lower>0 and d.solver_calls==3 and not d.execution_permitted
    assert joint_triangle_membership(r,c,[.1],e,mode='joint',max_solver_calls=2).state==0
    assert joint_triangle_membership(r,c,[2.],e,mode='joint').state==0
    prob,_=_prepare(r,c,[.1],e,None,1e-10)
    for a in ([0,0,0],[1,-1,1],[1e308]*3,[float('nan'),0,1]):
        assert _cert(prob,a) is None

def test_random_hidden_completions():
    rng=np.random.default_rng(24701)
    for k in range(48):
        p=rng.dirichlet([1,1,1],size=4);c=rng.dirichlet([1,1,1],size=(2,4));p[0]*=1-5e-11
        A=rng.normal(size=(2,8))*10**rng.uniform(-3,4);x=A@(p@_SIMPLEX).ravel();lo=x-rng.uniform(-.3,1,2);hi=lo+rng.uniform(.01,2,2)
        r=Region('x',A,lo,hi,(SourcePin('s','v'),));w=10**rng.uniform(-4,4,4)
        rad=np.maximum(0,np.sum((p-c)**2*w[None,:,None],axis=(1,2))+rng.uniform(-.2,.3,2))
        e=triangular_envelope(p,rng.integers(0,7,size=4))
        true=mixed_membership(r,c,rad,p,weights=w,mode='independent').state
        for mode in ('independent','separate','joint'):
            d=joint_triangle_membership(r,c,rad,e,weights=w,mode=mode)
            assert d.state==0 or d.state==true
