import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .region import Region,SourcePin,QueryRegion
from .partial_constraint_geometry import partial_membership,partial_query_membership

def region(a,lo,hi):return Region('chart',np.asarray(a),np.asarray(lo),np.asarray(hi),(SourcePin('s','v'),))

def test_joint_pair_excludes_mutually_incompatible_linear_constraints():
    # Individually possible x>=.6 and y<=0, but not jointly on triangle.
    r=region([[1,0],[0,1]],[.6,-1.],[1.,0.])
    unknown=[[np.nan]*3]
    assert partial_membership(r,unknown).state==0
    for mode in ('pair','dual'):
        d=partial_membership(r,unknown,mode=mode)
        assert d.state==-1 and d.certified_lower>0 and not d.execution_permitted
        assert np.isclose(sum(d.certificate_weights),1)
    # A true feasible completion cannot become joint rejection.
    r2=region([[1,0],[0,1]],[.2,-1.],[1.,.1])
    assert partial_membership(r2,unknown,mode='dual').state==0

def test_random_feasible_completion_soundness_and_full_parity():
    rng=np.random.default_rng(21699)
    for _ in range(40):
        full=rng.dirichlet([1,1,1],size=4);p=full.copy();p[rng.random(4)<.45]=np.nan
        A=rng.normal(size=(6,8));x=(full@_SIMPLEX).ravel();z=A@x
        if _%2:lo=z+rng.uniform(-.6,.6,6);hi=lo+rng.uniform(.1,.8,6)
        else:lo=z-.1;hi=z+.1
        r=region(A,lo,hi);true=int(r.membership(x[None])[0])
        assert partial_membership(r,full).state==true
        for mode in ('independent','pair','dual'):
            d=partial_membership(r,p,mode=mode)
            assert d.state==0 or d.state==true

def test_partial_query_exclusion_and_caps():
    pos=region([[1,0]],[ -1.],[1.]);exc=region([[1,0],[0,1]],[.6,-1.],[1.,0.])
    q=QueryRegion(pos,(exc,));x=[[np.nan]*3]
    assert partial_query_membership(q,x,chart='chart',source_versions={'s':'v'})[0]==0
    assert partial_query_membership(q,x,chart='chart',source_versions={'s':'v'},mode='pair')[0]==1
    assert partial_membership(exc,x,mode='pair',max_pairs=0).state==0
