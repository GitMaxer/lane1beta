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

def test_asymmetric_bounds_exact_stock_complete_and_conservative_partial():
    import pytest
    for hi in (-1e-6,1e-6):
        r=region([[1,0]],[-1e6],[hi]);centroid=np.array([[1/3]*3])
        assert r.membership((centroid@_SIMPLEX).reshape(1,-1))[0]==0
        assert partial_membership(r,centroid,mode='dual').state==0
        # Partial domain includes this ambiguous completion; cannot certify
        # all strictly inside or all outside in stock's conservative band
        # merely because one side has tiny bound magnitude.
        assert partial_membership(r,[[np.nan]*3],mode='dual').state==0
    base=region([[1,0]],[-1.],[1.])
    q=QueryRegion(base,tuple(base for _ in range(9)))
    with pytest.raises(ValueError,match='bounded aggregate region'):partial_query_membership(q,[[np.nan]*3],chart='chart',source_versions={'s':'v'},mode='dual')

def test_partial_known_coordinate_cancellation_is_never_false_outside():
    # N29: expanded A·vertices cancels differently from the actual
    # computed stock simplex coordinate when normal is large.
    partial=np.array([[1/3]*3,[np.nan]*3])
    full=np.array([[1/3]*3,[.2,.3,.5]])
    A=np.array([[1e6,1e6,0.,0.]])
    z=float(((full@_SIMPLEX).ravel()[None]@A.T)[0,0])
    r=region(A,[z-1e-13],[z+1e-13])
    assert r.membership((full@_SIMPLEX).reshape(1,-1),tolerance=0)[0]==1
    for mode in ('independent','pair','dual'):
        assert partial_membership(r,partial,mode=mode,tolerance=0).state!=-1
