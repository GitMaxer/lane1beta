"""Independent exact support, false-positive and bounded-domain controls."""
from fractions import Fraction as F
import itertools
import math
import numpy as np
import pytest
from tools.probes.cam_research.measured_source_sphere_bound import measured_source_sphere_bound as bound


def run(x, w, *, labels=(1,-1), weights=(1,1), margin=.1, radius=8., protect=None, drift=0., tol=(0.,0.)):
    x=np.array(x,dtype=np.float64);w=np.array(w,dtype=np.float64)
    p=None if protect is None else np.array(protect,dtype=np.float64)
    return bound(x,np.array(labels,dtype=np.int64),w,weights,column_ids=(8,9),required_margin=margin,
                 radius=radius,norm_tolerances=tol,protected_rows=p,protected_drift=drift)


def test_distinct_measured_nonunit_caps_not_common_unit_or_radius():
    r=run([[1,0],[-1,0]],[[0,0],[.5,2]],margin=2.625)
    assert r['measured_norm_brackets']==((F(1,2),F(1,2)),(F(2),F(2)))
    assert r['individual_free_norm_upper']==(F(1,2),F(2))
    assert r['selected_support']=='measured_source_sphere'
    assert r['support_upper_bounds']['frobenius_ball']>10
    assert r['upper_support']==F(5,2) and r['certified_shortfall_lower']==F(1,8)
    assert r['status']=='CERTIFIED_PAIRWISE_INFEASIBLE' and not r['release_permitted'] and not r['feasibility_claimed']


def test_translation_of_nonunit_source_not_reported_as_new_capacity():
    r=run([[1,0],[-1,0]],[[.5,-2],[0,0]],margin=2.625)
    assert r['weighted_deficit']==F(1,8) and r['support_upper_bounds']['measured_source_sphere']==0
    assert r['certified_shortfall_lower']==F(1,8)


def test_exact_boundary_and_next_float_above_are_distinguished():
    args=([[1,0],[-1,0]],[[0,0],[.5,2]])
    exact=run(*args,margin=2.5)
    above=run(*args,margin=math.nextafter(2.5,math.inf))
    assert exact['gap_lower']==0 and exact['status']=='INCONCLUSIVE_NECESSARY_BOUND'
    assert above['gap_lower']==F(math.nextafter(2.5,math.inf))-F(5,2)>0
    assert above['status']=='CERTIFIED_PAIRWISE_INFEASIBLE'
    assert not exact['feasibility_claimed'] # not a rounded FP32/native score claim


def test_alias_any_nonunit_source_even_unequal_integer_witness_multiplicity():
    r=run([[.375,2],[.375,2],[0,3]],[[.7,-2],[1,3]],labels=(1,-1,1),weights=(123,123,0),margin=.05)
    assert r['simplex_weights']==(F(1,2),F(1,2),0)
    assert r['weighted_signed_feature_squared_norm']==0
    assert all(v==0 for v in r['support_upper_bounds'].values())
    assert r['certified_shortfall_lower']==F(.05)


def test_exact_oblique_protection_and_dependent_rows_no_svd_rank_truncation():
    x=[[1,-1],[-1,1]];w=[[1,-2],[1,-2]]
    r=run(x,w,protect=[[1,1],[2,2],[0,0]])
    assert r['protected_rank']==1 and r['individual_free_norm_upper'][0]<F(1,10**12)
    assert r['support_upper_bounds']['measured_source_sphere']<F(1,10**10)
    assert r['status']=='CERTIFIED_PAIRWISE_INFEASIBLE'
    # Near-dependent but exact independent source rows span all coordinates.
    r=run(x,w,protect=[[1,1],[1,math.nextafter(1.,math.inf)]])
    assert r['protected_rank']==2 and r['support_upper_bounds']['protected_ball']==0
    assert r['status']=='CERTIFIED_PAIRWISE_INFEASIBLE'


def test_tolerance_is_individual_and_protected_drift_global_not_per_row():
    x=[[1,0],[-1,0]];w=[[0,0],[.5,2]]
    r=run(x,w,protect=[[0,1]],tol=(.125,.25),drift=.25,margin=3.)
    # Actual source norms 0.5 and 2, lower preserved y lengths 0.25/1.75.
    expected=(F(5,8)**2-F(1,4)**2,F(9,4)**2-F(7,4)**2)
    for cap,square in zip(r['individual_free_norm_upper'],expected):
        assert cap*cap>=square and cap*cap-square<F(1,10**20)
    assert r['status']=='CERTIFIED_PAIRWISE_INFEASIBLE'


def test_independent_exhaustive_exact_grid_never_undercovers_actual_support():
    # Independent reference enumerates both final columns, checking real
    # squared Euclidean radii, individual measured norm corridors and exact
    # protected span by scalar formulas, without calling implementation math.
    unit=[(F(1),F(0)),(F(0),F(1)),(F(-1),F(0)),(F(0),F(-1))]
    unit += [(a*x,b*y) for x,y in [(F(3,5),F(4,5)),(F(4,5),F(3,5))] for a,b in itertools.product((-1,1),repeat=2)]
    coords=[(r*x,r*y) for r in (1,2) for x,y in unit]
    x=[(F(2),F(1)),(F(-1),F(3)),(F(0),F(-2))];y=(1,-1,1);weights=(2,3,1)
    g=tuple(sum(F(w,6)*s*a[j] for w,s,a in zip(weights,y,x)) for j in range(2))
    scenarios=[(((1,0),(0,2)),None,F(0)),(((1,0),(0,2)),[(1,1)],F(1,2)),(((1,0),(0,2)),[(0,1)],F(1)),(((0,1),(2,0)),[(1,-1)],F(1))]
    checked=0
    for source,protect,drift in scenarios:
        w=np.array(source,dtype=np.float64).T
        r=run(x,w,labels=y,weights=weights,radius=3.,margin=1.,protect=protect,drift=float(drift),tol=(0.,0.))
        for c0,c1 in itertools.product(coords,repeat=2):
            v=(c0,c1)
            if any(sum(q*q for q in v[j])!=sum(q*q for q in source[j]) for j in range(2)):continue
            delta=tuple(tuple(v[j][k]-source[j][k] for k in range(2)) for j in range(2))
            if sum(q*q for row in delta for q in row)>9:continue
            if protect is not None:
                h=protect[0];protection=sum(sum(a*b for a,b in zip(row,h))**2 for row in delta)/F(sum(i*i for i in h))
                if protection>drift*drift:continue
            support=sum(g[k]*(delta[0][k]-delta[1][k]) for k in range(2))
            assert all(support<=u for u in r['support_upper_bounds'].values())
            if all(y[i]*sum(x[i][k]*(v[0][k]-v[1][k]) for k in range(2))>=1 for i in range(len(x))):
                assert r['status']=='INCONCLUSIVE_NECESSARY_BOUND'
            checked+=1
    assert checked>=20


def test_known_exact_feasible_nonunit_rotation_in_oblique_old_span():
    # Swapping first two coordinates leaves old sum-direction projection
    # exactly preserved and gives an explicit feasible pair; not solver output.
    W=np.array([[0,2],[2,0],[1,.5]],np.float64)
    C=W.copy();C[[0,1]]=C[[1,0]]
    X=np.array([[1,-1,0],[-1,1,0],[1,0,0]],np.float64);labels=np.array([1,-1,1],np.int64)
    assert np.min(labels*(X@(C[:,0]-C[:,1])))>=1
    assert np.array_equal(np.sum(W**2,axis=0),np.sum(C**2,axis=0))
    assert np.array_equal(W[:2].sum(axis=0),C[:2].sum(axis=0))
    r=bound(X,labels,W,(1,1,1),column_ids=(8,9),required_margin=1.,radius=4.,protected_rows=np.array([[1.,1.,0.]]))
    assert r['status']=='INCONCLUSIVE_NECESSARY_BOUND' and not r['feasibility_claimed']


def test_shape_dtype_and_validation_before_bounded_projection():
    X=np.array([[1.,0],[-1.,0]],np.float32);Y=np.array([1,-1],np.int64);W=np.eye(2,dtype=np.float32)
    kw=dict(column_ids=(8,9),required_margin=.05,radius=1.)
    for bad in [np.ones((65,2)),np.ones((2,1025)),np.ones((2,2),dtype=np.int32),[[1,0],[-1,0]],np.array([[np.inf,0],[-1,0]]),np.array([[np.nan,0],[-1,0]])]:
        with pytest.raises(ValueError):bound(bad,Y,W,(1,1),**kw)
    for bad in [np.zeros((2,2),np.float32),np.array([[1.,0.],[0,0.]]),np.ones((2,3)),np.ones((1,2)),np.array([[1e9,0.],[0,1.]])]:
        with pytest.raises(ValueError):bound(X,Y,bad,(1,1),**kw)
    for bad in [np.array([1,1],np.int64),np.array([True,False]),np.array([1,-1],np.float64),np.array([1],np.int64)]:
        with pytest.raises(ValueError):bound(X,bad,W,(1,1),**kw)
    for bad in [(0,0),(1,-1),(True,1),(1.,1.),(1,),(1,1,1),(2**32,1),[1,1]]:
        with pytest.raises(ValueError):bound(X,Y,W,bad,**kw)
    for key,bad in [('column_ids',(8,8)),('column_ids',(True,9)),('column_ids',(8,50257)),('required_margin',0),('required_margin',True),('required_margin',float('nan')),('radius',-1),('radius',float('inf')),('radius',10**10000),('norm_tolerances',(0,)),('norm_tolerances',(0,-1)),('protected_drift',True),('protected_rows',np.zeros((5,2))),('protected_rows',np.zeros((1,3))),('protected_rows',np.zeros((1,2),dtype=np.int64))]:
        with pytest.raises(ValueError):bound(X,Y,W,(1,1),**(kw|{key:bad}))


def test_noncontiguous_inputs_exact_and_unchanged():
    X=np.array([[1.,0.],[-1.,0.]],np.float32)[:,::-1];W=np.array([[0.,2.],[.5,0.]],np.float32)[:,::-1]
    Y=np.array([1,-1],np.int64);before=(X.tobytes(),W.tobytes(),Y.tobytes())
    kw=dict(column_ids=(9,8),required_margin=.1,radius=.5)
    a=bound(X,Y,W,(1,1),**kw);b=bound(X.copy(),Y.copy(),W.copy(),(1,1),**kw)
    assert a==b and (X.tobytes(),W.tobytes(),Y.tobytes())==before


def test_large_bounded_actual_feature_width_exact_rational_controls():
    rng=np.random.default_rng(42);n,d=64,1024
    X=(rng.integers(-32,33,size=(n,d))/128).astype(np.float32)
    W=(rng.integers(-32,33,size=(d,2))/128).astype(np.float32)
    P=(rng.integers(-4,5,size=(4,d))/32).astype(np.float32)
    Y=np.where(np.arange(n)%2==0,1,-1).astype(np.int64)
    r=bound(X,Y,W,tuple(range(1,n+1)),column_ids=(8,9),required_margin=.125,radius=4.,protected_rows=P,protected_drift=.01)
    assert r['protected_rank']==4 and len(r['simplex_weights'])==n and sum(r['simplex_weights'])==1
    assert isinstance(r['gap_lower'],F) and r['upper_support']==min(r['support_upper_bounds'].values())


def test_fp64_subnormal_exact_dyadic_boundary_not_false_positive():
    v=np.nextafter(np.float64(0),np.float64(1));X=np.array([[v,0],[-v,0]],np.float64)
    W=np.array([[1.,-1.],[0,0]],np.float64);Y=np.array([1,-1],np.int64)
    r=bound(X,Y,W,(1,1),column_ids=(8,9),required_margin=float(v),radius=0.)
    assert r['weighted_deficit']==-F(float(v)) and r['status']=='INCONCLUSIVE_NECESSARY_BOUND'


def test_independent_grid_nonzero_norm_corridors_and_global_drift():
    # Nonzero tolerances genuinely enlarge the permitted set. Independent
    # scalar geometry checks all candidate columns on a half-unit grid.
    points=list(itertools.product([F(i,2) for i in range(-5,6)],repeat=2))
    source=((F(1),F(0)),(F(0),F(2))); tol=(F(1,2),F(1,4)); norm=(F(1),F(2));drift=F(3,4);rad=F(3)
    W=np.array(source,dtype=np.float64).T
    r=run([[1,2],[-1,-2]],W,margin=.1,radius=float(rad),protect=[[1,1]],drift=float(drift),tol=tuple(map(float,tol)))
    checked=0;outside_exact_sphere=0
    for a,b in itertools.product(points,repeat=2):
        c=(a,b)
        squares=tuple(sum(v*v for v in column) for column in c)
        if any(not (norm[j]-tol[j])**2<=squares[j]<=(norm[j]+tol[j])**2 for j in range(2)):continue
        delta=tuple(tuple(c[j][k]-source[j][k] for k in range(2)) for j in range(2))
        if sum(v*v for col in delta for v in col)>rad*rad:continue
        if sum(sum(col)**2/2 for col in delta)>drift*drift:continue
        support=delta[0][0]+2*delta[0][1]-delta[1][0]-2*delta[1][1]
        assert all(support<=u for u in r['support_upper_bounds'].values())
        checked+=1;outside_exact_sphere+=int(any(squares[j]!=norm[j]**2 for j in range(2)))
    assert checked>=20 and outside_exact_sphere>0


def test_source_receipt_binds_actual_selected_columns_and_no_native_inference():
    X=np.array([[1.,0.],[-1.,0.]],np.float32);Y=np.array([1,-1],np.int64)
    W=np.array([[1.,0.],[0.,2.]],np.float32)
    kw=dict(column_ids=(8,9),required_margin=.05,radius=1.)
    a=bound(X,Y,W,(1,1),**kw);changed=W.copy();changed[0,0]=np.nextafter(np.float32(1),np.float32(2))
    b=bound(X,Y,changed,(1,1),**kw)
    assert a['input_array_sha256']['source_columns']!=b['input_array_sha256']['source_columns']
    assert a['input_array_sha256']['features']==b['input_array_sha256']['features']
    assert a['input_array_sha256']['protected_rows'] is None
    assert a['required_margin']==F(.05) and a['declared_radius']==1
    assert not a['release_permitted'] and not a['feasibility_claimed']
