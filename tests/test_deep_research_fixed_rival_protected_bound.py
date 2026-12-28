from fractions import Fraction as F
import itertools,math
import pytest
from tools.probes.deep_research.fixed_rival_protected_bound import fixed_rival_protected_bound as bound

def run(x=(1,1),w=(3,0),v=(0,0),p=((1,0),),cap=25,m=1):
    return bound(x,w,v,p,norm_cap_squared=cap,required_margin=m)

def test_exact_attaining_fixed_rival_and_margin_deficit():
    # Protected x-coordinate 3, free y cap4; target max score 7, rival 8.
    r=run(v=(4,4),m=0)
    assert r["protected_source_norm_squared"]==9
    assert r["fixed_rival_score"]==8
    assert r["max_margin_lower"]==r["max_margin_upper"]==-1
    assert r["certified_shortfall_lower"]==1
    assert r["status"]=="CERTIFIED_MARGIN_INFEASIBLE"
    assert not r["feasibility_claimed"] and not r["execution_permitted"]

def test_exact_equality_is_not_infeasibility_and_next_binary_margin_is():
    a=run(v=(2,3),m=2.)
    b=run(v=(2,3),m=math.nextafter(2.,math.inf))
    assert a["max_margin_upper"]==2 and a["status"]=="INCONCLUSIVE_NECESSARY_BOUND"
    assert b["certified_shortfall_lower"]==F(math.nextafter(2.,math.inf))-2>0

def test_infeasible_cap_protected_component_distinct_from_margin():
    r=run(cap=8)
    assert r["status"]=="CERTIFIED_CAP_INFEASIBLE" and r["max_margin_upper"] is None
    # Cap below original total norm is allowed when protected component fits.
    r=run(w=(3,12),cap=9,m=0)
    assert r["max_margin_lower"]==r["max_margin_upper"]==3

def test_near_rank_and_singular_exact_not_svd():
    r=run(p=((1,1),(2,2),(0,0)))
    assert r["protected_rank"]==1
    r=run(p=((1,1),(1,math.nextafter(1.,math.inf))))
    assert r["protected_rank"]==2 and r["residual_read_norm_squared"]==0
    assert r["max_margin_lower"]==r["max_margin_upper"]==3

def test_zero_read_and_no_protection():
    assert run(x=(0,0),cap=9,m=0)["max_margin_upper"]==0
    r=run(x=(3,4),p=(),v=(1,1),cap=4,m=3)
    assert r["max_margin_upper"]==3
    assert r["status"]=="INCONCLUSIVE_NECESSARY_BOUND"

def test_outward_irrational_and_subnormal_exact_controls():
    r=run(x=(0,1),w=(0,1),cap=2,m=2)
    lo,hi=r["max_margin_lower"],r["max_margin_upper"]
    assert lo*lo<2<hi*hi and hi-lo==F(1,2**96)
    tiny=math.nextafter(0.,1.)
    r=run(x=(0,tiny),w=(0,1),p=(),cap=1,m=tiny)
    assert r["max_margin_upper"]==F(tiny)
    assert r["status"]=="INCONCLUSIVE_NECESSARY_BOUND"

def test_independent_exhaustive_grid_does_not_exclude_actual_feasible_margin():
    grid=[F(i,8) for i in range(-24,25)]
    count=0
    for stale,read,src,rival,cap in [
        (((1,0),),(1,2),(1,0),(0,1),9),
        (((1,1),),(2,-1),(1,0),(1,1),9),
        ((),(1,1),(1,1),(-1,1),9),
        (((1,1),(1,-1)),(2,1),(1,0),(0,1),9),
    ]:
        r=run(read,src,rival,stale,cap,1)
        for w in itertools.product(grid,repeat=2):
            if sum(q*q for q in w)>cap:continue
            if any(sum(a*(b-c) for a,b,c in zip(p,w,src))!=0 for p in stale):continue
            gap=sum(a*(b-c) for a,b,c in zip(read,w,rival))
            assert gap<=r["max_margin_upper"]
            if gap>=1:assert r["status"]=="INCONCLUSIVE_NECESSARY_BOUND"
            count+=1
    assert count>1000

@pytest.mark.parametrize("bad",[True,math.nan,math.inf,-math.inf,"1",object(),2**32768,F(1,2**32768)],
                         ids=["bool","nan","inf","neg-inf","text","object","huge","huge-denom"])
def test_invalid_exact_scalar_refuses(bad):
    for kw in [dict(x=(bad,0)),dict(w=(bad,0)),dict(v=(bad,0)),dict(p=((bad,0),)),dict(cap=bad),dict(m=bad)]:
        with pytest.raises(ValueError):run(**kw)

@pytest.mark.parametrize("bad",[dict(cap=-1),dict(m=-1),dict(p=((1,),)),dict(p=((1,0),)*5),dict(x=[1,0]),dict(w=(1,)),dict(v=(1,2,3))])
def test_bad_cap_and_geometry(bad):
    with pytest.raises(ValueError):run(**bad)

def test_fixed_rival_scope_not_equivalent_to_two_mutable_columns():
    # Fixed opponent (4,4) makes target margin <= -1. If incorrectly allowed
    # to move it to (4,-4), a two-mutable-column witness exists within the
    # same protected x-coordinate, original rival norm and joint radius 9.
    a=run(v=(4,4),m=1)
    target0=(3,0);rival0=(4,4);target=(3,4);rival=(4,-4)
    assert a["max_margin_upper"]==-1
    assert target[0]==target0[0] and rival[0]==rival0[0]
    assert sum(z*z for z in target)==25
    assert sum(z*z for z in rival)==sum(z*z for z in rival0)
    assert sum((u-v)**2 for old,new in ((target0,target),(rival0,rival)) for u,v in zip(old,new))<=81
    assert sum(target)-sum(rival)==7>=1
