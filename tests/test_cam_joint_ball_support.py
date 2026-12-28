from fractions import Fraction as F
import itertools
import math
import pytest
from tools.probes.cam_research.joint_ball_support import joint_ball_support as bound


def test_constructive_intersection_strictly_tighter_exact_attainment():
    # Coordinates are already in orthogonal free/protected spaces. The
    # maximizing feasible delta=(4,3) has norm5, protected norm3.
    r=bound(9,16,5,3)
    assert 4*4+3*3==25 and 3*4+4*3==24
    assert r["support_lower"]==r["support_upper"]==24
    assert r["previous_best_upper"]==25
    assert r["projected_constraint_active"]
    assert not r["execution_permitted"] and not r["feasibility_claimed"]


def test_nonunit_pair_role_margin_counterexample():
    # g=(1,1), P onto x; G=(g,-g). Two identical source columns (0,10)
    # imply weighted initial signed margin 0 and large sphere supports.
    # Prior ball bound 2 is inconclusive at margin 1.95.
    r=bound(2,2,1,F(1,2))
    margin=F(39,20)
    assert r["previous_best_upper"]==2
    assert r["support_lower"]<r["support_upper"]<margin
    assert margin-r["support_upper"]>F(18,1000)
    # The certificate remains necessary only for this synthetic fixed problem.
    assert not r["feasibility_claimed"]


@pytest.mark.parametrize("a,b,R,D,expected,active",[
    (9,16,0,0,0,False),(9,16,0,9,0,False),
    (9,16,5,0,15,True),(9,16,5,5,25,False),(9,16,5,7,25,False),
    (9,16,5,4,25,False), # exact interior threshold
    (0,16,5,3,12,True),(0,16,5,5,20,False),
    (9,0,5,0,15,False),(9,0,5,2,15,False),
    (0,0,5,0,0,False),(0,0,0,0,0,False),
])
def test_edges(a,b,R,D,expected,active):
    r=bound(a,b,R,D)
    assert r["support_lower"]==r["support_upper"]==expected
    assert r["projected_constraint_active"] is active


def test_exact_threshold_both_sides_without_rounding():
    tiny=F(1,2**120)
    assert bound(9,16,5,F(4)-tiny)["projected_constraint_active"]
    assert not bound(9,16,5,F(4)+tiny)["projected_constraint_active"]


def test_independent_grid_never_undercovers_real_objective():
    # All actual feasible scalar coordinate pairs in these orthogonal spaces;
    # exact independent rational checks of BOTH joint constraints.
    points=[F(i,8) for i in range(-24,25)]
    checked=0
    for A,B,R,D in itertools.product((0,1,3),(0,2,4),(1,3),(F(0),F(1,2),F(3,2),F(4))):
        q=bound(A*A,B*B,R,D)
        for u,v in itertools.product(points,repeat=2):
            if u*u+v*v>R*R or abs(v)>D:
                continue
            assert A*u+B*v<=q["support_upper"]
            checked+=1
    assert checked>30_000


def test_brackets_never_weaken_previous_and_contain_formula():
    vals=(F(0),F(1,3),F(1),F(5,2),F(8),F(1,2**105))
    for a,b,R,D in itertools.product(vals,repeat=4):
        r=bound(a,b,R,D)
        assert r["support_lower"]<=r["support_upper"]<=r["previous_best_upper"]
        active=r["projected_constraint_active"]
        if not active:
            square=R*R*(a+b)
            assert r["support_lower"]**2<=square<=r["support_upper"]**2
        else:
            # Independent exact check for bound h vs sum of two roots:
            # h>=sqrt(x)+sqrt(y) iff h^2-x-y>=0 and its square>=4*x*y.
            x=(R*R-D*D)*a;y=D*D*b
            h=r["support_upper"]
            assert h*h-x-y>=0 and (h*h-x-y)**2>=4*x*y
            l=r["support_lower"]
            assert l*l-x-y<=0 or (l*l-x-y)**2<=4*x*y


@pytest.mark.parametrize("bad",[-1,F(-1,2),True,1.0,math.nan,math.inf,"1",2**32768,F(1,2**32768)],ids=["negative","fraction-negative","bool","float","nan","inf","text","huge-int","huge-denominator"])
def test_bad_exact_domain_refuses(bad):
    for i in range(4):
        q=[1,1,1,1];q[i]=bad
        with pytest.raises(ValueError):
            bound(*q)
