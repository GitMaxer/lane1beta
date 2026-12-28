import math
import pytest
from tools.probes.cam_research.radius_endpoint_reference import (
    Finding as F, VerifiedPoint as P, required_radius_interval as interval,
)

KEY = "a" * 64
def pt(radius, status):
    return P(KEY, radius, status)


def test_zero_original_is_exact_even_at_positive_tested_radius():
    assert interval((pt(1.75, F.ORIGINAL_FEASIBLE), pt(2., F.UNKNOWN))).lower_closed
    assert interval((pt(1.75, F.ORIGINAL_FEASIBLE),)).upper == 0.
    assert interval((pt(1.75, F.ORIGINAL_FEASIBLE),)).lower == 0.


def test_only_feasible_has_inclusive_domain_floor():
    result = interval((pt(1., F.UNKNOWN), pt(1.75, F.FEASIBLE)))
    assert (result.lower, result.lower_closed, result.upper) == (0., True, 1.75)


def test_only_unknown_has_no_feasible_bound():
    result = interval((pt(1., F.UNKNOWN),))
    assert (result.lower, result.lower_closed, result.upper) == (0., True, None)
    assert result.execution_permitted is False


def test_infeasible_at_zero_excludes_zero_even_if_no_positive_lower():
    result = interval((pt(0., F.INFEASIBLE), pt(2., F.FEASIBLE)))
    assert (result.lower, result.lower_closed, result.upper) == (0., False, 2.)


def test_only_infeasible_has_no_feasible_bound():
    result = interval((pt(1., F.INFEASIBLE), pt(2., F.UNKNOWN)))
    assert (result.lower, result.lower_closed, result.upper) == (1., False, None)


@pytest.mark.parametrize("lo,hi", [
    (1.80078125, 1.80468750), (1.96875000, 1.97265625),
    (1.84375000, 1.84765625), (1.76953125, 1.77343750),
    (1.91015625, 1.91406250),
])
def test_reported_cv_explicit_infeasible_brackets_preserved(lo, hi):
    result = interval((pt(1.75, F.INFEASIBLE), pt(2., F.FEASIBLE),
                       pt(lo, F.INFEASIBLE), pt(hi, F.FEASIBLE)))
    assert (result.lower, result.lower_closed, result.upper) == (lo, False, hi)


@pytest.mark.parametrize("p,q", [
    (pt(1., F.INFEASIBLE), pt(1., F.FEASIBLE)),
    (pt(1.5, F.INFEASIBLE), pt(1., F.FEASIBLE)),
    (pt(0., F.INFEASIBLE), pt(1., F.ORIGINAL_FEASIBLE)),
    (pt(1.5, F.INFEASIBLE), pt(2., F.ORIGINAL_FEASIBLE)),
])
def test_contradictory_witnesses_refuse(p, q):
    with pytest.raises(ValueError, match="Contradictory"):
        interval((p,q))


def test_feasible_at_zero_closes_zero():
    r = interval((pt(0., F.FEASIBLE),))
    assert (r.lower, r.lower_closed, r.upper) == (0., True, 0.)


def test_unknown_does_not_change_bracket_and_permutation_independent():
    p, q = pt(1., F.INFEASIBLE), pt(2., F.FEASIBLE)
    assert interval((p,q)) == interval((q,pt(1.99,F.UNKNOWN),p,p))


@pytest.mark.parametrize("r", [True, math.nan, math.inf, 10**400, -1., 2.1, "1"])
def test_malformed_radius_refuses(r):
    with pytest.raises(ValueError):
        pt(r,F.FEASIBLE)


def test_mixed_identities_and_unqualified_inputs_refuse():
    p = pt(1., F.FEASIBLE)
    with pytest.raises(ValueError, match="Mixed"):
        interval((p,P("b"*64,2.,F.UNKNOWN)))
    with pytest.raises(ValueError):
        P(KEY, 1., "certified_feasible")
    for x in ((), [p], ({"radius":1., "status":"certified_feasible"},), (p,)*257):
        with pytest.raises(ValueError):
            interval(x)
