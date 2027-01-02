"""Complementary exact binomial GROUP-event gate, not query-fraction risk.

This distinct target requires independently and identically sampled whole group
panels, a fixed predeclared policy and an external exact outcome verifier.
No native/HKB authority or permission. Plan.delta is the allocated family error
for this method; if both risk methods are considered, preallocate separately.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
try:
    from .computation_risk_certificate import assess as assess_mean, _digest
except ImportError:
    from computation_risk_certificate import assess as assess_mean, _digest


def _tail_leq(n,k,a,b,level):
    """Exact comparison P_{a/b}(Bin(n,p)<=k)<=level; no float."""
    if a==0: return F(1)<=level
    if a==b: return k<n or F(1)<=level
    q=b-a
    term=q**n
    total=term
    # term_j = C(n,j) a^j q^(n-j); all integer.
    for j in range(1,k+1):
        term=term*(n-j+1)*a//(j*q)
        total+=term
    return total*level.denominator<=level.numerator*b**n


def upper_cp(n,k,level,*,scale=10**6):
    """One-sided Clopper-Pearson upper bound rounded UP on rational grid.

    n is the actual eligible independent group count (not number of queries)
    k is count of eligible groups containing at least one failure.
    For n=0 bound is uninformative 1; for k=n, bound 1.
    For k<n, root of binomial lower-tail equation inverted by exact integer
    comparison. Return hi/scale so rounding cannot narrow the interval.
    """
    if any(type(x) is not int for x in (n,k,scale)) or n<0 or k<0 or k>n or scale<1 or type(level) is not F or not 0<level<1:
        raise ValueError('invalid binomial arguments')
    if n==0 or k==n: return F(1)
    lo,hi=0,scale
    while hi-lo>1:
        mid=(lo+hi)//2
        if _tail_leq(n,k,mid,scale,level):
            hi=mid
        else:
            lo=mid
    return F(hi,scale)


def min_zero_failure_groups(target,level):
    """Exact minimum n by (1-target)^n <= level, for assumption/design only."""
    if type(target) is not F or type(level) is not F or not 0<target<1 or not 0<level<1:
        raise ValueError('invalid risk/allocation')
    q=1-target
    def sufficient(n):
        return q.numerator**n*level.denominator<=level.numerator*q.denominator**n
    lo,hi=0,1
    while not sufficient(hi): hi*=2
    while hi-lo>1:
        mid=(lo+hi)//2
        if sufficient(mid): hi=mid
        else: lo=mid
    return hi


@dataclass(frozen=True)
class GroupEventBound:
    policy: str
    groups: int
    accepted_groups: int
    unsafe_groups: int
    opportunity_groups: int
    missed_groups: int
    censored_groups: int
    censored_without_verified_opportunity_groups: int
    upper_unsafe_given_accepted_group: F
    upper_miss_given_opportunity_group: F
    lower_case_coverage_owner_mean: F
    lower_verified_case_opportunity_owner_mean: F
    upper_paired_normalized_cost_owner_mean: F
    accepted_cases: int
    abstained_cases: int
    total_work: int
    comparator_work: int
    arithmetic_pass: bool


@dataclass(frozen=True)
class GroupEventCertificate:
    plan_digest: str
    panel_digest: str
    family_tests: int
    per_test_level: F
    evidence_checked: bool
    iid_group_design_checked: bool
    bounds: tuple[GroupEventBound,...]
    admitted_policies: tuple[str,...]
    execution_permitted: bool=False


def assess_group_events(plan,trials,*,check_iid_design=None,check_evidence=None):
    """Exact CP for any unsafe/miss on each eligible whole owner panel.

    Eligibility A_g: at least one accepted case. Failure within A_g: any unsafe.
    Eligibility O_g: at least one verified attainable case (frozen comparator).
    Failure within O_g: any missed *verified* opportunity. A comparator refusal
    or incomplete certificate is censored, not proven impossible. No assertion
    about missed UNVERIFIED opportunities; censored groups remain visible.
    Under iid groups and fixed policy, conditional on realized eligible count,
    eligible group-event failure count is Bin(n_eligible, p_group_conditional).
    Coverage/opportunity-presence and paired all-in cost from group means retain
    separate Hoeffding constraints. No reusing query-fraction risk claims.

    External checks receive a distinct plan digest binding this exact target.
    iid_group_design attests prospective freeze, iid whole panel sampling from
    the declared target including panel size/composition and FIT separation.
    Evidence callback must independently replay every row, not authenticate
    itself. Conditional statistical admission is not execution permission.
    """
    base=assess_mean(plan,trials)  # shape, complete inventory, work caps, exact panel digest
    pd=_digest(['any_accepted_group_unsafe__any_verified_opportunity_group_missed/v1',base.plan_digest])
    m=base.simultaneous_tests
    level=plan.delta/m
    checked=check_evidence is not None
    if checked:
        checked=all([check_evidence(pd,t) is True for t in trials])
    design=check_iid_design is not None and check_iid_design(pd) is True
    table={(t.policy,t.group,t.key):t for t in trials}
    panel=defaultdict(list)
    for c in plan.cases: panel[c.group].append(c.key)
    result=[]
    for b in base.bounds:
        p=b.policy
        counts=[0]*6
        for g,keys in panel.items():
            a=e=o=miss=cens=False
            for k in keys:
                t,ref=table[p,g,k],table[plan.comparator,g,k]
                a|=t.status in ('qualified','unsafe')
                e|=t.status=='unsafe'
                o|=ref.status=='qualified'
                miss|=ref.status=='qualified' and t.status!='qualified'
                cens|=ref.status not in ('qualified','exhaustive_no')
            counts=[x+int(y) for x,y in zip(counts,(a,e,o,miss,cens,cens and not o))]
        a,e,o,miss,cens,co=counts
        ue,um=upper_cp(a,e,level),upper_cp(o,miss,level)
        passed=(e==0 and a>0 and o>0 and ue<=plan.max_unsafe and um<=plan.max_miss
                and b.lower_coverage>=plan.min_coverage
                and b.lower_verified_opportunity>=plan.min_verified_opportunity
                and b.upper_cost_difference<=-plan.min_saving)
        result.append(GroupEventBound(p,base.groups,*counts,ue,um,b.lower_coverage,
            b.lower_verified_opportunity,b.upper_cost_difference,b.accepted,b.abstained,
            b.total_work,b.comparator_work,passed))
    admitted=tuple(r.policy for r in result if r.arithmetic_pass and checked and design)
    return GroupEventCertificate(pd,base.panel_digest,m,level,checked,design,tuple(result),admitted)


def verify_group_events(certificate,plan,trials,**kwargs):
    return type(certificate) is GroupEventCertificate and certificate==assess_group_events(plan,trials,**kwargs)
