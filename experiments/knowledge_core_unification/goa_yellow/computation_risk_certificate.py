"""Detached exact-arithmetic, group-weighted risk/coverage admission diagnostic.

External panel design and row replay are indispensable. This module cannot
establish independence, oracle correctness, live HKB authority or permission.
No native imports; no execution or evidence acquisition.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from math import isqrt
import json


@dataclass(frozen=True)
class Case:
    group: str
    key: str
    cap: int


@dataclass(frozen=True)
class Plan:
    # IDs must bind exact frozen executable/policy, objective and sampling plan
    # according to the external evaluator; names alone are not authentication.
    design_id: str
    objective_id: str
    comparator: str
    policies: tuple[str, ...]
    cases: tuple[Case, ...]
    delta: F
    max_unsafe: F
    max_miss: F
    min_coverage: F
    min_verified_opportunity: F
    min_saving: F


@dataclass(frozen=True)
class Trial:
    policy: str
    group: str
    key: str
    # qualified and unsafe are *accepted*. Exhaustive_no is a certified
    # absence of opportunity, not a budget timeout or an ordinary refusal.
    status: str
    work: tuple[int, ...]  # externally replayed (setup, features, action, replay...)
    receipt: str


@dataclass(frozen=True)
class PolicyBound:
    policy: str
    trials: int
    groups: int
    accepted: int
    unsafe: int
    verified_opportunities: int
    missed_verified: int
    censored_opportunities: int
    abstained: int
    total_work: int
    comparator_work: int
    # upper limits on E[unsafe-alpha*accepted], E[miss-beta*opportunity]
    # (worst-case censoring), and E[normalized paired cost difference].
    upper_unsafe_constraint: F
    upper_miss_constraint: F
    lower_coverage: F
    lower_verified_opportunity: F
    upper_cost_difference: F
    arithmetic_pass: bool


@dataclass(frozen=True)
class Certificate:
    plan_digest: str
    panel_digest: str
    groups: int
    simultaneous_tests: int
    radius: F
    evidence_checked: bool
    design_checked: bool
    bounds: tuple[PolicyBound, ...]
    admitted_policies: tuple[str, ...]
    # Admission is a conditional statistical diagnostic, never permission.
    execution_permitted: bool = False


def _text(x):
    return type(x) is str and bool(x)


def _receipt(x):
    return type(x) is str and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


def _digest(obj):
    return sha256(json.dumps(obj, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def plan_digest(plan):
    return _digest([plan.design_id, plan.objective_id, plan.comparator, plan.policies,
                    [(c.group,c.key,c.cap) for c in plan.cases],
                    *[(x.numerator,x.denominator) for x in
                      (plan.delta,plan.max_unsafe,plan.max_miss,plan.min_coverage,
                       plan.min_verified_opportunity,plan.min_saving)]])


def _radius(n, m, delta):
    """Conservative rational sqrt(log(m/delta)/(2*n)), rounded UP.
    k = ceil(log2(m/delta)); ln(2)<7/10, so ln(m/delta)<=7*k/10.
    Integer square-root rounding avoids relying on floating-point behavior.
    """
    k = 0
    while (1 << k)*delta < m:
        k += 1
    scale = 10**6
    num, den = 7*k*scale*scale, 20*n
    r = isqrt(num//den)
    if r*r*den < num:
        r += 1
    return F(r, scale)


def assess(plan, trials, *, check_design=None, check_evidence=None):
    """Check complete predeclared paired panel; average each owner's cases first.

    check_design(plan_digest) must independently attest prospective freeze, a
    representative independent group design, FIT separation and target sampling
    scheme. check_evidence(plan_digest, trial) must replay exact current objective,
    status, work, case/policy binding and complete comparator evidence.
    These callbacks are trust boundaries, not claims that Python verifies reality.
    With either absent/failing no policy is admitted (arithmetic is diagnostic).
    """
    if type(plan) is not Plan or not _text(plan.design_id) or not _text(plan.objective_id):
        raise ValueError('invalid plan')
    if not _text(plan.comparator) or type(plan.policies) is not tuple or not plan.policies:
        raise ValueError('invalid policy set')
    if not all(_text(p) for p in plan.policies) or len(set(plan.policies)) != len(plan.policies) or plan.comparator in plan.policies:
        raise ValueError('duplicate/invalid policy')
    thresholds = (plan.delta, plan.max_unsafe, plan.max_miss, plan.min_coverage,
                  plan.min_verified_opportunity, plan.min_saving)
    if not all(type(x) is F for x in thresholds) or not 0 < plan.delta < 1:
        raise ValueError('threshold types/range')
    if not 0 < plan.max_unsafe < 1 or not 0 < plan.max_miss < 1 or not 0 < plan.min_coverage <= 1 or not 0 < plan.min_verified_opportunity <= 1 or not 0 <= plan.min_saving <= 1:
        raise ValueError('nonvacuous risk/coverage required')
    if type(plan.cases) is not tuple or not plan.cases:
        raise ValueError('empty inventory')
    cases = {}
    groups = {}
    for c in plan.cases:
        if type(c) is not Case or not _text(c.group) or not _text(c.key) or type(c.cap) is not int or c.cap <= 0 or (c.group,c.key) in cases:
            raise ValueError('invalid/duplicate case')
        cases[c.group,c.key] = c
        groups.setdefault(c.group,[]).append(c.key)
    if type(trials) is not tuple:
        raise ValueError('freeze trial tuple')
    table = {}
    receipts = set()
    allowed = set(plan.policies) | {plan.comparator}
    statuses = {'qualified','unsafe','unresolved','refused','exhaustive_no'}
    for t in trials:
        if type(t) is not Trial or not all(_text(x) for x in (t.policy,t.group,t.key,t.status)) or t.policy not in allowed or (t.group,t.key) not in cases or t.status not in statuses:
            raise ValueError('foreign/invalid trial')
        k = (t.policy,t.group,t.key)
        if k in table or not _receipt(t.receipt) or t.receipt in receipts:
            raise ValueError('duplicate trial/receipt')
        if type(t.work) is not tuple or not t.work or any(type(w) is not int or w < 0 for w in t.work) or sum(t.work)>cases[t.group,t.key].cap:
            raise ValueError('invalid work/cap')
        table[k]=t
        receipts.add(t.receipt)
    if len(table) != len(cases)*len(allowed):
        raise ValueError('incomplete paired inventory')
    if any(table[plan.comparator,g,k].status=='unsafe' for g,k in cases):
        raise ValueError('unsafe comparator')
    pd = plan_digest(plan)
    panel = _digest([(t.policy,t.group,t.key,t.status,t.work,t.receipt)
                     for _,t in sorted(table.items())])
    evidence_checked = check_evidence is not None
    if evidence_checked:
        # Evaluate every predeclared row; no post-hoc cherry picking.
        evidence_checked = all([check_evidence(pd,t) is True for _,t in sorted(table.items())])
    design_checked = check_design is not None and check_design(pd) is True
    # 5 one-sided conditions per policy. Bonferroni across the full locked grid.
    n,m = len(groups),5*len(plan.policies)
    r = _radius(n,m,plan.delta)
    results = []
    for p in plan.policies:
        owner_means=[]
        counts=[0]*8
        for g,keys in groups.items():
            accum=[F(0)]*5
            for k in keys:
                t,b=table[p,g,k],table[plan.comparator,g,k]
                a=int(t.status in ('qualified','unsafe'))
                bad=int(t.status=='unsafe')
                opp=int(b.status=='qualified')
                missed=int(opp and t.status!='qualified')
                cens=int(b.status not in ('qualified','exhaustive_no'))
                # Worst completion of censored comparator: unresolved candidate
                # is a missed opportunity iff it was attainable; qualified
                # candidate with uncertain comparator contributes at most zero.
                pessimistic_miss = F(missed)-plan.max_miss*opp
                if cens and t.status!='qualified':
                    pessimistic_miss += 1-plan.max_miss
                tw,bw=sum(t.work),sum(b.work)
                vals=(F(bad)-plan.max_unsafe*a,pessimistic_miss,F(a),F(opp),
                      F(tw-bw,cases[g,k].cap))
                accum=[x+y for x,y in zip(accum,vals)]
                counts=[x+y for x,y in zip(counts,(a,bad,opp,missed,cens,1-a,tw,bw))]
            owner_means.append(tuple(x/len(keys) for x in accum))
        mean=[sum(v,F(0))/n for v in zip(*owner_means)]
        # ranges of first four statistics length 1; paired normalized cost
        # difference is [-1,1], therefore width 2. Clamp only physical extrema.
        u_bad=min(1-plan.max_unsafe,mean[0]+r)
        u_miss=min(1-plan.max_miss,mean[1]+r)
        l_cov=max(F(0),mean[2]-r)
        l_opp=max(F(0),mean[3]-r)
        u_cost=min(F(1),mean[4]+2*r)
        passed=(counts[1]==0 and u_bad<=0 and u_miss<=0 and l_cov>=plan.min_coverage
                and l_opp>=plan.min_verified_opportunity and u_cost<=-plan.min_saving)
        results.append(PolicyBound(p,len(cases),n,*counts,u_bad,u_miss,l_cov,l_opp,u_cost,passed))
    admitted=tuple(r.policy for r in results if r.arithmetic_pass and evidence_checked and design_checked)
    return Certificate(pd,panel,n,m,r, evidence_checked, design_checked,tuple(results),admitted)


def verify(certificate, plan, trials, *, check_design=None, check_evidence=None):
    """Recompute all arithmetic and rerun external checks; no signature claim."""
    return type(certificate) is Certificate and certificate == assess(
        plan,trials,check_design=check_design,check_evidence=check_evidence)
