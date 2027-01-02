"""Actual HKB finite hypothetical completion — independent exhaustive oracle."""
import os
from collections import defaultdict,deque
from itertools import combinations
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal,minimal_hypothetical_completion,verify_hypothetical_completion,HypotheticalBudget
from .regular_recursive import certified_regular_read

from .benchmark_hypothetical_oracle import literal_oracle,exhaustive_oracle

def named(c,guarded=False,conflict=False):
    w,q,laws=fixture(c,6,[(0,1),(1,0)],direction='right',seed=False,guarded=guarded,guards=((0,'no'),) if conflict else ())
    ps=(Proposal('local-seed','x1','reach','x5'),Proposal('new-edge','x0','edge','x2'),
        Proposal('remote-seed','x2','reach','x5'),Proposal('duplicate-local','x1','reach','x5'),
        Proposal('redundant-edge','x0','edge','x1'),Proposal('irrelevant','x3','edge','x4'))
    if guarded:ps+=(Proposal('guard-yes','x0','g','yes'),Proposal('guard-no','x0','g','no'))
    return w,q,laws,ps

@pytest.fixture(scope='module')
def hc():
    path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('requires pinned actual HKB')
    h=load_core(path);return h,bind_hkb_read(h.read)

def solve(b,w,q,laws,ps,*,method='symbolic',cap=1000000,declared=True,hb=HypotheticalBudget()):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    return minimal_hypothetical_completion(b,w,p,q,laws,target='x5',proposals=ps,total_work_units=cap,budget=FULL,declared_universe=declared,method=method,hypothetical_budget=hb),p

def test_minimal_alternatives_and_actual_reveal(hc):
    c,b=hc;w,q,laws,ps=named(c);expected=exhaustive_oracle(w,q,laws,'x5',ps)
    assert expected=={frozenset(['local-seed']),frozenset(['duplicate-local']),frozenset(['new-edge','remote-seed'])}
    r,p=solve(b,w,q,laws,ps);assert r.complete and {frozenset(x.proposal_ids) for x in r.plans}==expected
    e,_=solve(b,w,q,laws,ps,method='exhaustive');assert e.complete and e.plans==r.plans
    assert verify_hypothetical_completion(b,w,p,q,laws,r,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method='exhaustive').ok
    for plan in r.plans:
        assert not plan.hkb_support_qualified and not plan.write_permitted and not plan.execution_permitted
        # External synthetic true observation in detached test fixture only.
        chosen=[x for x in ps if x.id in plan.proposal_ids]
        actual=w.revise(add=tuple(c.Fact('external-fact-'+x.id,S,x.subject,x.predicate,x.object,'external-source-'+x.id) for x in chosen))
        np,_=caller_catalog_pin(b,actual,laws,owner=OWNER,context=S)
        rr=certified_regular_read(b,actual,np,q,laws,total_work_units=1000000,budget=FULL)
        assert rr.complete and any(x.object=='x5' and x.status=='conditional_law' for x in rr.result.values)

def test_conflicting_guard_and_ungrounded_cycle(hc):
    c,b=hc
    for conflict in (False,True):
        w,q,laws,ps=named(c,guarded=True,conflict=conflict)
        a,_=solve(b,w,q,laws,ps);e,_=solve(b,w,q,laws,ps,method='exhaustive')
        assert a.complete and e.complete and {frozenset(x.proposal_ids) for x in a.plans}==exhaustive_oracle(w,q,laws,'x5',ps)
        if conflict:assert not a.plans and a.rejected_conflict_masks
        else:assert a.plans and all('guard-yes' in x.proposal_ids and 'guard-no' not in x.proposal_ids for x in a.plans)
    w,q,laws,ps=named(c)
    no,_=solve(b,w,q,laws,(ps[1],ps[4],ps[5]))
    assert no.complete and not no.plans and no.status=='no_completion_in_declared_finite_universe'

def test_proposal_validation_self_and_scope_fit(hc):
    c,b=hc;w,q,laws,ps=named(c)
    for invalid in (ps+(Proposal('self','x0','reach','x5'),),
                    ps+(Proposal('unknown','new-entity','edge','x1'),),
                    ps+(Proposal('wrong-type','x0','edge','yes'),),ps+(ps[0],)):
        x,_=solve(b,w,q,laws,invalid);assert not x.complete and not x.plans
    no,_=solve(b,w,q,laws,ps,declared=False);assert no.status=='refused' and not no.complete
    fixed=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    r,_=solve(b,w,q,fixed,ps);assert r.complete and r.plans and all(x.requires_fit_revalidation for x in r.plans)
    chosen=[x for x in ps if x.id in r.plans[0].proposal_ids]
    newer=w.revise(add=tuple(c.Fact('external-'+x.id,S,x.subject,x.predicate,x.object,'external-source') for x in chosen))
    np,_=caller_catalog_pin(b,newer,fixed,owner=OWNER,context=S)
    actual=certified_regular_read(b,newer,np,q,fixed,total_work_units=1000000,budget=FULL)
    assert not actual.complete and actual.status=='refused' # no auto-repin

def test_tampering_and_cap(hc):
    c,b=hc;w,q,laws,ps=named(c);r,p=solve(b,w,q,laws,ps)
    def v(result):
        return verify_hypothetical_completion(b,w,p,q,laws,result,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL)
    assert v(r).ok
    assert not v(replace(r,plans=r.plans[:-1])).ok
    plans=list(r.plans);plans[0]=replace(plans[0],proposal_ids=('nonexistent',));assert not v(replace(r,plans=tuple(plans))).ok
    # Mutate an ordered witness proposal tag with actual receipt absent.
    plans=list(r.plans);steps=list(plans[0].witness);last=steps[-1]
    steps[-1]=replace(last,observed_seed=replace(last.observed_seed,proposal_id='wrong'))
    plans[0]=replace(plans[0],witness=tuple(steps));assert not v(replace(r,plans=tuple(plans))).ok
    for cap in (0,1,16,r.work//2,r.work-1):
        a,_=solve(b,w,q,laws,ps,cap=cap)
        assert not a.complete and not a.plans and a.work<=cap
    assert solve(b,w,q,laws,ps,cap=r.work)[0].complete
    for hb in (HypotheticalBudget(max_symbolic_states=0),HypotheticalBudget(max_masks_per_bucket=1),HypotheticalBudget(max_plans=1)):
        a,_=solve(b,w,q,laws,ps,hb=hb)
        assert not a.complete and not a.plans

def test_conflicting_full_upper_preserves_valid_subsets(hc):
    c,b=hc;w,q,laws,ps=named(c,guarded=True)
    s,_=solve(b,w,q,laws,ps);e,_=solve(b,w,q,laws,ps,method='branch')
    assert s.complete and e.complete and s.plans==e.plans
    assert {frozenset(x.proposal_ids) for x in e.plans}==exhaustive_oracle(w,q,laws,'x5',ps)
    assert 'guard-no' not in {i for p in e.plans for i in p.proposal_ids}
    for plan in e.plans:
        used=set()
        for step in plan.witness:
            for h in (*step.hops,step.guard,step.observed_seed):
                if h is None:continue
                if h.proposal_id is not None:
                    assert not h.actual_receipts;used.add(h.proposal_id)
                else:
                    assert h.actual_receipts and all(r.version==w.version and r.scope_version==w.scope_versions[S] for r in h.actual_receipts)
        assert used==set(plan.proposal_ids)

def test_new_reachable_actual_conflict_rejects_only_incompatible_route(hc):
    c,b=hc
    w,q,laws=fixture(c,6,[],direction='right',seed=False,guarded=True,
        guards=((0,'yes'),(2,'yes'),(2,'no')),
        extra=(('x2','reach','x5','actual-bad-route-base'),('x1','reach','x5','actual-good-route-base')))
    ps=(Proposal('bad-route','x0','edge','x2'),Proposal('good-route','x0','edge','x1'))
    for mode in ('symbolic','exhaustive','branch'):
        r,_=solve(b,w,q,laws,ps,method=mode)
        assert r.complete and {frozenset(x.proposal_ids) for x in r.plans}=={frozenset({'good-route'})}
        assert r.rejected_conflict_masks

def test_independent_random_three_methods(hc):
    from .benchmark_regular_hypothetical import small
    c,b=hc
    for seed in range(71100,71130):
        w,q,laws,target,ps=small(c,seed,7)
        expected=exhaustive_oracle(w,q,laws,target,ps)
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        for mode in ('symbolic','exhaustive','branch'):
            r=minimal_hypothetical_completion(b,w,pin,q,laws,target=target,proposals=ps,total_work_units=1000000,budget=FULL,declared_universe=True,method=mode)
            assert r.complete and {frozenset(x.proposal_ids) for x in r.plans}==expected

def test_exponential_minimal_family_caps_fail_closed(hc):
    c,b=hc;stages=12;n=stages+3;target=f'x{n-1}'
    w,q,laws=fixture(c,n,[],direction='right',seed=False,extra=((f'x{stages}','reach',target,'actual-terminal'),))
    ps=tuple(Proposal(f'{i}-{j}',f'x{i}','edge',f'x{i+1}') for i in range(stages) for j in ('a','b'))
    # Exactly 2^12 inclusion-minimal proposal masks; no family may be
    # advertised when the output/antichain cap cannot represent all 4096.
    pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    for mode in ('symbolic','exhaustive','branch'):
        r=minimal_hypothetical_completion(b,w,pin,q,laws,target=target,proposals=ps,total_work_units=65536,budget=FULL,declared_universe=True,method=mode)
        assert not r.complete and not r.plans and r.work<=65536
