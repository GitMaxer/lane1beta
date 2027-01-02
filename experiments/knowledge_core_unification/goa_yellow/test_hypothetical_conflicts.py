"""Actual HKB finite minimal incompatible proposal diagnostics."""
from dataclasses import replace
import os
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal,HypotheticalBudget,minimal_hypothetical_completion
from .regular_recursive import certified_regular_read
from .hypothetical_conflicts import minimal_hypothetical_conflicts,verify_hypothetical_conflicts
from .benchmark_hypothetical_conflict_oracle import strict_conflict,brute_minimal_conflicts
@pytest.fixture(scope='module')
def hc():
    path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('requires pinned actual HKB')
    h=load_core(path);return h,bind_hkb_read(h.read)

def solve(b,w,q,laws,ps,*,target='x5',mode='symbolic',cap=1000000,hb=HypotheticalBudget(),declared=True):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    return minimal_hypothetical_conflicts(b,w,p,q,laws,target=target,proposals=ps,declared_universe=declared,total_work_units=cap,budget=FULL,hypothetical_budget=hb,method=mode),p

def family(r):return {frozenset(x.proposal_ids) for x in r.incompatible}

def three(b,w,q,laws,ps,target='x5'):
    ex=brute_minimal_conflicts(w,q,laws,ps);ans=[]
    for mode in ('symbolic','exhaustive','branch','projected','structural_branch'):
        r,p=solve(b,w,q,laws,ps,mode=mode,target=target)
        assert r.complete,(mode,r.status,r.reason)
        assert family(r)==ex,(mode,family(r),ex)
        v=verify_hypothetical_conflicts(b,w,p,q,laws,r,target=target,proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method='exhaustive')
        assert v.ok,v.reason
        ans.append(r)
    assert all(x.incompatible==ans[0].incompatible for x in ans)
    return ans[0]

def test_touched_pair_and_target_absence_separate(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1),(1,0)],direction='right',seed=False,guarded=True)
    ps=(Proposal('yes','x0','g','yes'),Proposal('no','x0','g','no'),Proposal('seed','x1','reach','x5'),Proposal('duplicate-yes','x0','g','yes'))
    r=three(b,w,q,laws,ps)
    assert r.current_goal_status=='unknown'
    assert family(r)=={frozenset(('yes','no')),frozenset(('duplicate-yes','no'))}
    assert all(x.witness.kind=='proposal_touched_functional_slot' and not x.witness.path for x in r.incompatible)
    # A target plan valid under yes+seed must not prune a future superset
    # adding the no proposal in this *conflict-only* family.
    comp,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    h=minimal_hypothetical_completion(b,w,comp,q,laws,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL)
    assert h.complete and h.plans
    assert not r.global_unsat_claim and not r.hkb_support_qualified

def test_observed_value_conflict_and_current_target_present(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1)],direction='right',seed=False,guarded=True,guards=((0,'yes'),),extra=(('x0','reach','x5','actual-target'),))
    ps=(Proposal('no','x0','g','no'),Proposal('same-yes','x0','g','yes'))
    r=three(b,w,q,laws,ps)
    assert r.current_goal_status=='observed' and family(r)=={frozenset(('no',))}
    val=r.incompatible[0].witness.values
    assert any(x.object=='yes' and x.actual_receipts and not x.selected_proposal_ids for x in val)
    assert any(x.object=='no' and not x.actual_receipts and x.selected_proposal_ids==('no',) for x in val)

def test_reachable_preexisting_actual_conflict_empty_mask(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(0,'no')))
    r=three(b,w,q,laws,(Proposal('unrelated','x2','edge','x3'),))
    assert r.status=='preexisting_current_conflict' and r.current_goal_status=='conflict_refused' and family(r)=={frozenset()}
    z=r.incompatible[0].witness;assert z.kind=='reachable_functional_guard' and not z.triggering_proposal_ids and len(z.values)==2
    assert all(v.actual_receipts and not v.selected_proposal_ids for v in z.values)

def test_new_reachable_conflict_ordered_witness_and_actual_reveal(hc):
    c,b=hc
    w,q,laws=fixture(c,6,[],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes'),(2,'yes'),(2,'no')))
    ps=(Proposal('first','x0','edge','x1'),Proposal('second','x1','edge','x2'),Proposal('touch-same','x2','g','yes'))
    r=three(b,w,q,laws,ps)
    assert family(r)=={frozenset(('first','second')),frozenset(('touch-same',))}
    reach=next(x for x in r.incompatible if len(x.proposal_ids)==2)
    assert reach.witness.kind=='reachable_functional_guard' and reach.witness.subject=='x2'
    assert {h.proposal_id for st in reach.witness.path for h in st.hops if h.proposal_id}=={'first','second'}
    assert all(v.actual_receipts for v in reach.witness.values)
    touch=next(x for x in r.incompatible if len(x.proposal_ids)==1)
    assert touch.witness.kind=='proposal_touched_functional_slot' and touch.witness.triggering_proposal_ids==('touch-same',)
    # Actual detached external fixture observations: reachable conflict is
    # current actual query refusal; touched-only unreachable conflict
    # is local actual ambiguity, query may remain unknown/complete.
    for z in r.incompatible:
        chosen=[p for p in ps if p.id in z.proposal_ids]
        new=w.revise(add=tuple(c.Fact('external-'+p.id,S,p.subject,p.predicate,p.object,'fixture-external-source') for p in chosen))
        np,_=caller_catalog_pin(b,new,laws,owner=OWNER,context=S)
        actual=certified_regular_read(b,new,np,q,laws,total_work_units=1000000,budget=FULL)
        if z.witness.kind=='reachable_functional_guard':assert not actual.complete and actual.status=='refused'
        else:assert len({x.obj for x in new.lookup(S,z.witness.subject,z.witness.predicate)})>1 and actual.complete

def test_tamper_no_conflict_and_exact_caps(hc):
    c,b=hc;w,q,laws=fixture(c,6,[],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes'),(2,'yes'),(2,'no')))
    ps=(Proposal('first','x0','edge','x1'),Proposal('second','x1','edge','x2'),Proposal('touch','x2','g','yes'))
    r,p=solve(b,w,q,laws,ps)
    def v(z):return verify_hypothetical_conflicts(b,w,p,q,laws,z,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL)
    assert v(r).ok
    assert not v(replace(r,incompatible=r.incompatible[:-1])).ok
    xs=list(r.incompatible);i=next(i for i,x in enumerate(xs) if x.witness.path)
    xs[i]=replace(xs[i],witness=replace(xs[i].witness,path=xs[i].witness.path[:-1]));assert not v(replace(r,incompatible=tuple(xs))).ok
    for cap in (0,1,16,r.work//2,r.work-1):
        a,_=solve(b,w,q,laws,ps,cap=cap)
        assert not a.complete and not a.incompatible and a.work<=cap
    assert solve(b,w,q,laws,ps,cap=r.work)[0].complete
    none=three(b,w,q,laws,(ps[0],));assert none.status=='no_incompatible_subset_in_declared_universe' and none.current_goal_status=='unknown'
    stale=tuple(replace(l,fit_versions=((S,'bad'),)) for l in laws)
    bad,_=solve(b,w,q,stale,ps);assert not bad.complete and not bad.incompatible
    bad,_=solve(b,w,q,laws,ps,declared=False);assert not bad.complete
    self_,_=solve(b,w,q,laws,ps+(Proposal('self','x0','reach','x5'),));assert not self_.complete
    for malformed in (ps+(ps[0],),ps+(Proposal('unknown','new-entity','edge','x1'),),ps+(Proposal('bad-type','x0','edge','yes'),)):
        z,_=solve(b,w,q,laws,malformed)
        assert not z.complete and not z.incompatible
    # 16x16 pair masks, exact output cap below true complete family.
    w,q,laws=fixture(c,6,[],direction='right',seed=False,guarded=True)
    ps=tuple(Proposal(f'{v}{i}','x0','g',v) for v in ('yes','no') for i in range(16))
    a,_=solve(b,w,q,laws,ps,hb=HypotheticalBudget(max_plans=32))
    assert not a.complete and not a.incompatible

def test_projected_ambiguous_path_and_pair_dominance(hc):
    c,b=hc
    # Guard yes enables root edge to a preexisting actual conflicting guard.
    # This singleton conflicts through *actual ambiguity* and dominates the
    # otherwise local pair yes/no at the root.
    w,q,laws=fixture(c,6,[(0,1)],direction='right',seed=False,guarded=True,guards=((1,'yes'),(1,'no')))
    ps=(Proposal('yes','x0','g','yes'),Proposal('no','x0','g','no'))
    r=three(b,w,q,laws,ps)
    assert family(r)=={frozenset({'yes'})}
    assert r.incompatible[0].witness.kind=='reachable_functional_guard'

def test_fresh_random_typed_projected_oracle(hc):
    from .benchmark_hypothetical_conflicts import small
    c,b=hc
    for i in range(25):
        w,q,laws,target,ps=small(c,4980131+i*313,8)
        r=three(b,w,q,laws,ps,target=target)
        assert r.complete
