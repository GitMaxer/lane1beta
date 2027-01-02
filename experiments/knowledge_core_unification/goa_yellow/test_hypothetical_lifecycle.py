"""Actual externally revised HKB finite hypothetical plan lifecycle."""
from dataclasses import replace
import os
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal,minimal_hypothetical_completion
from .hypothetical_lifecycle import track_hypothetical_lifecycle,verify_hypothetical_lifecycle

@pytest.fixture(scope='module')
def hc():
    path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('requires pinned actual HKB')
    h=load_core(path);return h,bind_hkb_read(h.read)

def make(c,fit=False):
    w,q,laws=fixture(c,6,[(0,1),(1,0)],direction='right',seed=False,guarded=True)
    if fit:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    ps=(Proposal('guardYES','x0','g','yes'),Proposal('guardNO','x0','g','no'),
        Proposal('local','x1','reach','x5'),Proposal('duplicate-local','x1','reach','x5'),
        Proposal('path','x0','edge','x2'),Proposal('distal','x2','reach','x5'),
        Proposal('irrelevant','x3','edge','x4'))
    return w,q,laws,ps

def pin(b,w,laws):return caller_catalog_pin(b,w,laws,owner=OWNER,context=S)[0]

def old_result(b,w,q,laws,ps):
    p=pin(b,w,laws)
    r=minimal_hypothetical_completion(b,w,p,q,laws,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL)
    assert r.complete;return p,r

def lifecycle(b,old,new,q,laws,ps,prior,op,*,reissue=True,new_laws=None,mode='grouped',cap=1000000,override=None):
    if new_laws is None:new_laws=laws
    np=pin(b,new,new_laws)
    kw=dict(reissued_proposals=ps if override is None else override,declared_universe=True,method='symbolic') if reissue else {}
    r=track_hypothetical_lifecycle(b,old,op,laws,prior,new,np,new_laws,q,target='x5',proposals=ps,total_work_units=cap,budget=FULL,census_mode=mode,**kw)
    assert r.work<=cap
    if r.census_complete:
        v=verify_hypothetical_lifecycle(b,old,op,laws,prior,new,np,new_laws,q,r,target='x5',proposals=ps,total_work_units=1000000,budget=FULL,**kw)
        assert v.ok,(r.status,v.reason)
    else:assert not r.proposal_observations and not r.prior_plan_realizations and r.current_actual_proof is None and r.remaining_completion is None
    return r,np

def by_id(r):return {x.proposal.id:x for x in r.proposal_observations}
def families(r):return {frozenset(x.proposal_ids) for x in r.remaining_completion.plans} if r.remaining_completion else set()

def test_partial_reveal_and_same_universe_reissue(hc):
    c,b=hc;w,q,laws,ps=make(c);op,prior=old_result(b,w,q,laws,ps)
    assert {frozenset(x.proposal_ids) for x in prior.plans}=={frozenset(('guardYES','local')),frozenset(('guardYES','duplicate-local')),frozenset(('guardYES','path','distal'))}
    new=w.revise(add=(c.Fact('actual-guard',S,'x0','g','yes','external-actual-guard'),c.Fact('actual-path',S,'x0','edge','x2','external-path')))
    r,np=lifecycle(b,w,new,q,laws,ps,prior,op)
    assert r.complete and r.prior_receipt_current_rejected and r.current_goal_status=='unknown'
    obs=by_id(r)
    assert obs['guardYES'].status=='observed' and obs['guardNO'].status=='contradicted_functional'
    assert obs['path'].status=='observed' and obs['local'].status=='absent'
    assert obs['guardYES'].matching_receipts[0].source=='external-actual-guard'
    assert obs['guardYES'].proposal.id!='external-actual-guard'
    assert families(r)=={frozenset(('local',)),frozenset(('duplicate-local',)),frozenset(('distal',))}
    assert all(x.status=='partially_observed' for x in r.prior_plan_realizations)
    # A finite universe is optional, never carried implicitly.
    no,_=lifecycle(b,w,new,q,laws,ps,prior,op,reissue=False)
    assert no.complete and not no.reissue_requested and no.remaining_completion is None
    wrong,_=lifecycle(b,w,new,q,laws,ps,prior,op,override=ps[:-1])
    assert wrong.status=='reissue_refused' and wrong.census_complete and wrong.current_goal_complete and not wrong.remaining_completion

def test_out_of_universe_target_and_realization_not_proof(hc):
    c,b=hc;w,q,laws,ps=make(c);op,prior=old_result(b,w,q,laws,ps)
    new=w.revise(add=(c.Fact('out-of-universe',S,'x0','reach','x5','actual-outside-hypothesis'),))
    r,np=lifecycle(b,w,new,q,laws,ps,prior,op)
    assert r.complete and r.current_goal_status=='observed'
    assert r.remaining_status=='current_goal_present_no_hypotheses_needed' and r.remaining_completion is None
    assert all(x.status=='none_observed' for x in r.prior_plan_realizations)
    # Actual external reveal of one old plan; duplicate caller proposal IDs
    # refer to the same actual source receipt, never independent sources.
    new2=w.revise(add=(c.Fact('actual-guard',S,'x0','g','yes','external-guard'),
                       c.Fact('actual-local',S,'x1','reach','x5','external-observed-local')))
    r2,_=lifecycle(b,w,new2,q,laws,ps,prior,op)
    assert r2.complete and r2.current_goal_status=='conditional'
    assert by_id(r2)['local'].matching_receipts==by_id(r2)['duplicate-local'].matching_receipts
    assert sum(x.status=='all_observed_not_proof' for x in r2.prior_plan_realizations)==2
    assert not r2.hkb_support_qualified and not r2.empirical_law_authority

def test_stale_fit_and_explicit_external_caller_requalification(hc):
    c,b=hc;w,q,laws,ps=make(c,fit=True);op,prior=old_result(b,w,q,laws,ps)
    new=w.revise(add=(c.Fact('actual-guard',S,'x0','g','yes','external-guard'),
                      c.Fact('actual-local',S,'x1','reach','x5','external-local')))
    refused,_=lifecycle(b,w,new,q,laws,ps,prior,op)
    assert refused.status=='current_goal_refused' and refused.census_complete and refused.current_goal_status=='stale_fit_refused'
    assert refused.current_actual_proof is None and refused.remaining_completion is None and not refused.complete
    assert by_id(refused)['local'].status=='observed'
    # Fixture caller externally supplies new current declarations. GOA itself
    # never re-pins or claims empirical author-issuer authority.
    requalified=tuple(replace(l,fit_versions=((S,new.scope_versions[S]),)) for l in laws)
    now,_=lifecycle(b,w,new,q,laws,ps,prior,op,new_laws=requalified)
    assert now.complete and now.catalog_changed and now.current_goal_status=='conditional' and not now.empirical_law_authority
    assert now.remaining_status=='current_goal_present_no_hypotheses_needed'

def test_conflicting_functional_and_stale_typed_proposal(hc):
    c,b=hc;w,q,laws,ps=make(c);op,prior=old_result(b,w,q,laws,ps)
    new=w.revise(add=(c.Fact('actual-yes',S,'x0','g','yes','external1'),c.Fact('actual-no',S,'x0','g','no','external2')))
    r,_=lifecycle(b,w,new,q,laws,ps,prior,op)
    assert r.status=='current_goal_refused' and r.census_complete and r.current_goal_status=='conflict_refused'
    assert by_id(r)['guardYES'].status==by_id(r)['guardNO'].status=='ambiguous_functional'
    assert not r.current_goal_complete and r.current_actual_proof is None
    assert all(z.status=='blocked_observations' for z in r.prior_plan_realizations)
    # External detached new typed Map removed a disconnected proposal entity
    # (not an authenticated Map.revise lineage). Current goal remains unknown.
    entities={k:v for k,v in w.entities.items() if k!='x4'}
    changed=c.Map(entities,w.roles,w.facts)
    rr,_=lifecycle(b,w,changed,q,laws,ps,prior,op)
    assert rr.status=='reissue_refused' and rr.census_complete and rr.current_goal_complete
    assert by_id(rr)['irrelevant'].status=='stale_type' and rr.remaining_completion is None

def test_observed_set_valued_other_not_negative_and_forgery_budget(hc):
    c,b=hc;w,q,laws,ps=make(c);op,prior=old_result(b,w,q,laws,ps)
    new=w.revise(add=(c.Fact('other-value',S,'x1','reach','x3','external-source'),))
    r,np=lifecycle(b,w,new,q,laws,ps,prior,op)
    assert r.complete and by_id(r)['local'].status=='absent' and by_id(r)['local'].actual_values[0].object=='x3'
    other,_=lifecycle(b,w,new,q,laws,ps,prior,op,mode='per_proposal')
    assert r.proposal_observations==other.proposal_observations and r.prior_plan_realizations==other.prior_plan_realizations
    assert r.actual_slot_lookups<other.actual_slot_lookups and r.work<other.work
    bad=replace(prior,plans=prior.plans[:-1]);fail,_=lifecycle(b,w,new,q,laws,ps,bad,op)
    assert fail.status=='refused' and not fail.census_complete
    qrows=list(r.proposal_observations);qrows[0]=replace(qrows[0],status='observed')
    fake=replace(r,proposal_observations=tuple(qrows))
    v=verify_hypothetical_lifecycle(b,w,op,laws,prior,new,np,laws,q,fake,target='x5',proposals=ps,reissued_proposals=ps,declared_universe=True,method='symbolic',total_work_units=1000000,budget=FULL)
    assert not v.ok
    for cap in (0,1,16,r.work//2,r.work-1):
        a,_=lifecycle(b,w,new,q,laws,ps,prior,op,cap=cap)
        assert not a.complete and not a.census_complete and not a.proposal_observations and a.remaining_completion is None
    assert lifecycle(b,w,new,q,laws,ps,prior,op,cap=r.work)[0].complete
    restored=new.revise(retract=('other-value',))
    aba,_=lifecycle(b,w,restored,q,laws,ps,prior,op)
    assert aba.status=='unchanged_snapshot' and not aba.complete

def test_outside_universe_path_exposes_new_hypothetical_dependency(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1),(1,0)],direction='right',seed=False)
    ps=(Proposal('local-seed','x1','reach','x5'),Proposal('previously-unreachable-seed','x3','reach','x5'))
    op,prior=old_result(b,w,q,laws,ps)
    assert {frozenset(x.proposal_ids) for x in prior.plans}=={frozenset({'local-seed'})}
    # New actual edge was not in the explicitly supplied finite universe.
    new=w.revise(add=(c.Fact('external-new-path',S,'x0','edge','x3','external-current-route'),))
    r,np=lifecycle(b,w,new,q,laws,ps,prior,op)
    assert r.complete and r.current_goal_status=='unknown'
    assert families(r)=={frozenset({'local-seed'}),frozenset({'previously-unreachable-seed'})}
    assert by_id(r)['previously-unreachable-seed'].status=='absent'
    assert all(x.status=='none_observed' for x in r.prior_plan_realizations)

def test_all_prior_proposals_observed_but_actual_support_retracted(hc):
    c,b=hc;w,q,laws,ps=make(c);op,prior=old_result(b,w,q,laws,ps)
    f,=w.lookup(S,'x0','edge')
    # Both logical proposals of the old local plan become actual, but its
    # previously actual path edge is independently retracted.
    new=w.revise(retract=(f.key,),add=(c.Fact('actual-guard',S,'x0','g','yes','external-guard'),
                                     c.Fact('actual-local',S,'x1','reach','x5','external-local')))
    r,_=lifecycle(b,w,new,q,laws,ps,prior,op)
    assert r.complete and r.current_goal_complete and r.current_goal_status=='unknown'
    realized=[p for p in r.prior_plan_realizations if p.status=='all_observed_not_proof']
    assert len(realized)==2 and all('guardYES' in p.proposal_ids for p in realized)
    assert r.remaining_completion is not None and r.remaining_complete
    assert {frozenset(p.proposal_ids) for p in r.remaining_completion.plans}=={frozenset({'path','distal'})}
