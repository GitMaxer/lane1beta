"""Actual externally revised HKB recursive why-not followup tests."""
from dataclasses import replace
import os
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_why_not import explain_right_why_not,verify_right_why_not
from .regular_empty_census import read_right_empty_census,verify_right_empty_census
from .regular_why_not_followup import followup_right_why_not,verify_right_why_not_followup
@pytest.fixture(scope='module')
def hc():
    path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('requires pinned actual HKB')
    h=load_core(path);return h,bind_hkb_read(h.read)

def pin(b,w,laws):return caller_catalog_pin(b,w,laws,owner=OWNER,context=S)[0]
def source(b,w,q,laws,*,target='x5',bare=False):
    p=pin(b,w,laws);fn=read_right_empty_census if bare else explain_right_why_not
    r=fn(b,w,p,q,laws,target=target,total_work_units=1000000,budget=FULL)
    assert r.complete,(r.status,r.reason);return p,r

def follow(b,old,new,q,laws,prior,old_pin,*,target='x5',mode='retained_current',cap=1000000,new_laws=None):
    if new_laws is None:new_laws=laws
    p=pin(b,new,new_laws)
    r=followup_right_why_not(b,old,old_pin,laws,prior,new,p,new_laws,q,target=target,total_work_units=cap,budget=FULL,mode=mode)
    assert r.work<=cap
    if r.complete:
        vv=verify_right_why_not_followup(b,old,old_pin,laws,prior,new,p,new_laws,q,r,target=target,total_work_units=1000000,budget=FULL)
        assert vv.ok,(vv.reason,r.reason)
    else:assert not r.previous_questions and not r.newly_exposed_questions and r.current is None
    return r,p

@pytest.mark.parametrize('bare',[False,True])
def test_actual_ground_reveal_removed_questions_not_resolution(hc,bare):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',seed=False)
    p,prior=source(b,w,q,laws,bare=bare);assert prior.questions
    # Genuine external synthetic observation, exact actual new Map.
    row=c.Fact('base',S,'x2','reach','x5','external-ground')
    new=w.revise(add=(row,))
    out,np=follow(b,w,new,q,laws,prior,p)
    assert out.complete and out.goal_before=='unknown' and out.goal_after=='conditional'
    assert out.old_receipt_current_rejected and out.current.questions==()
    assert sum(x.status=='observed_now' for x in out.previous_questions)==1
    assert sum(x.status=='still_empty_not_questioned' for x in out.previous_questions)==len(prior.questions)-1
    z=next(x for x in out.previous_questions if x.status=='observed_now')
    assert z.values[0].object=='x5' and z.values[0].receipts[0].id=='base'
    assert z.values[0].receipts[0].version==new.version
    # Naive removed output set would mistake every old question for resolved.
    assert len(prior.questions)>1 and not out.hkb_support_qualified
    dropped=new.revise(retract=('base',))
    f2,dp=follow(b,new,dropped,q,laws,out.current,np)
    assert f2.complete and f2.goal_before=='conditional' and f2.goal_after=='unknown'
    assert f2.newly_exposed_questions and not f2.previous_questions
    # Exact content ABA (not authenticated historical lineage).
    f3,_=follow(b,w,dropped,q,laws,prior,p)
    assert f3.status=='unchanged_snapshot' and not f3.complete

def test_missing_guard_observed_false_resolved_slot_not_goal(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',seed=False,guarded=True)
    p,prior=source(b,w,q,laws)
    new=w.revise(add=(c.Fact('guard-no',S,'x0','g','no','external'),))
    out,_=follow(b,w,new,q,laws,prior,p)
    assert out.complete and out.goal_after=='unknown'
    g=next(x for x in out.previous_questions if (x.subject,x.predicate)==('x0','g'))
    assert g.status=='observed_now' and g.values[0].object=='no' and not g.current_question_present
    assert any(z.actual.object=='no' and z.required_guard_value=='yes' for z in out.current.inactive_guards)
    assert out.old_receipt_current_rejected

def test_new_path_exposes_seed_gaps_and_alternate_cycles(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1),(1,0)],direction='right',seed=False)
    p,prior=source(b,w,q,laws)
    # Reveal missing distal path via explicit new external observation.
    new=w.revise(add=(c.Fact('edge-to-new',S,'x1','edge','x2','external'),))
    out,np=follow(b,w,new,q,laws,prior,p)
    assert out.complete and out.goal_after=='unknown'
    assert any(z.subject=='x2' for z in out.newly_exposed_questions)
    # External actual alternate seeds reach target via two rooted cycle branches.
    with_seeds=new.revise(add=(c.Fact('ground1',S,'x2','reach','x5','external1'),c.Fact('ground2',S,'x1','reach','x5','external2')))
    f,sp=follow(b,new,with_seeds,q,laws,out.current,np)
    assert f.complete and f.goal_after=='conditional'
    alternate=with_seeds.revise(retract=('ground1',))
    f2,ap=follow(b,with_seeds,alternate,q,laws,f.current,sp)
    assert f2.complete and f2.goal_after=='conditional' and not f2.newly_exposed_questions
    last=alternate.revise(retract=('ground2',))
    f3,_=follow(b,alternate,last,q,laws,f2.current,ap)
    assert f3.complete and f3.goal_after=='unknown' and f3.newly_exposed_questions

def test_stale_fit_conflict_and_catalog_drift(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1),(1,2)],direction='right',seed=False,guarded=True)
    p,prior=source(b,w,q,laws)
    bad=w.revise(add=(c.Fact('yes',S,'x0','g','yes','g1'),c.Fact('no',S,'x0','g','no','g2')))
    fail,_=follow(b,w,bad,q,laws,prior,p)
    assert fail.status=='current_refused' and fail.goal_after=='conflict_refused' and fail.old_receipt_current_rejected
    fixed=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    fp,fr=source(b,w,q,fixed)
    new=w.revise(add=(c.Fact('new-ground',S,'x0','reach','x5','external'),))
    fail2,_=follow(b,w,new,q,fixed,fr,fp)
    assert fail2.status=='current_refused' and fail2.goal_after=='refused' and fail2.old_receipt_current_rejected
    drift,_=follow(b,w,new,q,laws,prior,p,new_laws=laws+(c.Law('newlaw',('jump',),'reach'),))
    assert drift.status=='catalog_drift' and not drift.complete

def test_current_retained_empty_optimization_and_old_receipt_forgery(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',seed=False)
    p,prior=source(b,w,q,laws)
    new=w.revise(add=(c.Fact('unrelated','background','x0','edge','x1','other'),))
    assert new.scope_versions[S]==w.scope_versions[S] and new.version!=w.version
    a,np=follow(b,w,new,q,laws,prior,p)
    cold,_=follow(b,w,new,q,laws,prior,p,mode='all_slots')
    assert a.complete and cold.complete and a.previous_questions==cold.previous_questions
    assert a.reused_current_empty_slots==len(prior.questions) and a.direct_current_slots==0
    assert cold.direct_current_slots==len(prior.questions) and a.work<cold.work
    assert all(x.status=='still_empty_demanded' for x in a.previous_questions)
    assert not verify_right_why_not(b,new,np,q,laws,prior,target='x5',total_work_units=1000000,budget=FULL).ok
    forged=replace(prior,pin=np)
    assert not verify_right_why_not(b,new,np,q,laws,forged,target='x5',total_work_units=1000000,budget=FULL).ok
    bad,_=follow(b,w,new,q,laws,forged,p);assert bad.status=='refused'
    z=list(a.previous_questions);z[0]=replace(z[0],status='observed_now')
    fake=replace(a,previous_questions=tuple(z))
    v=verify_right_why_not_followup(b,w,p,laws,prior,new,np,laws,q,fake,target='x5',total_work_units=1000000,budget=FULL)
    assert not v.ok
    for cap in (0,1,16,a.work//2,a.work-1):
        fail,_=follow(b,w,new,q,laws,prior,p,cap=cap)
        assert not fail.complete
    assert follow(b,w,new,q,laws,prior,p,cap=a.work)[0].complete

def test_unreachable_old_slot_conflict_not_current_goal_conflict(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1),(1,2),(2,0)],direction='right',seed=False,guarded=True,guards=((0,'yes'),))
    p,prior=source(b,w,q,laws)
    assert any((x.subject,x.predicate)==('x1','g') for x in prior.questions)
    old_guard=next(z.key for z in w.lookup(S,'x0','g'))
    new=w.revise(retract=(old_guard,),add=(c.Fact('disable',S,'x0','g','no','external'),c.Fact('d1',S,'x1','g','yes','external'),c.Fact('d2',S,'x1','g','no','external')))
    out,_=follow(b,w,new,q,laws,prior,p)
    assert out.complete and out.goal_after=='unknown'
    z=next(z for z in out.previous_questions if (z.subject,z.predicate)==('x1','g'))
    assert z.status=='conflicting_observations_now' and not z.current_question_present
    assert {v.object for v in z.values}=={'yes','no'}
