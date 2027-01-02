"""Explicit public current finite conflict/joint admission over actual HKB."""
from dataclasses import replace,dataclass
import pytest
from .test_regular_hypothetical_dispatch import hc,make,OWNER,OTHER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .law_catalog import caller_catalog_pin
from .cognitive_menu import RecursiveHypotheticalConflictIntent,RecursiveHypotheticalIntent,RecursiveIntent,ResourceHint,dispatch
from .fast_menu import dispatch as fast_dispatch
from .regular_hypothetical import Proposal
from .hypothetical_conflicts import HypotheticalConflicts,minimal_hypothetical_conflicts,verify_hypothetical_conflicts
from .hypothetical_conflict_prune import JointHypotheticalDiagnostic,joint_hypothetical_conflicts_and_completion,verify_joint_hypothetical_diagnostic
from .stock_resource import intent_fingerprint

def intent(b,w,q,laws,ps,*,target='x5',scope=S,pin=None,mode='conflicts',method='projected',declared=True):
    if pin is None:pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
    return RecursiveHypotheticalConflictIntent(pin,laws,q,target,ps,declared,mode,method)

def check(b,w,i,cap=100000):
    r=dispatch(w,i,budget=cap,hkb_binding=b)
    direct=minimal_hypothetical_conflicts if i.mode=='conflicts' else joint_hypothetical_conflicts_and_completion
    z=direct(b,w,i.pin,i.query,i.laws,target=i.target,proposals=i.proposals,declared_universe=i.declared_universe,total_work_units=cap,method=i.method)
    assert r==fast_dispatch(w,i,budget=cap,hkb_binding=b)
    assert r.result==z and r.charged==z.work and r.charged<=cap and r.context==i.pin.context
    assert not r.execution_permitted and not z.execution_permitted and not z.write_permitted and not z.hkb_support_qualified
    return z

def family(z):return {frozenset(x.proposal_ids) for x in z.incompatible}
def plans(z):return {frozenset(x.proposal_ids) for x in z.plans}
def verify(b,w,i,z):
    if i.mode=='conflicts':
        fn=verify_hypothetical_conflicts;method='exhaustive'
    else:
        fn=verify_joint_hypothetical_diagnostic;method='separate_branch'
    return fn(b,w,i.pin,i.query,i.laws,z,target=i.target,proposals=i.proposals,declared_universe=True,total_work_units=1000000,budget=FULL,method=method)

def test_exact_modes_scope_and_current_target_separate(hc):
    h,b=hc;w,q,laws,ps=make(h);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    assert RecursiveIntent(p,laws,q).operator=='delta'
    for mode,methods in [('conflicts',('symbolic','exhaustive','branch','projected','structural_branch')),('joint',('pruned','separate','separate_branch'))]:
        for method in methods:
            i=intent(b,w,q,laws,ps,mode=mode,method=method,pin=p)
            z=check(b,w,i);assert z.complete and verify(b,w,i,z).ok
            r=dispatch(w,i,budget=100000,hkb_binding=b)
            assert r.purpose==('recursive_finite_hypothetical_conflicts' if mode=='conflicts' else 'recursive_finite_hypothetical_joint_diagnostic')
            c=z if mode=='conflicts' else z.conflicts
            assert type(c) is HypotheticalConflicts and c.current_goal_status=='unknown'
            assert family(c)=={frozenset(('guardYES','guardNO'))} and not c.global_unsat_claim and c.finite_declared_universe_only
            assert not c.hkb_support_qualified and c.incompatible[0].witness.kind=='proposal_touched_functional_slot'
            if mode=='joint':
                assert type(z) is JointHypotheticalDiagnostic and not z.possible_worlds_complete
                assert plans(z)=={frozenset(('guardYES','local')),frozenset(('guardYES','path','distal'))}
            with pytest.raises(ValueError):intent_fingerprint(i)
    # Other current scope already observes the target; conflict family remains distinct.
    for mode,method in [('conflicts','projected'),('joint','pruned')]:
        i=intent(b,w,q,laws,ps,scope=OTHER,mode=mode,method=method);z=check(b,w,i)
        c=z if mode=='conflicts' else z.conflicts
        assert c.complete and c.current_goal_status=='observed' and family(c)=={frozenset(('guardYES',))}
        if mode=='joint':assert z.completion_status=='current_goal_present' and z.plans==()
        assert verify(b,w,i,z).ok

def test_current_zero_mask_and_unreachable_vs_reached(hc):
    h,b=hc
    for preexisting in (False,True):
        guards=((0,'yes'),(0,'no')) if preexisting else ((0,'yes'),(1,'yes'),(2,'yes'),(2,'no'))
        w,q,laws=fixture(h,6,[],direction='right',seed=False,guarded=True,guards=guards)
        ps=(Proposal('first','x0','edge','x1'),Proposal('second','x1','edge','x2'),Proposal('touch','x2','g','yes'))
        for mode,method in [('conflicts','projected'),('joint','pruned')]:
            i=intent(b,w,q,laws,ps,mode=mode,method=method);z=check(b,w,i);assert z.complete and verify(b,w,i,z).ok
            c=z if mode=='conflicts' else z.conflicts
            if preexisting:
                assert c.current_goal_status=='conflict_refused' and family(c)=={frozenset()}
                assert all(x.actual_receipts and not x.selected_proposal_ids for x in c.incompatible[0].witness.values)
                if mode=='joint':assert z.completion_status=='current_conflict_refused' and not z.plans
            else:
                assert c.current_goal_status=='unknown' and family(c)=={frozenset(('first','second')),frozenset(('touch',))}
                d={tuple(a.proposal_ids):a.witness for a in c.incompatible}
                assert d['touch',].kind=='proposal_touched_functional_slot' and not d['touch',].path
                assert d['first','second'].kind=='reachable_functional_guard' and d['first','second'].subject=='x2'
                assert {h.proposal_id for st in d['first','second'].path for h in st.hops if h.proposal_id}=={'first','second'}
                assert all(r.version==w.version and r.scope_version==w.scope_versions[S] for x in d['first','second'].values for r in x.actual_receipts)
            bad=replace(c,incompatible=c.incompatible[:-1]);bad=bad if mode=='conflicts' else replace(z,conflicts=bad)
            assert not verify(b,w,i,bad).ok

def test_cap_atomicity_malformed_current_and_methods(hc):
    h,b=hc;w,q,laws,ps=make(h,fit=True);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    for mode,method in [('conflicts','projected'),('joint','pruned')]:
        i=intent(b,w,q,laws,ps,mode=mode,method=method,pin=p);full=check(b,w,i);assert full.complete
        for cap in (0,1,16,full.work//2,full.work-1):
            z=check(b,w,i,cap);assert not z.complete
            if mode=='joint':assert z.conflicts is None and not z.plans
            else:assert not z.incompatible
        assert check(b,w,i,full.work).complete
        for bad in (ps+(ps[0],),ps+(Proposal('self','x0','reach','x5'),),ps+(Proposal('bad-type','x0','edge','yes'),),ps+(Proposal('bad-id\x00','x0','edge','x1'),)):
            assert not check(b,w,replace(i,proposals=bad)).complete
        assert not check(b,w,replace(i,declared_universe=False)).complete
        assert not check(b,w,replace(i,target='unknown-entity')).complete
        new=w.revise(add=(h.Fact('external-same-scope',S,'x0','g','yes','external'),))
        stale=dispatch(new,i,budget=100000,hkb_binding=b);assert stale.status=='refused' and stale.result is None
        np,_=caller_catalog_pin(b,new,laws,owner=OWNER,context=S)
        z=check(b,new,replace(i,pin=np));assert not z.complete
        assert not verify(b,new,replace(i,pin=np),full).ok
        badpin=replace(p,catalog_digest='0'*64)
        x=dispatch(w,replace(i,pin=badpin),budget=100000,hkb_binding=b);assert x.status=='refused'
        x=dispatch(w,i,budget=100000,resources=ResourceHint('foreign-owner',w.version,255,0),hkb_binding=b);assert x.status=='refused' and x.charged==0
        x=dispatch(w,i,budget=100000);assert x.status=='refused' and x.reason=='missing_hkb_binding'
    for mode,method in [('joint','projected'),('conflicts','pruned'),('auto','branch'),(True,'branch'),('joint',None)]:
        with pytest.raises(ValueError):intent(b,w,q,laws,ps,mode=mode,method=method)
    for bad in ([ps[0]],ps+(object(),),tuple(ps[0] for _ in range(65))):
        with pytest.raises(ValueError):intent(b,w,q,laws,bad)
    with pytest.raises(ValueError):intent(b,w,q,laws,ps,declared=1)
    with pytest.raises(TypeError):RecursiveHypotheticalConflictIntent(p,laws,q,'x5',ps,True,'joint')
    @dataclass(frozen=True)
    class Derived(RecursiveHypotheticalConflictIntent):pass
    with pytest.raises(ValueError):dispatch(w,Derived(p,laws,q,'x5',ps,True,'joint','pruned'),budget=100000,hkb_binding=b)

def test_joint_no_conflict_and_ordinary_completion_branch_control(hc):
    h,b=hc;w,q,laws,ps=make(h);ps=tuple(x for x in ps if x.id!='guardNO')
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    ordinary=dispatch(w,RecursiveHypotheticalIntent(p,laws,q,'x5',ps,True,'branch'),budget=100000,hkb_binding=b).result
    assert ordinary.complete
    for method in ('pruned','separate_branch'):
        i=intent(b,w,q,laws,ps,mode='joint',method=method,pin=p);z=check(b,w,i)
        assert z.complete and verify(b,w,i,z).ok and not z.conflicts.incompatible
        assert z.plans==ordinary.plans and z.work>=ordinary.work
        assert not verify(b,w,i,replace(z,plans=z.plans[:-1])).ok
