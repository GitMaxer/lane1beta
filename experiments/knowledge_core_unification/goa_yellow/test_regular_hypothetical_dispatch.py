"""Public explicit finite hypothetical completion of current typed goals."""
from dataclasses import dataclass,replace
import os
import pytest
from .benchmark_pipeline import load_actual
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .benchmark_recursive_reasoning import FULL,S,fixture
from .cognitive_menu import RecursiveHypotheticalIntent,RecursiveIntent,ResourceHint,dispatch
from .fast_menu import dispatch as fast_dispatch
from .regular_hypothetical import Proposal,HypotheticalCompletion,verify_hypothetical_completion
from .regular_recursive import certified_regular_read
from .stock_resource import intent_fingerprint
OWNER='hypothetical-explicit-owner'
OTHER='other-current-scope'

@pytest.fixture(scope='module')
def hc():
    path=os.environ.get('GOA_HKB_CORE_PATH') or os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('requires pinned actual HKB')
    h=load_actual(path);return h,bind_hkb_read(h.read)

def make(h,*,guard_false=False,fit=False):
    w,q,laws=fixture(h,6,[(0,1),(1,0)],direction='right',seed=False,guarded=True,guards=((0,'no'),) if guard_false else ())
    w=w.revise(add=(h.Fact('other-observed-target',OTHER,'x0','reach','x5','other-source'),
                    h.Fact('other-guard',OTHER,'x0','g','no','other-guard-source')))
    if fit:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    ps=(Proposal('guardYES','x0','g','yes'),Proposal('guardNO','x0','g','no'),
        Proposal('local','x1','reach','x5'),Proposal('path','x0','edge','x2'),
        Proposal('distal','x2','reach','x5'))
    return w,q,laws,ps

def intent(b,w,q,laws,ps,*,target='x5',scope=S,pin=None,method='symbolic',declared=True):
    if pin is None:pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
    return RecursiveHypotheticalIntent(pin,laws,q,target,ps,declared,method)

def test_explicit_scope_methods_provenance_fast_parity_and_no_native(hc):
    h,b=hc;w,q,laws,ps=make(h);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    assert RecursiveIntent(p,laws,q).operator=='delta'
    expected={frozenset({'guardYES','local'}),frozenset({'guardYES','path','distal'})}
    plans=None
    for method in ('symbolic','exhaustive','branch'):
        i=intent(b,w,q,laws,ps,pin=p,method=method)
        x=dispatch(w,i,budget=100000,hkb_binding=b)
        fast=fast_dispatch(w,i,budget=100000,hkb_binding=b)
        assert fast==x and x.purpose=='recursive_finite_hypothetical_completion'
        assert x.status=='minimal_hypothetical_completions' and type(x.result) is HypotheticalCompletion and x.result.complete
        assert x.owner==OWNER and x.context==S and x.generation==w.version and x.charged==x.result.work
        assert not x.execution_permitted and not x.result.execution_permitted and not x.result.write_permitted and not x.result.hkb_support_qualified
        assert x.result.finite_declared_universe_only and not x.result.possible_worlds_complete
        assert {frozenset(a.proposal_ids) for a in x.result.plans}==expected
        if plans is None:plans=x.result.plans
        else:assert x.result.plans==plans
        for plan in x.result.plans:
            assert plan.epistemic_status=='conditional_under_explicit_hypothetical_overlay_only'
            assert not plan.execution_permitted and not plan.write_permitted and not plan.hkb_support_qualified
            used=set()
            for st in plan.witness:
                for hop in (*st.hops,st.guard,st.observed_seed):
                    if hop is None:continue
                    if hop.proposal_id is not None:
                        assert hop.actual_receipts==();used.add(hop.proposal_id)
                    else:
                        actual=tuple(f for f in w.lookup(S,hop.subject,hop.predicate) if f.obj==hop.object)
                        assert [(r.id,r.source) for r in hop.actual_receipts]==[(f.key,f.source) for f in actual]
                        assert all(r.version==w.version and r.scope_version==w.scope_versions[S] and r.id!='other-observed-target' for r in hop.actual_receipts)
            assert used==set(plan.proposal_ids)
        v=verify_hypothetical_completion(b,w,p,q,laws,x.result,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method='exhaustive')
        assert v.ok
        with pytest.raises(ValueError):intent_fingerprint(i)
    # Same caller target observed in other scope only. Current explicit
    # other-scope read never merges the requested scope's proposals as truth.
    other=intent(b,w,q,laws,ps,scope=OTHER)
    o=dispatch(w,other,budget=100000,hkb_binding=b)
    assert o.status=='current_goal_present' and o.result.complete and o.result.plans==()

def test_current_actual_reveal_is_new_proof_not_old_hypothesis(hc):
    h,b=hc
    for fit in (False,True):
        w,q,laws,ps=make(h,fit=fit)
        i=intent(b,w,q,laws,ps)
        x=dispatch(w,i,budget=100000,hkb_binding=b)
        assert x.result.complete
        plan=next(z for z in x.result.plans if set(z.proposal_ids)=={'guardYES','local'})
        assert plan.requires_fit_revalidation==fit
        chosen=[z for z in ps if z.id in plan.proposal_ids]
        # Actual external test fixture observations, no production write.
        new=w.revise(add=tuple(h.Fact('reveal-'+z.id,S,z.subject,z.predicate,z.object,'fixture-external-source-'+z.id) for z in chosen))
        assert w.lookup(S,'x0','g')==() and w.lookup(S,'x1','reach')==()
        stale=dispatch(new,i,budget=100000,hkb_binding=b);assert stale.status=='refused' and stale.result is None
        ni=intent(b,new,q,laws,ps)
        r=dispatch(new,ni,budget=100000,hkb_binding=b)
        assert not verify_hypothetical_completion(b,new,ni.pin,q,laws,x.result,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL).ok
        actual=certified_regular_read(b,new,ni.pin,q,laws,total_work_units=1000000,budget=FULL)
        if fit:assert r.status=='refused' and not r.result.complete and r.result.plans==() and not actual.complete
        else:
            assert r.status=='current_goal_present' and r.result.complete and r.result.plans==()
            assert actual.complete and any(v.object=='x5' and v.status=='conditional_law' for v in actual.result.values)

def test_malformed_universe_catalog_target_and_owner(hc):
    h,b=hc;w,q,laws,ps=make(h);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    base=intent(b,w,q,laws,ps,pin=p)
    for malformed in (ps+(Proposal('self','x0','reach','x5'),),ps+(Proposal('bad-type','x1','edge','yes'),),
                      ps+(Proposal('unknown-entity','new','edge','x1'),),ps+(ps[0],),
                      ps+(Proposal('   ','x1','edge','x0'),),ps+(Proposal('bad\x00id','x1','edge','x0'),)):
        a=dispatch(w,intent(b,w,q,laws,malformed,pin=p),budget=100000,hkb_binding=b)
        assert a.status=='refused' and not a.result.complete and a.result.plans==()
        assert a==fast_dispatch(w,intent(b,w,q,laws,malformed,pin=p),budget=100000,hkb_binding=b)
    for target in ('not-a-known-made-up-entity','yes'):
        a=dispatch(w,intent(b,w,q,laws,ps,target=target,pin=p),budget=100000,hkb_binding=b)
        assert a.status=='refused' and a.result.plans==()
    a=dispatch(w,intent(b,w,q,laws,ps,declared=False,pin=p),budget=100000,hkb_binding=b)
    assert a.status=='refused' and a.reason=='explicit_finite_proposal_universe_required' and not a.result.complete
    for badpin,ls in ((replace(p,context=OTHER),laws),(replace(p,catalog_digest='0'*64),laws),(replace(p,source_sha256='0'*64),laws),
                      (p,laws[:-1]),(p,laws+(laws[0],)),(p,laws[:-1]+(object(),))):
        x=dispatch(w,intent(b,w,q,ls,ps,pin=badpin),budget=100000,hkb_binding=b)
        assert x.status=='refused' and (x.result is None or x.result.plans==())
    x=dispatch(w,base,budget=100000,resources=ResourceHint('foreign-owner',w.version,255,0),hkb_binding=b)
    assert x.status=='refused' and x.charged==0
    assert dispatch(w,base,budget=100000).status=='refused'
    for mode in ('auto',True,None):
        with pytest.raises(ValueError):RecursiveHypotheticalIntent(p,laws,q,'x5',ps,True,mode)
    for bad in ([ps[0]],ps+(object(),),tuple(ps[0] for _ in range(65))):
        with pytest.raises(ValueError):RecursiveHypotheticalIntent(p,laws,q,'x5',bad,True,'symbolic')
    with pytest.raises(ValueError):RecursiveHypotheticalIntent(p,laws,q,'x5',ps,1,'symbolic')
    with pytest.raises(TypeError):RecursiveHypotheticalIntent(p,laws,q,'x5',ps,True) # no implicit algorithm
    @dataclass(frozen=True)
    class Derived(RecursiveHypotheticalIntent):pass
    z=Derived(p,laws,q,'x5',ps,True,'symbolic')
    with pytest.raises(ValueError):dispatch(w,z,budget=100000,hkb_binding=b)

def test_budget_conflict_and_independent_family_tamper(hc):
    h,b=hc;w,q,laws,ps=make(h);i=intent(b,w,q,laws,ps)
    full=dispatch(w,i,budget=100000,hkb_binding=b)
    assert full.result.complete and full.result.plans
    exact=dispatch(w,i,budget=full.charged,hkb_binding=b)
    assert exact.result.complete
    for cap in (0,1,16,full.charged//2,full.charged-1):
        a=dispatch(w,i,budget=cap,hkb_binding=b)
        assert a.charged<=cap and a.result.plans==() and not a.result.complete
        assert a==fast_dispatch(w,i,budget=cap,hkb_binding=b)
    for cap in (-1,True,1.5):
        with pytest.raises(ValueError):dispatch(w,i,budget=cap,hkb_binding=b)
    empty=dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint(OWNER,w.version,0,255))
    assert empty.effective_budget==0 and empty.charged==0 and empty.result.plans==()
    bad=replace(full.result,plans=full.result.plans[:-1])
    v=verify_hypothetical_completion(b,w,i.pin,q,laws,bad,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL)
    assert not v.ok
    no,q2,laws2,ps2=make(h,guard_false=True)
    x=dispatch(no,intent(b,no,q2,laws2,ps2),budget=100000,hkb_binding=b)
    assert x.status=='no_completion_in_declared_finite_universe' and x.result.complete and x.result.plans==() and x.result.rejected_conflict_masks
