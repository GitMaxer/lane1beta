"""Explicit public limited multi-goal overlay admission, actual pinned HKB."""
from dataclasses import replace,dataclass
import pytest
from .test_regular_goal_overlays import hc
from .benchmark_recursive_reasoning import FULL,S,fixture
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal
from .regular_goal_overlays import GoalOverlayResult,evaluate_hypothetical_goal_overlays,verify_hypothetical_goal_overlays
from .regular_recursive import certified_regular_read
from .cognitive_menu import RecursiveGoalOverlayIntent,RecursiveHypotheticalConflictIntent,RecursiveIntent,ResourceHint,dispatch
from .fast_menu import dispatch as fast_dispatch
from .stock_resource import intent_fingerprint
OWNER='goal-overlay-owner';OTHER='other-goal-scope'

def make(h,*,fit=False,preexisting=False):
    g=((0,'yes'),(0,'no')) if preexisting else ((0,'yes'),(1,'yes'),(2,'yes'),(2,'no'))
    w,q,laws=fixture(h,6,[],direction='right',seed=False,guarded=True,guards=g,extra=(('x0','reach','x4','actual'),('x1','reach','x3','actual-seed')))
    w=w.revise(add=(h.Fact('other-target',OTHER,'x0','reach','x5','actual-other-source'),))
    if fit:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    targets=('x3','x4','x5');ps=(Proposal('bridge','x0','edge','x1'),Proposal('other-bridge','x1','edge','x2'),Proposal('seed','x1','reach','x5'),Proposal('touch','x2','g','yes'),Proposal('bad-root-guard','x0','g','no'))
    pairs=(('bridge','other-bridge'),('bridge','seed'),('bridge','touch'))
    return w,q,laws,targets,ps,pairs

def intent(b,w,q,laws,targets,ps,pairs,*,scope=S,method='packed_reverse',evidence='membership',declared=True):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
    return RecursiveGoalOverlayIntent(p,laws,q,targets,ps,pairs,declared,method,evidence)

def direct_parity(b,w,i,cap=100000):
    a=dispatch(w,i,budget=cap,hkb_binding=b);z=evaluate_hypothetical_goal_overlays(b,w,i.pin,i.query,i.laws,targets=i.targets,proposals=i.proposals,pairs=i.pairs,declared_universe=i.declared_universe,total_work_units=cap,method=i.method,evidence=i.evidence)
    assert a==fast_dispatch(w,i,budget=cap,hkb_binding=b) and a.result==z and a.charged==z.work and a.charged<=cap
    assert a.purpose=='recursive_finite_hypothetical_goal_overlays' and a.owner==i.pin.owner and a.context==i.pin.context and a.generation==i.pin.generation
    assert type(z) is GoalOverlayResult and not a.execution_permitted and not z.execution_permitted and not z.write_permitted and not z.hkb_support_qualified and not z.possible_worlds_complete and not z.full_minimal_family_claim
    return z

def verify(b,w,i,z):
    return verify_hypothetical_goal_overlays(b,w,i.pin,i.query,i.laws,z,targets=i.targets,proposals=i.proposals,pairs=i.pairs,declared_universe=True,total_work_units=1000000,budget=FULL,evidence=i.evidence)

def test_exact_modes_scope_receipts_and_native_exclusion(hc):
    h,b=hc;w,q,laws,t,ps,pairs=make(h);results={}
    for evidence in ('membership','witness'):
        for method in ('literal','packed','packed_reverse'):
            i=intent(b,w,q,laws,t,ps,pairs,method=method,evidence=evidence)
            assert RecursiveIntent(i.pin,laws,q).operator=='delta'
            z=direct_parity(b,w,i);assert z.complete and verify(b,w,i,z).ok
            assert z.current_goals==(('x3','unknown'),('x4','observed'),('x5','unknown'))
            by={x.proposal_ids:x for x in z.outcomes}
            assert dict(by['bridge','seed'].goals)['x5']=='hypothetically_available'
            assert by['bridge','other-bridge'].status=='conflicting_overlay' and not by['bridge','other-bridge'].goals
            assert by['touch',].status=='conflicting_overlay' and not by['touch',].goals
            if evidence=='witness':
                assert by['bridge','other-bridge'].conflict_witness.kind=='reachable_functional_guard'
                assert by['bridge','touch'].conflict_used_proposal_ids==('touch',)
                assert {x.target:x.used_proposal_ids for x in by['bridge','seed'].witnesses}=={'x3':('bridge',),'x5':('bridge','seed')}
                for p in by['bridge','seed'].witnesses:
                    for st in p.path:
                        for hop in (*st.hops,st.guard,st.observed_seed):
                            if hop is None:continue
                            if hop.proposal_id is None:assert hop.actual_receipts and all(r.version==w.version and r.scope_version==w.scope_versions[S] and r.id!='other-target' for r in hop.actual_receipts)
                            else:assert not hop.actual_receipts
            else:assert all(not x.witnesses and x.conflict_witness is None for x in z.outcomes)
            if evidence in results:assert z.outcomes==results[evidence]
            else:results[evidence]=z.outcomes
            with pytest.raises(ValueError):intent_fingerprint(i)
    i=intent(b,w,q,laws,t,ps,pairs,scope=OTHER);z=direct_parity(b,w,i)
    assert z.complete and dict(z.current_goals)=={'x3':'unknown','x4':'unknown','x5':'observed'}
    assert all(dict(x.goals).get('x5')=='already_current_observed' for x in z.outcomes if x.status=='compatible_overlay')

def test_cap_atomic_and_current_conflict_separate(hc):
    h,b=hc;w,q,laws,t,ps,pairs=make(h)
    for evidence in ('membership','witness'):
        i=intent(b,w,q,laws,t,ps,pairs,evidence=evidence);z=direct_parity(b,w,i);assert z.complete
        for cap in (0,1,16,z.work//2,z.work-1):
            x=direct_parity(b,w,i,cap);assert not x.complete and not x.outcomes and not x.current_goals and not x.singleton_ranges
        assert direct_parity(b,w,i,z.work).complete
        x=dispatch(w,i,budget=100000,resources=ResourceHint(OWNER,w.version,0,255),hkb_binding=b)
        assert x.charged==0 and not x.result.complete and not x.result.outcomes
        assert not verify(b,w,i,replace(z,outcomes=z.outcomes[:-1])).ok
    w,q,laws,t,ps,pairs=make(h,preexisting=True);i=intent(b,w,q,laws,t,ps,pairs)
    z=direct_parity(b,w,i);assert not z.complete and z.status=='refused' and not z.outcomes and not z.current_goals
    # Separate complete incompatibility diagnostic may qualify zero-mask clash;
    # this explicit current membership operator cannot pretend current proof.
    conflict=RecursiveHypotheticalConflictIntent(i.pin,laws,q,t[0],ps,True,'conflicts','projected')
    c=dispatch(w,conflict,budget=100000,hkb_binding=b).result
    assert c.complete and c.current_goal_status=='conflict_refused' and c.incompatible[0].proposal_ids==()

def test_explicit_types_and_stale_binding(hc):
    h,b=hc;w,q,laws,t,ps,pairs=make(h);i=intent(b,w,q,laws,t,ps,pairs)
    for proposals in (ps+(ps[0],),ps+(Proposal('self-other-target','x0','reach','x5'),),ps+(Proposal('bad','x0','edge','yes'),)):
        z=direct_parity(b,w,replace(i,proposals=proposals));assert not z.complete and not z.outcomes
    for p in ((('bridge','bridge'),),(('bridge','unknown'),),(pairs[0],pairs[0])):
        assert not direct_parity(b,w,replace(i,pairs=p)).complete
    assert not direct_parity(b,w,replace(i,targets=('not-an-entity',))).complete
    assert not direct_parity(b,w,replace(i,declared_universe=False)).complete
    for bad in (replace(i,pin=replace(i.pin,catalog_digest='0'*64)),replace(i,laws=laws[:-1])):
        x=dispatch(w,bad,budget=100000,hkb_binding=b);assert x.status=='refused' and (x.result is None or not x.result.outcomes)
    assert dispatch(w,i,budget=100000).reason=='missing_hkb_binding'
    assert dispatch(w,i,budget=100000,hkb_binding=b,resources=ResourceHint('foreign-owner',w.version,255,0)).status=='refused'
    for kwargs in ({'targets':['x5']},{'targets':('x5','x5')},{'targets':('bad\x00',)},{'proposals':[ps[0]]},{'proposals':ps+(object(),)},{'pairs':list(pairs)},{'pairs':(('bad\x00','x'),)},{'declared_universe':1},{'method':'auto'},{'evidence':'actual_proof'}):
        with pytest.raises(ValueError):replace(i,**kwargs)
    with pytest.raises(TypeError):RecursiveGoalOverlayIntent(i.pin,laws,q,t,ps,pairs,True,'packed_reverse')
    @dataclass(frozen=True)
    class Derived(RecursiveGoalOverlayIntent):pass
    with pytest.raises(ValueError):dispatch(w,Derived(i.pin,laws,q,t,ps,pairs,True,'literal','membership'),budget=100000,hkb_binding=b)

def test_external_reveal_current_proof_and_fit_refusal(hc):
    h,b=hc
    for fit in (False,True):
        w,q,laws,t,ps,pairs=make(h,fit=fit);i=intent(b,w,q,laws,t,ps,pairs,evidence='witness');z=direct_parity(b,w,i)
        assert z.complete and z.requires_fit_revalidation==fit
        pair=next(a for a in z.outcomes if a.proposal_ids==('bridge','seed'));assert dict(pair.goals)['x5']=='hypothetically_available'
        selected=[p for p in ps if p.id in pair.proposal_ids]
        new=w.revise(add=tuple(h.Fact('actual-external-'+p.id,S,p.subject,p.predicate,p.object,'actual-source-'+p.id) for p in selected))
        assert dispatch(new,i,budget=100000,hkb_binding=b).status=='refused'
        ni=intent(b,new,q,laws,t,ps,pairs,evidence='witness');a=direct_parity(b,new,ni);assert not verify(b,new,ni,z).ok
        actual=certified_regular_read(b,new,ni.pin,q,laws,total_work_units=100000,budget=FULL)
        if fit:assert not a.complete and not actual.complete and not a.outcomes
        else:
            assert a.complete and dict(a.current_goals)['x5']=='conditional_law'
            assert actual.complete and any(x.object=='x5' and x.status=='conditional_law' for x in actual.result.values)


def test_public_rejects_foreign_or_authority_bearing_overlay(hc,monkeypatch):
    from . import regular_goal_overlays as module
    h,b=hc;w,q,laws,t,ps,pairs=make(h);i=intent(b,w,q,laws,t,ps,pairs)
    r=direct_parity(b,w,i);assert r.complete
    for bad in (object(),replace(r,pin=replace(r.pin,owner='foreign')),
                replace(r,execution_permitted=True),replace(r,hkb_support_qualified=True),
                replace(r,work=-1),replace(r,complete=False),replace(r,pairs=())):
        monkeypatch.setattr(module,'evaluate_hypothetical_goal_overlays',lambda *a,**kw:bad)
        z=dispatch(w,i,budget=100000,hkb_binding=b)
        assert z.status=='refused' and z.result is None
        assert z.reason=='current_finite_overlay_certificate_required'
