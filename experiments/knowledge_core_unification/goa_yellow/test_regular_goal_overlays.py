"""Actual HKB multi-goal strict limited overlays and independent oracle."""
from dataclasses import replace
from itertools import combinations
import os,random
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .benchmark_regular_recursive import mixed
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal,minimal_hypothetical_completion,HypotheticalBudget
from .hypothetical_conflicts import minimal_hypothetical_conflicts
from .regular_goal_overlays import evaluate_hypothetical_goal_overlays,verify_hypothetical_goal_overlays
from .benchmark_hypothetical_oracle import literal_oracle
from .benchmark_hypothetical_conflict_oracle import strict_conflict

@pytest.fixture(scope='module')
def hc():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p:pytest.skip('requires pinned actual HKB')
    h=load_core(p);return h,bind_hkb_read(h.read)


def solve(b,w,q,laws,targets,ps,*,pairs=(),method='packed',evidence='membership',cap=1000000,declared=True,hb=HypotheticalBudget()):
    pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    r=evaluate_hypothetical_goal_overlays(b,w,pin,q,laws,targets=targets,proposals=ps,pairs=pairs,declared_universe=declared,total_work_units=cap,budget=FULL,hypothetical_budget=hb,method=method,evidence=evidence)
    return r,pin

def oracle_check(w,q,laws,targets,ps,r):
    by={p.id:p for p in ps}
    for z in r.outcomes:
        sel=[by[i] for i in z.proposal_ids];conf=strict_conflict(w,q,laws,sel)
        assert (z.status=='conflicting_overlay')==conf
        if conf:assert not z.goals and not z.witnesses
        else:
            vals={t for t in targets if literal_oracle(w,q,laws,t,sel)}
            assert {t for t,status in z.goals if status!='unavailable_in_declared_overlay'}==vals


def test_exact_singletons_pairs_new_goals_and_conflicts(hc):
    c,b=hc
    w,q,laws=fixture(c,6,[],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes'),(2,'yes'),(2,'no')),extra=(('x0','reach','x4','actual'),('x1','reach','x3','actual-seed')))
    targets=('x3','x4','x5');ps=(Proposal('bridge','x0','edge','x1'),Proposal('other-bridge','x1','edge','x2'),Proposal('seed','x1','reach','x5'),Proposal('touch','x2','g','yes'),Proposal('bad-root-guard','x0','g','no'))
    pairs=(('bridge','other-bridge'),('bridge','seed'),('bridge','touch'),('seed','bad-root-guard'))
    out=[]
    for evidence in ('membership','witness'):
        for method in ('literal','packed','packed_reverse'):
            r,pin=solve(b,w,q,laws,targets,ps,pairs=pairs,method=method,evidence=evidence);assert r.complete,(r.status,r.reason)
            assert r.current_goals==(('x3','unknown'),('x4','observed'),('x5','unknown'))
            assert not r.possible_worlds_complete and not r.full_minimal_family_claim and not r.hkb_support_qualified and not r.write_permitted and not r.execution_permitted
            oracle_check(w,q,laws,targets,ps,r)
            v=verify_hypothetical_goal_overlays(b,w,pin,q,laws,r,targets=targets,proposals=ps,pairs=pairs,declared_universe=True,total_work_units=1000000,budget=FULL,evidence=evidence);assert v.ok,v.reason
            by={z.proposal_ids:z for z in r.outcomes}
            assert dict(by['bridge',].goals)=={'x3':'hypothetically_available','x4':'already_current_observed','x5':'unavailable_in_declared_overlay'}
            assert dict(by['bridge','seed'].goals)['x5']=='hypothetically_available'
            assert by['bridge','other-bridge'].status=='conflicting_overlay' and by['touch',].status=='conflicting_overlay'
            if evidence=='witness':
                assert by['bridge','other-bridge'].conflict_witness.kind=='reachable_functional_guard' and by['bridge','other-bridge'].conflict_used_proposal_ids==('bridge','other-bridge')
                assert by['bridge','touch'].conflict_witness.kind=='proposal_touched_functional_slot' and by['bridge','touch'].conflict_used_proposal_ids==('touch',)
                assert {z.target:z.used_proposal_ids for z in by['bridge','seed'].witnesses}=={'x3':('bridge',),'x5':('bridge','seed')}
                for z in by['bridge','seed'].witnesses:
                    for st in z.path:
                        for h in (*st.hops,st.guard,st.observed_seed):
                            if h is None:continue
                            if h.proposal_id is None:assert h.actual_receipts and all(x.version==w.version and x.scope_version==w.scope_versions[S] for x in h.actual_receipts)
                            else:assert not h.actual_receipts and h.proposal_id in z.used_proposal_ids
            else:assert all(not x.witnesses and x.conflict_witness is None for x in r.outcomes)
            out.append(r)
    assert out[0].outcomes==out[1].outcomes==out[2].outcomes and out[3].outcomes==out[4].outcomes==out[5].outcomes


def test_ranges_exact_conflict_and_no_negative_claim(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1)],direction='right',seed=False,guarded=True,guards=((1,'yes'),),extra=(('x1','reach','x4','actual'),('x1','reach','x5','actual2')))
    ps=(Proposal('yes','x0','g','yes'),Proposal('no','x0','g','no'),Proposal('wrong','x1','g','no'))
    r,pin=solve(b,w,q,laws,('x4','x5'),ps);assert r.complete
    assert len(r.singleton_ranges)==2
    x,y=r.singleton_ranges
    assert (x.alternative_count,x.compatible_count,x.conflicting_count,x.min_new_goals_valid,x.max_new_goals_valid,x.common_new_goals_valid,x.possible_new_goals_valid)==(2,2,0,0,2,(),('x4','x5'))
    assert y.compatible_count==0 and y.conflicting_count==1 and y.min_new_goals_valid is None and y.max_new_goals_valid is None
    # Already current actual target remains distinct from finite no-gain.
    a=w.revise(add=(c.Fact('external','scope','x0','reach','x4','actual-root'),))
    r,_=solve(b,a,q,laws,('x4','x5'),ps);assert r.complete and dict(r.current_goals)['x4']=='observed' and r.singleton_ranges[0].max_new_goals_valid==1


def test_caps_forgery_stale_fit_and_bad_shape(hc):
    c,b=hc;w,q,laws=fixture(c,6,[(0,1)],direction='right',seed=False,guarded=True,extra=(('x1','reach','x5','seed'),))
    laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    targets=('x4','x5');ps=(Proposal('yes','x0','g','yes'),Proposal('no','x0','g','no'))
    r,pin=solve(b,w,q,laws,targets,ps,evidence='witness');assert r.complete and r.requires_fit_revalidation
    for cap in (0,1,16,r.work//2,r.work-1):
        x,_=solve(b,w,q,laws,targets,ps,evidence='witness',cap=cap);assert not x.complete and not x.outcomes and not x.current_goals and not x.singleton_ranges and x.work<=cap
    assert solve(b,w,q,laws,targets,ps,evidence='witness',cap=r.work)[0].complete
    for malformed in (ps+(ps[0],),ps+(Proposal('self','x0','reach','x4'),),ps+(Proposal('unknown','new','edge','x1'),),ps+(Proposal('illtyped','x0','edge','yes'),)):
        assert not solve(b,w,q,laws,targets,malformed)[0].complete
    for bad in (('x5','x5'),('bad',),()):assert not solve(b,w,q,laws,bad,ps)[0].complete
    for pairs in ((('yes','no'),),(('yes','fake'),),(('yes','yes'),)):
        assert not solve(b,w,q,laws,targets,ps,pairs=pairs)[0].complete
    assert not solve(b,w,q,laws,targets,ps,declared=False)[0].complete
    assert not solve(b,w,q,laws,targets,ps,hb=HypotheticalBudget(max_symbolic_states=1))[0].complete
    n=w.revise(add=(c.Fact('external',S,'x0','g','yes','fresh-source'),))
    assert not solve(b,n,q,laws,targets,ps)[0].complete
    def verify(z):return verify_hypothetical_goal_overlays(b,w,pin,q,laws,z,targets=targets,proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,evidence='witness').ok
    assert verify(r) and not verify(replace(r,outcomes=r.outcomes[:-1]))
    assert not verify(replace(r,execution_permitted=0)) and not verify(replace(r,pin=replace(r.pin,law_count=True)))
    v=verify_hypothetical_goal_overlays(b,w,pin,q,laws,r,targets=targets,proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,evidence='witness');assert v.ok
    for cap in (0,1,v.work//2,v.work-1,v.work):
        vv=verify_hypothetical_goal_overlays(b,w,pin,q,laws,r,targets=targets,proposals=ps,declared_universe=True,total_work_units=cap,budget=FULL,evidence='witness')
        assert vv.ok==(cap==v.work) and vv.work<=cap
    xs=list(r.outcomes);xs[0]=replace(xs[0],goals=(('x5','unavailable_in_declared_overlay'),));assert not verify(replace(r,outcomes=tuple(xs)))


def random_proposals(w,q,targets,seed,n):
    rng=random.Random(seed);options=[(a,p,z) for a,da in w.entities.items() for p,r in w.schema.items() if da==r.domain for z,dz in w.entities.items() if dz==r.target and not (a==q.subject and p==q.predicate and z in targets)]
    rng.shuffle(options);return tuple(Proposal('p'+str(i),*x) for i,x in enumerate(options[:n]))


def test_typed_random_actual_oracle_and_multiword_pairs(hc):
    c,b=hc
    for i in range(24):
        seed=7119843+i*331;w,q,laws=mixed(c,seed);targets=tuple(v for v,k in w.entities.items() if k==w.schema[q.predicate].target)[:3]
        ps=random_proposals(w,q,targets,seed+7,16 if i%4==0 else 8)
        pairs=tuple((a.id,d.id) for a,d in combinations(ps,2) if (a.subject,a.predicate)!=(d.subject,d.predicate))[:80 if i%4==0 else 10]
        for method in ('literal','packed','packed_reverse'):
            r,_=solve(b,w,q,laws,targets,ps,pairs=pairs,method=method,evidence='witness' if i%4==0 else 'membership');assert r.complete,(i,method,r.reason)
            oracle_check(w,q,laws,targets,ps,r)
