"""Local actual HKB canonical type guards; hidden-index limitation explicit."""
from dataclasses import replace
import os
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture as regular_fixture
from .test_transitive_copy_scc import fixture as nonlinear_fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .recursive_reasoning import certified_recursive_read,verify_recursive
from .regular_recursive import certified_regular_read,verify_regular
from .transitive_copy_scc import certified_transitive_scc_read,verify_transitive_scc,expand_transitive_witness,verify_expanded_transitive_witness
from .regular_hypothetical import Proposal,minimal_hypothetical_completion
from .regular_goal_overlays import evaluate_hypothetical_goal_overlays
from .hypothetical_conflicts import minimal_hypothetical_conflicts
from .linear_recursive import certified_linear_read

@pytest.fixture(scope='module')
def hc():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p:pytest.skip('requires pinned actual HKB')
    h=load_core(p);return h,bind_hkb_read(h.read)


def spoof_fact(h,w,key,field,value):
    # Upstream accepts subclass at construction and hashes vars(row), not
    # overridden attribute accesses. This is detached adversarial fixture,
    # never a real HKB write or attempted production exploit.
    class Spoof(h.Fact):
        def __getattribute__(self,name):
            if name==field:return value
            return super().__getattribute__(name)
    row=w.records[key];n=h.Map(w.entities,w.roles,tuple(Spoof(**vars(f)) if f.key==key else f for f in w.facts))
    assert row.key==key and n.version==w.version and n.scope_versions==w.scope_versions
    return n

def spoof_role(h,w,key):
    class Spoof(h.Role):
        def __getattribute__(self,name):
            if name=='functional':return False
            return super().__getattribute__(name)
    n=h.Map(w.entities,tuple(Spoof(**vars(r)) if r.name==key else r for r in w.roles),w.facts)
    assert n.version==w.version and n.scope_versions==w.scope_versions and w.schema[key].functional and not n.schema[key].functional
    return n


def pin(b,w,laws):return caller_catalog_pin(b,w,laws,owner=OWNER,context=S)[0]


def test_actual_fact_source_spoof_current_transitive_and_generic(hc):
    h,b=hc;w,q,laws=nonlinear_fixture(h,6,[(0,1),(1,2)],roles_n=3)
    p=pin(b,w,laws);c=certified_transitive_scc_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL);g=certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL)
    assert c.complete and g.complete
    n=spoof_fact(h,w,'f0','source','spoofed-distinct-source');assert n.lookup(S,'x0','edge')[0].source=='spoofed-distinct-source'
    for fn in (certified_transitive_scc_read,certified_recursive_read):
        z=fn(b,n,p,q,laws,total_work_units=1000000,budget=FULL);assert not z.complete and z.result is None and z.status=='refused' and z.reason=='noncanonical_actual_fact_type'
    assert not verify_transitive_scc(b,n,laws,c.result,pin=p,query=q,budget=FULL).ok
    assert not verify_recursive(b,n,laws,g.result,pin=p,query=q,budget=FULL,completeness_mode='closure').ok
    x=expand_transitive_witness(c.result,'x1',total_work_units=1000000,budget=FULL);assert x.complete
    assert not verify_expanded_transitive_witness(b,n,laws,c.result,x,pin=p,query=q,budget=FULL).ok


def test_actual_role_subclass_relevant_schema_before_empty_slot(hc):
    h,b=hc;w,q,laws=nonlinear_fixture(h,6,[(0,1),(0,2)],roles_n=3,functional=True)
    n=spoof_role(h,w,'edge');p=pin(b,n,laws)
    for fn in (certified_transitive_scc_read,certified_recursive_read):
        z=fn(b,n,p,q,laws,total_work_units=1000000,budget=FULL);assert not z.complete and z.result is None and z.reason=='noncanonical_actual_role_type'
    # Empty relevant functional terminal role still rejected: guard is schema
    # qualification, not conditional on seeing a Fact subclass.
    w,q,laws=nonlinear_fixture(h,6,[],roles_n=3,functional=True)
    n=spoof_role(h,w,'edge');p=pin(b,n,laws)
    z=certified_transitive_scc_read(b,n,p,q,laws,total_work_units=1000000,budget=FULL);assert not z.complete and z.reason=='noncanonical_actual_role_type'
    # Right regular previously could accept spoofed functional path as a
    # set-valued role. Exact selected relevant Role blocks shape admission.
    w,q,laws=regular_fixture(h,6,[(0,1)],direction='right',seed=False)
    role=next(r for r in w.roles if r.name=='edge');w=h.Map(w.entities,tuple(replace(r,functional=True) if r is role else r for r in w.roles),w.facts)
    n=spoof_role(h,w,'edge');p=pin(b,n,laws)
    z=certified_regular_read(b,n,p,q,laws,total_work_units=1000000,budget=FULL);assert not z.complete and z.reason=='noncanonical_actual_role_type'


def test_regular_current_base_and_new_overlay_exposed_row(hc):
    h,b=hc
    # Exposed at current root: ordinary right regular proof & independent
    # verifier refuse same-generation source-spoof local row.
    w,q,laws=regular_fixture(h,6,[(0,1)],direction='right',seed=False,extra=(('x1','reach','x5','actual-seed'),))
    p=pin(b,w,laws);r=certified_regular_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL);assert r.complete
    n=spoof_fact(h,w,'f1','source','fake-seed-source');z=certified_regular_read(b,n,p,q,laws,total_work_units=1000000,budget=FULL);assert not z.complete and z.reason=='noncanonical_actual_fact_type'
    assert not verify_regular(b,n,laws,r.result,pin=p,query=q,budget=FULL).ok
    # Previously unreachable actual observation becomes demanded only after
    # a caller explicit bridge. Current base still genuinely complete;
    # independent overlay current slots must reject the exposed spoof.
    w,q,laws=regular_fixture(h,6,[],direction='right',seed=False,extra=(('x1','reach','x5','actual-seed'),))
    p=pin(b,w,laws);n=spoof_fact(h,w,'f0','source','fake-unreachable-source');ps=(Proposal('bridge','x0','edge','x1'),);targets=('x4','x5')
    assert certified_regular_read(b,n,p,q,laws,total_work_units=1000000,budget=FULL).complete
    for method in ('literal','packed','packed_reverse'):
        a=evaluate_hypothetical_goal_overlays(b,w,p,q,laws,targets=targets,proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method=method,evidence='witness');assert a.complete
        x=evaluate_hypothetical_goal_overlays(b,n,p,q,laws,targets=targets,proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method=method,evidence='witness')
        assert not x.complete and not x.outcomes and not x.current_goals and x.reason=='noncanonical_actual_fact_type'
    z=minimal_hypothetical_completion(b,n,p,q,laws,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method='symbolic')
    assert not z.complete and z.reason=='noncanonical_actual_fact_type'
    # Touched unreachable functional slot is a current strict overlay read.
    w,q,laws=regular_fixture(h,6,[],direction='right',seed=False,guarded=True,guards=((3,'yes'),));p=pin(b,w,laws);n=spoof_fact(h,w,'f0','source','fake-guard-source');ps=(Proposal('touch','x3','g','no'),)
    z=minimal_hypothetical_conflicts(b,n,p,q,laws,target='x5',proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method='projected')
    assert not z.complete and z.reason=='noncanonical_actual_fact_type'


def test_local_guard_not_hostile_hidden_index_integrity(hc):
    h,b=hc;w,q,laws=regular_fixture(h,6,[(0,1)],direction='right',seed=False,extra=(('x1','reach','x5','actual-seed'),))
    p=pin(b,w,laws);a=certified_regular_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL);assert a.complete and any(x.object=='x5' for x in a.result.values)
    n=spoof_fact(h,w,'f0','subject','x5');assert n.lookup(S,'x0','edge')==() and n.lookup(S,'x5','edge')
    # Deliberately retain negative: a bounded local query cannot determine an
    # absent displaced row whose canonical Map.version has been spoofed by
    # a malformed constructor. Requires trustworthy upstream Map ingress or
    # separately bounded trusted admission, not a local second database.
    z=certified_regular_read(b,n,p,q,laws,total_work_units=1000000,budget=FULL)
    assert z.complete and z.status=='unknown' and z.result.values==()
    assert not z.execution_permitted and not z.write_permitted

def test_narrow_and_continuation_local_read_same_source_guard(hc):
    from .right_recursive_continuation import issue_right_continuation
    h,b=hc;w,q,laws=regular_fixture(h,6,[(0,1)],direction='right',seed=True)
    p=pin(b,w,laws);c=certified_linear_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL);assert c.complete
    n=spoof_fact(h,w,'f0','source','foreign-label');z=certified_linear_read(b,n,p,q,laws,total_work_units=1000000,budget=FULL)
    assert not z.complete and z.reason=='noncanonical_actual_fact_type'
    t=object();issue=issue_right_continuation(b,n,p,q,laws,token=t,total_work_units=65536,admission_budget=16384,verification_reserve=16384,budget=FULL)
    assert issue.session is not None
    a=issue.session.advance_final(n,token=t,budget=65536)
    assert not a.complete and a.result is None and a.status=='refused' and a.reason=='noncanonical_actual_fact_type'
