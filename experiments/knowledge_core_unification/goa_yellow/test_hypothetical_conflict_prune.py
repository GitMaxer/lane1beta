"""Current exact conflict cut pruning of valid finite completion families."""
import os
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .regular_hypothetical import Proposal
from .hypothetical_conflict_prune import joint_hypothetical_conflicts_and_completion
from .benchmark_hypothetical_oracle import exhaustive_oracle
from .benchmark_hypothetical_conflict_oracle import brute_minimal_conflicts

def dense(c,n,reg='touched_chain'):
    roles=tuple(c.Role(x,'T','T',False) for x in ('h0','h1','h2','h3','edge','t'))+(c.Role('g','T','Flag',True),c.Role('g2','T','Flag',True))
    entities={'a':'T','b':'T','target':'T','yes':'Flag','no':'Flag'}
    facts=[c.Fact('actual-invalid-terminal',S,'a','h2','target','actual-terminal'),c.Fact('actual-valid-terminal',S,'b','h3','target','actual-good-terminal')]
    laws=(c.Law('g-yes-step',('h1',),'h0',guard=('g','yes')),c.Law('g-no-step',('h2',),'h1',guard=('g','no')),
          c.Law('fold-cycle',('h0',),'h2'),c.Law('alternative',('edge','h3'),'h0'),
          c.Law('terminal',('t',),'h3'))
    a=(n-1)//2;d=n-1-a
    ps=[Proposal(f'yes{i}','a','g','yes') for i in range(a)]+[Proposal(f'no{i}','a','g','no') for i in range(d)]+[Proposal('valid-route','a','edge','b')]
    return c.Map(entities,roles,tuple(facts)),Query('a','h0'),laws,'target',tuple(ps)

@pytest.fixture(scope='module')
def hc():
    path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('requires pinned actual HKB')
    h=load_core(path);return h,bind_hkb_read(h.read)

def test_dense_joint_conflict_prune_exact_control(hc):
    c,b=hc;w,q,laws,t,ps=dense(c,9)
    pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    def solve(mode,cap=1000000):
        return joint_hypothetical_conflicts_and_completion(b,w,pin,q,laws,target=t,proposals=ps,declared_universe=True,total_work_units=cap,budget=FULL,method=mode)
    a=solve('pruned');z=solve('separate')
    assert a.complete and z.complete
    assert a.conflicts.incompatible==z.conflicts.incompatible
    assert a.plans==z.plans and a.pruned_masks>0
    assert {frozenset(p.proposal_ids) for p in a.plans}==exhaustive_oracle(w,q,laws,t,ps)=={frozenset({'valid-route'})}
    assert {frozenset(p.proposal_ids) for p in a.conflicts.incompatible}==brute_minimal_conflicts(w,q,laws,ps)
    for cap in (0,1,16,a.work//2,a.work-1):
        x=solve('pruned',cap)
        assert not x.complete and x.conflicts is None and not x.plans and x.work<=cap
    assert solve('pruned',a.work).complete

def test_joint_independent_strong_branch_replay_and_typed_transfer(hc):
    from .benchmark_hypothetical_conflict_prune_transfer import make
    from .hypothetical_conflict_prune import verify_joint_hypothetical_diagnostic
    c,b=hc
    for reg in ('typed_cycle','typed_reachable','typed_none'):
        w,q,laws,t,ps,bad,good=make(c,9,reg,49171)
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        r=joint_hypothetical_conflicts_and_completion(b,w,pin,q,laws,target=t,proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL)
        assert r.complete and {frozenset(x.proposal_ids) for x in r.conflicts.incompatible}==bad and {frozenset(x.proposal_ids) for x in r.plans}==good
        v=verify_joint_hypothetical_diagnostic(b,w,pin,q,laws,r,target=t,proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method='separate_branch')
        assert v.ok
