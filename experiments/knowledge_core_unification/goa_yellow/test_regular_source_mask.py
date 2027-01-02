import os
from pathlib import Path
from dataclasses import replace
from itertools import combinations
from collections import defaultdict
import pytest
from .benchmark_proofs_hkb import load_core
from .benchmark_regular_recursive import mixed as right_mixed
from .benchmark_left_regular import mixed as left_mixed
from .benchmark_recursive_source_cuts import args,solve,chain
from .benchmark_recursive_cut_implicit_transfer import fixture as layered
from .test_recursive_source_cuts import make,run
from .nested_source_cuts import CutBudget
from .proofs import Query
from .hkb_direct import bind_hkb_read
S='scope'
@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)
def add_head(core,w,q,laws,seed):
    values=sorted(x for x,k in w.entities.items() if k==w.schema[q.predicate].target);target=values[seed%len(values)]
    f=(core.Fact('external-head0',S,q.subject,q.predicate,target,'headX'),core.Fact('external-head1',S,q.subject,q.predicate,target,'headY'))
    w=w.revise(add=f);fit=('e0',) if seed%3==0 else ()
    return w,q,tuple(replace(l,sources=fit) for l in laws),target
def exact_oracle(w,q,laws,target,protected=(),max_size=2,excluded=(),head_group=None):
    """Independent literal global Boolean closure for uniform fit, no pairwise.
    No regular grammar/product-state or antichain implementation reused."""
    groups=sorted(({r.source for r in w.facts if r.scope==S}|{g for l in laws for g in l.sources})-set(protected)-set(excluded));common=set(laws[0].sources);heads={r.source for r in w.lookup(S,q.subject,q.predicate) if r.obj==target and (head_group is None or r.source==head_group)}
    def support(mask):
        cut=set(mask)|set(excluded)
        if common&cut:return False
        for g in heads-cut-common:
            blocked=cut|common|{g};obs=defaultdict(set)
            for r in w.facts:
                if r.scope==S and r.source not in blocked and (r.subject,r.role,r.obj)!=(q.subject,q.predicate,target):obs[r.subject,r.role].add(r.obj)
            table={k:set(v) for k,v in obs.items()}
            for _ in range(1000):
                add=defaultdict(set)
                for l in laws:
                    role=w.schema[l.head]
                    for a,k in w.entities.items():
                        if k!=role.domain or (l.guard and l.guard[1] not in obs[a,l.guard[0]]):continue
                        front={a}
                        for pred in l.path:front={t for v in front for t in table.get((v,pred),())}
                        add[a,l.head].update(front)
                changed=False
                for key,vals in add.items():
                    old=table.setdefault(key,set());new=vals-old;old.update(new);changed|=bool(new)
                if target in table.get((q.subject,q.predicate),set()):return True
                if not changed:break
            else:raise AssertionError('oracle round limit')
        return False
    if not support(()):return 'no_eligible_conditional',set()
    cuts=set()
    for n in range(1,min(max_size,len(groups))+1):
        for a in combinations(groups,n):
            c=frozenset(a)
            if not any(x<c for x in cuts) and not support(c):cuts.add(c)
    return 'minimal_cuts' if cuts else 'no_cut_within_bound',cuts

def test_fresh_mixed_typed_actual_oracle(core):
    b=bind_hkb_read(core.read);checks=0
    for i in range(24):
        fixture=left_mixed if i%2 else right_mixed;w,q,l=fixture(core,312000+i);w,q,l,target=add_head(core,w,q,l,312000+i)
        kw,_=args(b,w,q,l,target);cb=CutBudget(max_cut_size=1,max_groups=256)
        extra=dict(cut_budget=cb,protected_groups=('headX','headY') if i%3==0 else (),caller_exclusions=('e2',) if i%5==0 else ())
        ex=exact_oracle(w,q,l,target,max_size=1,protected=extra['protected_groups'],excluded=extra['caller_exclusions'])[1]
        a=solve(kw,1000000,'implicit',linear_mode='auto',**extra);g=solve(kw,1000000,'implicit',**extra)
        assert a.complete and g.complete,(i,a.status,a.reason,g.status,g.reason)
        assert {frozenset(x.groups) for x in a.cuts}=={frozenset(x.groups) for x in g.cuts}==ex
        assert a.mask_specialization.startswith('left' if i%2 else 'right') or a.mask_specialization=='right_regular_fixed_fit' # both orientation unary-only
        checks+=a.specialized_checks
    assert checks>0

def test_strict_admission_and_target_seed(core):
    b=bind_hkb_read(core.read);w,q,l=make(core,fit=False);kw=run(core,w,q,l,linear_mode='auto',method='implicit',cut_budget=CutBudget(max_cut_size=2))
    assert kw.complete and kw.mask_specialization=='left_regular_fixed_fit' and kw.specialized_checks
    r=run(core,w,q,l,linear_mode='auto',pairwise=True,method='implicit');assert r.complete and r.mask_specialization=='none'
    w,q,l=make(core,fit=True);r=run(core,w,q,l,linear_mode='auto',method='implicit');assert r.complete and r.mask_specialization=='none'
    w,q,l,target=layered(core,315001,3,2,'shared','mixed',False,False);kw,_=args(b,w,q,l,target)
    r=solve(kw,1000000,'implicit',linear_mode='auto',cut_budget=CutBudget(max_cut_size=1));assert r.complete and r.mask_specialization=='none'
    types={'a':'T','c':'T'};roles=(core.Role('h','T','T',False),core.Role('step','T','T',False))
    w=core.Map(types,roles,(core.Fact('h1',S,'a','h','c','head1'),core.Fact('h2',S,'a','h','c','head2')))
    l=(core.Law('fold',('step',),'h'),core.Law('unfold',('h',),'step'));r=run(core,w,Query('a','h'),l,method='implicit',linear_mode='auto')
    assert r.complete and r.status=='no_eligible_conditional' and r.specialized_checks==2

def test_guard_source_fit_and_actual_rank(core):
    from .proofs import Query
    # Explicit two-hop right prefix and terminal path; source alternatives
    # on observed guard and actual head groups must not be collapsed wrongly.
    types={x:'T' for x in ('a','b','c','d','yes','no')};roles=tuple(core.Role(p,'T','T',False) for p in ('h','step','p','q','end'))+(core.Role('g','T','T',True),)
    rows=[('a','p','b','p'),('b','q','c','q'),('c','end','d','end'),('a','g','yes','g0'),('a','g','yes','g1'),('a','h','d','head0'),('a','h','d','head1')]
    w=core.Map(types,roles,tuple(core.Fact(f'f{i}',S,*row) for i,row in enumerate(rows)));l=(core.Law('fold',('p','q','step'),'h',guard=('g','yes'),sources=('fit',)),core.Law('cycle',('h',),'step',sources=('fit',)),core.Law('terminal',('end',),'step',sources=('fit',)))
    b=bind_hkb_read(core.read);kw,_=args(b,w,Query('a','h'),l,'d')
    for m in ('implicit','exhaustive'):
        x=solve(kw,1000000,m,linear_mode='auto',cut_budget=CutBudget(max_cut_size=2),protected_groups=('head0','head1'))
        exp=exact_oracle(w,Query('a','h'),l,'d',protected=('head0','head1'))[1]
        assert x.complete and x.mask_specialization=='right_regular_fixed_fit' and x.rank_nodes_verified and {frozenset(c.groups) for c in x.cuts}==exp

def test_auto_hard_cap(core):
    b=bind_hkb_read(core.read);w,q,l,target=chain(core,4,'shared','right',True);kw,_=args(b,w,q,l,target);cb=CutBudget(max_cut_size=2)
    a=solve(kw,1000000,'implicit',linear_mode='auto',cut_budget=cb);assert a.complete
    for cap in (0,100,1000,a.work-1):
        r=solve(kw,cap,'implicit',linear_mode='auto',cut_budget=cb);assert not r.complete and not r.cuts and r.work<=cap
    assert solve(kw,a.work,'implicit',linear_mode='auto',cut_budget=cb).complete
