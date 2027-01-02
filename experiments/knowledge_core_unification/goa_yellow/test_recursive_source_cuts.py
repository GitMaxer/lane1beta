import os
from pathlib import Path
from dataclasses import replace
from itertools import combinations
from collections import defaultdict
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL
from .benchmark_nested_catalog_prefix import CB
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_source_cuts import recursive_source_cuts,RecursiveSourceBudget
from .nested_source_cuts import CutBudget
from .test_nested_source_cuts import brute_cuts
S='scope'
SB=RecursiveSourceBudget(max_groups=1024,max_states=262144,max_nodes=131072,max_rounds=32768)
@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)
def make(core,*,cycle=True,seed=True,fit=True,conflict=False,guard=False,head=True):
    types={x:'T' for x in ('a','b','c','d','yes','no')}
    roles=(core.Role('h','T','T',False),core.Role('step','T','T',False),core.Role('edge','T','T',False),core.Role('g','T','T',True),core.Role('base','T','T',True))
    rows=[('a','edge','b','e1'),('b','edge','c','e2'),('a','edge','c','direct')]
    if cycle:rows.append(('c','edge','a','cycle'))
    if head:rows.extend((('a','h','c','head1'),('a','h','c','head2')))
    if guard:rows.extend(('a','g','yes',g) for g in ('guard1','guard2'))
    if conflict:rows.extend((('a','base','b','b1'),('a','base','c','b2')))
    if seed:rows.extend((('a','base','a','seed1'),('a','base','a','seed2')))
    w=core.Map(types,roles,tuple(core.Fact(f'f{i}',S,*row) for i,row in enumerate(rows)))
    laws=(core.Law('fold',('step',),'h',sources=('fit1',) if fit else ()),core.Law('advance',('h','edge'),'step',guard=('g','yes') if guard else None,sources=('fit2',) if fit else ()),core.Law('ground',('base',),'h',sources=('fit1',) if fit else ()))
    if seed:laws+=(core.Law('direct',('edge',),'h',sources=('fit1',) if fit else ()),)
    return w,Query('a','h'),laws
def run(core,w,q,laws,cap=1000000,**kw):
    binding=bind_hkb_read(core.read);p,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S,budget=CB)
    return recursive_source_cuts(binding,w,p,q,laws,target='c',total_work_units=cap,recursive_budget=FULL,source_budget=SB,catalog_budget=CB,**kw)
def brute_recursive(w,q,laws,target='c',excluded=(),protected=(),head_group=None,pairwise=False):
    """Independent literal full source-set fixed point over actual finite Map.
    No antichain pruning, no demanded-slot restriction, no rank producer."""
    table=defaultdict(set);obs=defaultdict(list);ex=set(excluded)
    for row in w.facts:
        if row.scope!=S:continue
        obs[row.subject,row.role].append(row)
        if row.source not in ex and (row.subject,row.role,row.obj)!=(q.subject,q.predicate,target):table[row.subject,row.role].add((row.obj,frozenset((row.source,)),frozenset(),False))
    for _ in range(1000):
        additions=defaultdict(set)
        for l in laws:
            f0=frozenset(l.sources)
            if f0&ex:continue
            for a,k in w.entities.items():
                if k!=w.schema[l.head].domain:continue
                if l.guard:
                    gp,gv=l.guard;front={(a,frozenset((r.source,)),f0) for r in obs[a,gp] if r.obj==gv and r.source not in ex|f0}
                else:front={(a,frozenset(),f0)}
                for p in l.path:
                    nxt=set()
                    for obj,ls,fs in front:
                        for target2,u,v,_ in table[obj,p]:
                            if (pairwise and ls&u) or (ls|u)&(fs|v):continue
                            nxt.add((target2,ls|u,fs|v))
                    front=nxt
                additions[a,l.head].update((o,l,f,True) for o,l,f in front)
        changed=False
        for key,rs in additions.items():
            n=len(table[key]);table[key].update(rs);changed|=len(table[key])!=n
        if not changed:break
        if sum(map(len,table.values()))>100000:raise AssertionError('oracle state cap')
    else:raise AssertionError('oracle round cap')
    fp=set()
    for row in obs[q.subject,q.predicate]:
        if row.obj!=target or row.source in ex or (head_group is not None and row.source!=head_group):continue
        for obj,l,f,cond in table[q.subject,q.predicate]:
            if cond and obj==target and row.source not in l|f:fp.add(frozenset((l|f|{row.source})-set(protected)))
    return {f for f in fp if not any(g<f for g in fp)}
def test_recursive_source_cut_exact_oracle(core):
    w,q,laws=make(core);b=CutBudget(max_cut_size=2)
    for kw in ({},{'protected_groups':('head1','head2')},{'head_group':'head1'},{'caller_exclusions':('direct',)},{'pairwise':True}):
        r=run(core,w,q,laws,cut_budget=b,**kw);assert r.complete,(r.status,r.reason)
        expected=brute_recursive(w,q,laws,excluded=kw.get('caller_exclusions',()),protected=kw.get('protected_groups',()),head_group=kw.get('head_group'),pairwise=kw.get('pairwise',False))
        assert set(map(frozenset,r.footprints))==expected
        assert {frozenset(x.groups) for x in r.cuts}==brute_cuts(expected,b.max_cut_size)
        assert r.rank_nodes_verified>0
def test_cycle_no_self_support_and_external_retraction(core):
    w,q,laws=make(core,seed=False,fit=False)
    # Head observed alone cannot be a conditional self-proof without a
    # grounded edge path under exclusions. Excluding all external edge
    # groups leaves the actual observed head untouched.
    r=run(core,w,q,laws,caller_exclusions=('e1','e2','direct','cycle'));assert r.complete and r.status=='no_eligible_conditional' and not r.cuts
    w,q,laws=make(core,seed=True,fit=False);a=run(core,w,q,laws,cut_budget=CutBudget(max_cut_size=2));assert a.complete
    nw=w.revise(retract=tuple(x.key for x in w.facts if x.role in ('edge','base')))
    r=run(core,nw,q,laws);assert r.complete and r.status=='no_eligible_conditional'
def test_current_conflict_stale_and_protected(core):
    w,q,laws=make(core,conflict=True);x=run(core,w,q,laws,caller_exclusions=('b1','b2'));assert not x.complete and not x.cuts
    w,q,laws=make(core);fitted=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    nw=w.revise(add=(core.Fact('new',S,'a','edge','b','external'),));x=run(core,nw,q,fitted);assert not x.complete and not x.cuts
    gs=tuple(sorted({f.source for f in w.facts}|{g for l in laws for g in l.sources}));x=run(core,w,q,laws,protected_groups=gs);assert x.complete and x.status=='no_cut_protected'
def test_exhaustive_and_cap_boundary(core):
    w,q,laws=make(core,fit=False,cycle=False);b=CutBudget(max_cut_size=1)
    a=run(core,w,q,laws,cut_budget=b);c=run(core,w,q,laws,cut_budget=b,method='exhaustive')
    assert a.complete and c.complete and {x.groups for x in a.cuts}=={x.groups for x in c.cuts}
    for cap in (0,1,100,1000,a.work-1):
        x=run(core,w,q,laws,cap=cap,cut_budget=b);assert not x.complete and not x.cuts and x.work<=cap
    assert run(core,w,q,laws,cap=a.work,cut_budget=b).complete

def test_pure_identity_scc_cannot_launder_observed_target(core):
    types={'a':'T','c':'T'};roles=(core.Role('h','T','T',False),core.Role('step','T','T',False))
    w=core.Map(types,roles,(core.Fact('h1',S,'a','h','c','head1'),core.Fact('h2',S,'a','h','c','head2')))
    laws=(core.Law('fold',('step',),'h'),core.Law('unfold',('h',),'step'))
    r=run(core,w,Query('a','h'),laws);assert r.complete and r.status=='no_eligible_conditional' and not r.cuts
    # Actual distinct observed step claim is a valid independent ground.
    nw=w.revise(add=(core.Fact('external-ground',S,'a','step','c','independent'),))
    r=run(core,nw,Query('a','h'),laws);assert r.complete and r.status=='minimal_cuts' and r.cuts

def test_implicit_counterexamples_exact_but_not_full_family(core):
    w,q,laws=make(core,fit=False);cb=CutBudget(max_cut_size=2)
    a=run(core,w,q,laws,cut_budget=cb);r=run(core,w,q,laws,cut_budget=cb,method='implicit')
    assert a.complete and r.complete and {x.groups for x in a.cuts}=={x.groups for x in r.cuts}
    assert a.footprint_family_complete and not r.footprint_family_complete and not r.footprints and r.counterexample_footprints
    fp=brute_recursive(w,q,laws);assert all(any(f<=frozenset(c) for f in fp) for c in r.counterexample_footprints)
    # Every current cut and immediate subset uses independently current
    # positive/negative requalification in both methods.
    for c in r.cuts:
        for g,foot in c.minimality:assert set(c.groups)&set(foot)=={g}

def test_current_implicit_cut_omission_replay(core):
    from .recursive_source_cuts import verify_recursive_source_cuts
    w,q,laws=make(core,fit=False);b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=CB)
    kw=dict(total_work_units=1000000,recursive_budget=FULL,source_budget=SB,catalog_budget=CB,cut_budget=CutBudget(max_cut_size=2))
    r=recursive_source_cuts(b,w,p,q,laws,target='c',method='implicit',**kw);assert r.complete and r.cuts
    assert verify_recursive_source_cuts(b,w,p,q,laws,r,**kw).ok
    assert not verify_recursive_source_cuts(b,w,p,q,laws,replace(r,cuts=r.cuts[:-1]),**kw).ok
    assert not verify_recursive_source_cuts(b,w,p,q,laws,replace(r,footprint_family_complete=True),**kw).ok
