import os
from pathlib import Path
from dataclasses import replace
from itertools import combinations
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_nested_reasoning import FULL,VERIFY
from .benchmark_nested_catalog_prefix import CB
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .proofs import Query
from .nested_source_cuts import minimal_source_cuts,CutBudget,_Meter,_berge,_branch
from .nested_source_independence import IndependenceBudget
S='scope'
IB=IndependenceBudget(max_groups=1024,max_states_per_bucket=4096,max_states=65536,max_relation_states=8192,max_nodes=65536,max_head_groups=1024,max_witness_nodes=65536)
@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)
def make(core,*,fit=True,conflict=False,unobserved=False,unsafe=False):
    types={x:'T' for x in ('a','b','c','d','e','yes','no')};roles=tuple(core.Role(p,'T','T',True) for p in ('p','q','m','h','g','alt'))
    rows=[('a','p','b','p1'),('a','p','b','p2'),('b','q','c','q1'),('a','g','yes','guard'),('a','alt','c','alt')]
    if not unobserved:rows.extend((('a','h','c','head1'),('a','h','c','head2')))
    if unsafe:rows=[(a,p,b,'head1' if p in ('p','q','alt') else g) for a,p,b,g in rows if g!='head2']
    if conflict:rows.append(('a','p','d','conflict'))
    w=core.Map(types,roles,tuple(core.Fact(f'f{i}',S,*x) for i,x in enumerate(rows)))
    laws=(core.Law('inner',('p','q'),'m',guard=('g','yes'),sources=('fit1',) if fit else ()),core.Law('outer',('m',),'h',sources=('fit2',) if fit else ()),core.Law('alternative',('alt',),'h',sources=('fit2',) if fit else ()))
    return w,Query('a','h'),laws
def run(core,w,q,laws,cap=1000000,**kw):
    binding=bind_hkb_read(core.read);p,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S,budget=CB);c=issue_law_catalog(binding,w,laws,p,CB).catalog
    return minimal_source_cuts(w,q,target='c',binding=binding,catalog=c,pin=p,laws=laws,total_work_units=cap,catalog_budget=CB,nested_budget=FULL,verification_budget=VERIFY,independence_budget=IB,**kw)
def brute_footprints(w,q,laws,target='c',excluded=(),protected=(),head_group=None,pairwise=False):
    """Independent literal proof-tree enumeration without mask dominance."""
    def walk(a,p):
        out=[(r.obj,(r.source,),frozenset(),False) for r in w.lookup(S,a,p)]
        for law in laws:
            if law.head!=p:continue
            if law.guard:
                g,v=law.guard;front=[(a,(r.source,),frozenset(law.sources)) for r in w.lookup(S,a,g) if r.obj==v]
            else:front=[(a,(),frozenset(law.sources))]
            for pred in law.path:
                front=[(obj,left+right,f|g) for x,left,f in front for obj,right,g,_ in walk(x,pred)]
            out.extend((obj,leaf,fit,True) for obj,leaf,fit in front)
        return out
    out=set()
    for r in w.lookup(S,q.subject,q.predicate):
        if r.obj!=target or (head_group is not None and r.source!=head_group):continue
        for obj,leaves,fit,cond in walk(q.subject,q.predicate):
            l=set(leaves)
            if cond and obj==target and r.source not in l|fit and not l&fit and not (l|fit|{r.source})&set(excluded) and (not pairwise or len(leaves)==len(l)):
                out.add(frozenset((l|fit|{r.source})-set(protected)))
    return {f for f in out if not any(g<f for g in out)}
def brute_cuts(fp,cap):
    if not fp:return set()
    uni=sorted(set().union(*fp));out=set()
    for n in range(1,min(cap,len(uni))+1):
        for xs in combinations(uni,n):
            x=frozenset(xs)
            if all(x&f for f in fp) and not any(y<x for y in out):out.add(x)
    return out
def test_symbolic_exact_nested_competing_footprints(core):
    w,q,laws=make(core);b=CutBudget(max_cut_size=3)
    for kwargs in ({},{'protected_groups':('head1','head2')},{'head_group':'head1'},{'caller_exclusions':('p2',)},{'pairwise_distinct_leaves':True}):
        r=run(core,w,q,laws,cut_budget=b,**kwargs);assert r.complete,(r.status,r.reason)
        expected=brute_footprints(w,q,laws,excluded=kwargs.get('caller_exclusions',()),protected=kwargs.get('protected_groups',()),head_group=kwargs.get('head_group'),pairwise=kwargs.get('pairwise_distinct_leaves',False))
        assert set(map(frozenset,r.footprints))==expected
        assert {frozenset(x.groups) for x in r.cuts}==brute_cuts(expected,b.max_cut_size)
        for x in r.cuts:
            for removed,foot in x.minimality:assert set(foot)&set(x.groups)=={removed}
def test_exhaustive_control_and_unknown_conflict(core):
    w,q,laws=make(core,fit=False);b=CutBudget(max_cut_size=2)
    a=run(core,w,q,laws,cut_budget=b);c=run(core,w,q,laws,cut_budget=b,method='exhaustive')
    assert a.complete and c.complete and {x.groups for x in a.cuts}=={x.groups for x in c.cuts}
    for params,want in (({'conflict':True},'unqualified'),({'unobserved':True},'unobserved_conditional_head'),({'unsafe':True},'no_eligible_conditional')):
        w,q,l=make(core,**params);r=run(core,w,q,l);assert r.status==want and not r.cuts
def test_protected_and_stale_fit(core):
    w,q,laws=make(core);allgroups=tuple(sorted({f.source for f in w.facts}|{s for l in laws for s in l.sources}))
    r=run(core,w,q,laws,protected_groups=allgroups);assert r.complete and r.status=='no_cut_protected' and not r.cuts
    fitted=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
    nw=w.revise(add=(core.Fact('new',S,'a','p','b','external'),));r=run(core,nw,q,fitted);assert not r.complete and not r.cuts
def test_dual_exact_random_brute_and_budget(core):
    import random
    rng=random.Random(301003);b=CutBudget(max_cut_size=3)
    for i in range(100):
        es={rng.randrange(1,1<<6) for _ in range(rng.randrange(1,8))}
        a,_=_berge(es,b,_Meter(1000000));c,_=_branch(es,b,_Meter(1000000))
        fp={frozenset(j for j in range(6) if e>>j&1) for e in es};ex={sum(1<<j for j in x) for x in brute_cuts(fp,b.max_cut_size)}
        assert a==c==ex
    w,q,laws=make(core,fit=False);a=run(core,w,q,laws,cut_budget=CutBudget(max_cut_size=1));assert a.complete
    for cap in (0,1,100,1000,a.work-1):
        x=run(core,w,q,laws,cap=cap,cut_budget=CutBudget(max_cut_size=1));assert not x.complete and not x.cuts and x.work<=cap
    assert run(core,w,q,laws,cap=a.work,cut_budget=CutBudget(max_cut_size=1)).complete

def test_external_cut_receipt_omission_or_forgery(core):
    from .nested_source_cuts import verify_minimal_cuts
    w,q,laws=make(core,fit=False);b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=CB);c=issue_law_catalog(b,w,laws,p,CB).catalog
    kw=dict(binding=b,catalog=c,pin=p,laws=laws,total_work_units=1000000,catalog_budget=CB,nested_budget=FULL,verification_budget=VERIFY,independence_budget=IB,cut_budget=CutBudget(max_cut_size=2))
    r=minimal_source_cuts(w,q,target='c',**kw);assert r.complete and r.cuts
    assert verify_minimal_cuts(w,q,r,**kw).ok
    assert not verify_minimal_cuts(w,q,replace(r,cuts=r.cuts[:-1]),**kw).ok
    assert not verify_minimal_cuts(w,q,replace(r,footprints=r.footprints[:-1]),**kw).ok
