"""Fresh actual HKB minimal source-exclusion cuts vs exact batched exhaustive."""
import argparse,json,random
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_nested_reasoning import FULL,VERIFY
from .benchmark_nested_catalog_prefix import CB
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .proofs import Query
from .nested_source_cuts import minimal_source_cuts,CutBudget
from .test_nested_source_cuts import IB,brute_footprints,brute_cuts
S='scope'
def fixture(core,seed,branches,choices,regime,heads=2):
    rng=random.Random(seed);types={'a':'T','z':'T','yes':'T'}|{f'b{i}':'T' for i in range(branches)}
    roles=[core.Role('h','T','T',False),core.Role('g','T','T',True),core.Role('u','T','T',True)]
    rows=[('a','h','z',f'head{i}') for i in range(heads)];laws=[]
    if regime=='guarded':rows.append(('a','g','yes','guard'))
    for i in range(branches):
        p=f'p{i}';q=f'q{i}';mid=f'm{i}'
        roles.extend(core.Role(x,'T','T',True) for x in (p,q,mid))
        for j in range(choices):
            g=f'p{i}_{j}' if regime=='disjoint' else f's{(i+j)%max(2,branches)}'
            rows.append(('a',p,f'b{i}',g))
        for j in range(choices):
            g=f'q{i}_{j}' if regime=='disjoint' else f's{(i+j+1)%max(2,branches)}'
            if regime=='overlap' and j==0:g='shared'
            rows.append((f'b{i}',q,'z',g))
        guard=('g','yes') if regime=='guarded' else None
        fit=('fit',) if regime in ('guarded','overlap') else ((f'fit{i%2}',) if seed%3==0 else ())
        laws.extend((core.Law(f'inner{i}',(p,q),mid,sources=fit,guard=guard),core.Law(f'outer{i}',(mid,),'h',sources=fit)))
    # Opaque actual grouping collisions and pairwise repetitions.
    if seed%4==0 and rows:rows.append(('a','p0','b0','head0'))
    # Randomly duplicate an already extensional row's group (must not count
    # as a new independent source).
    if seed%2 and rows:rows.append(rng.choice(rows))
    facts=tuple(core.Fact(f'f{i}',S,*row) for i,row in enumerate(rows));return core.Map(types,tuple(roles),facts),Query('a','h'),tuple(laws)
def args(b,w,q,laws):
    p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=CB);c=issue_law_catalog(b,w,laws,p,CB);assert c.catalog is not None
    return dict(binding=b,catalog=c.catalog,pin=p,laws=laws,catalog_budget=CB,nested_budget=FULL,verification_budget=VERIFY,independence_budget=IB),pc+c.work_units
def solve(w,q,kw,cap,method,**extra):return minimal_source_cuts(w,q,target='z',total_work_units=cap,method=method,**kw,**extra)
def run(core):
    b=bind_hkb_read(core.read);errors=[];small=[];large=[]
    for i in range(48):
        regime=('guarded','overlap','disjoint')[i%3];w,q,l=fixture(core,303000+i,1+i%3,1+i%2,regime,1+i%2)
        kw,common=args(b,w,q,l);protected=tuple(f'head{j}' for j in range(1+i%2)) if i%4==0 else ();excluded=('shared',) if i%5==0 else ();pair=i%7==0
        head='head0' if i%6==0 else None;budget=CutBudget(max_cut_size=2+i%2)
        extra=dict(cut_budget=budget,protected_groups=protected,caller_exclusions=excluded,pairwise_distinct_leaves=pair,head_group=head)
        fp=brute_footprints(w,q,l,target='z',excluded=excluded,protected=protected,head_group=head,pairwise=pair);expect=brute_cuts(fp,budget.max_cut_size)
        a=solve(w,q,kw,1000000,'symbolic',**extra);c=solve(w,q,kw,1000000,'exhaustive',**extra)
        if not a.complete or not c.complete or {frozenset(x.groups) for x in a.cuts}!=expect or {frozenset(x.groups) for x in c.cuts}!=expect or set(map(frozenset,a.footprints))!=fp:errors.append((i,'small',a.status,a.reason,c.status,c.reason))
        small.append(dict(i=i,regime=regime,footprints=len(fp),cuts=len(expect),sym=a.work,exhaustive=c.work,common=common,sym_requests=a.requalifications,exhaustive_requests=c.requalifications,status=a.status))
    caps=(8192,32768,131072,524288,1000000);pooled={cap:{'symbolic':0,'exhaustive':0} for cap in caps}
    for i in range(24):
        regime=('guarded','overlap','disjoint')[i%3];n=(4,8,12,16)[(i//3)%4];choices=2 if i%2 else 1;w,q,l=fixture(core,304000+i,n,choices,regime,heads=2)
        kw,common=args(b,w,q,l);budget=CutBudget(max_cut_size=2,max_groups=256,max_footprints=16384,max_cuts=8192,max_states=262144,max_requalifications=4096)
        extra=dict(cut_budget=budget,protected_groups=('head0','head1') if i%2 else (),pairwise_distinct_leaves=False)
        # Exact independent oracle even for large source universe uses brute
        # proof footprints; bounded cardinality2 keeps exhaustive cut oracle small.
        fp=brute_footprints(w,q,l,target='z',protected=extra['protected_groups']);expect=brute_cuts(fp,budget.max_cut_size)
        row=dict(i=i,regime=regime,n=n,choices=choices,footprints=len(fp),cuts=len(expect),common=common)
        for method in ('symbolic','exhaustive'):
            for cap in caps:
                if common>cap:continue
                a=solve(w,q,kw,cap-common,method,**extra)
                if a.work+common>cap or (a.complete and ({frozenset(x.groups) for x in a.cuts}!=expect or (method=='symbolic' and set(map(frozenset,a.footprints))!=fp))):errors.append((i,method,cap,a.status,a.reason))
                pooled[cap][method]+=a.complete
                if cap==caps[-1]:row[method]=dict(work=a.work,complete=a.complete,requests=a.requalifications,status=a.status,reason=a.reason,alt_work=a.alternative_work,dual_work=a.dual_work,verification=a.requalification_work)
        large.append(row)
    paired=[r for r in large if r['symbolic']['complete'] and r['exhaustive']['complete']]
    return dict(small=small,large=large,summary=dict(errors=errors,small_n=len(small),small_symbolic=sum(r['sym'] for r in small),small_exhaustive=sum(r['exhaustive'] for r in small),small_symbolic_wins=sum(r['sym']<r['exhaustive'] for r in small),small_sym_checks=sum(r['sym_requests'] for r in small),small_exhaustive_checks=sum(r['exhaustive_requests'] for r in small),small_median=median(r['sym']/r['exhaustive'] for r in small),large_n=len(large),paired=len(paired),paired_median=median(r['symbolic']['work']/r['exhaustive']['work'] for r in paired) if paired else None,pooled={str(k):v for k,v in pooled.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
