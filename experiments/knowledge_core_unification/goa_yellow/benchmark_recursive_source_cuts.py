"""Fresh actual recursive source cuts, independent finite mask oracle + strong control."""
import argparse,json,random
from pathlib import Path
from statistics import median
from itertools import product
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL
from .benchmark_nested_catalog_prefix import CB
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_source_cuts import recursive_source_cuts
from .nested_source_cuts import CutBudget
from .test_recursive_source_cuts import SB,brute_recursive
from .test_nested_source_cuts import brute_cuts
S='scope'
def small(core,seed):
    rng=random.Random(seed);names=['a','b','c'];types={x:'T' for x in (*names,'yes','no')};roles=tuple(core.Role(p,'T','T',False) for p in ('h','step','p','q','edge'))+(core.Role('g','T','T',True),)
    groups=[f's{i}' for i in range(4)]+['head0','head1'];rows=[('a','h','c','head0'),('a','h','c','head1')]
    for a,p,b in product(names,('p','q','edge','step','h'),names):
        if rng.random()<(.22 if p in ('p','q','edge') else .09):rows.append((a,p,b,rng.choice(groups)))
    # guaranteed extensional ground path in a subset of cases
    if seed%3:rows.extend((('a','edge','b','s0'),('b','edge','c','s1')))
    for a in names:
        if rng.random()<.65:rows.append((a,'g',rng.choice(('yes','no')),rng.choice(groups)))
    if seed%2:rows.append(('a','edge','b','s2'))
    facts=tuple(core.Fact(f'f{i}',S,*row) for i,row in enumerate(rows));w=core.Map(types,roles,facts)
    common=() if seed%2 else ('fit',);variable=seed%3==0
    def fit():return (rng.choice(groups),) if variable and rng.random()<.5 else common
    laws=[core.Law('fold',('step',),'h',sources=fit()),core.Law('advance',('h','edge') if seed%2 else ('edge','h'),'step',guard=('g','yes') if seed%4==0 else None,sources=fit()),core.Law('seed',('edge',),'h',sources=fit())]
    if seed%5==0:laws.append(core.Law('mixed',('p','h','q'),'step',sources=fit()))
    return w,Query('a','h'),tuple(laws),'c'
def chain(core,n,regime,direction,cycle=False):
    types={f'x{i}':'T' for i in range(n)};roles=tuple(core.Role(p,'T','T',False) for p in ('h','step','edge'));rows=[]
    for i in range(n-1):
        for g in ((f'e{i}','common') if regime=='shared' else (f'e{i}a',f'e{i}b')):rows.append((f'x{i}','edge',f'x{i+1}',g))
    if cycle:rows.append((f'x{n-1}','edge','x0','cycle'))
    rows.extend((('x0','h',f'x{n-1}','head0'),('x0','h',f'x{n-1}','head1')))
    w=core.Map(types,roles,tuple(core.Fact(f'f{i}',S,*x) for i,x in enumerate(rows)));laws=(core.Law('fold',('step',),'h'),core.Law('advance',('h','edge') if direction=='left' else ('edge','h'),'step'),core.Law('seed',('edge',),'h'))
    return w,Query('x0','h'),laws,f'x{n-1}'
def args(b,w,q,laws,target):
    p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=CB)
    return dict(binding=b,world=w,pin=p,query=q,laws=laws,target=target,recursive_budget=FULL,source_budget=SB,catalog_budget=CB),pc
def solve(kw,cap,m,**extra):return recursive_source_cuts(**kw,total_work_units=cap,method=m,**extra)
def run(core):
    b=bind_hkb_read(core.read);errors=[];smallrows=[];large=[]
    for i in range(48):
        w,q,laws,target=small(core,307000+i);kw,common=args(b,w,q,laws,target)
        cb=CutBudget(max_cut_size=2);protected=('head0','head1') if i%4==0 else ();excluded=('s0',) if i%6==0 else ();pairwise=i%5==0;head='head0' if i%7==0 else None
        extra=dict(cut_budget=cb,protected_groups=protected,caller_exclusions=excluded,pairwise=pairwise,head_group=head)
        fp=brute_recursive(w,q,laws,target=target,excluded=excluded,protected=protected,head_group=head,pairwise=pairwise);expected=brute_cuts(fp,cb.max_cut_size)
        a=solve(kw,1000000,'symbolic',**extra);c=solve(kw,1000000,'exhaustive',**extra);d=solve(kw,1000000,'implicit',**extra)
        if not a.complete or not c.complete or not d.complete or {frozenset(x.groups) for x in d.cuts}!=expected or d.footprint_family_complete or {frozenset(x.groups) for x in a.cuts}!=expected or {frozenset(x.groups) for x in c.cuts}!=expected or set(map(frozenset,a.footprints))!=fp:errors.append((i,'small',a.status,a.reason,c.status,c.reason))
        smallrows.append(dict(i=i,footprints=len(fp),cuts=len(expected),sym=a.work,exhaustive=c.work,implicit=d.work,common=common,sym_requests=a.requalifications,exhaustive_requests=c.requalifications,implicit_requests=d.requalifications,status=a.status))
    caps=(8192,32768,131072,524288,1000000);pooled={cap:{'symbolic':0,'exhaustive':0,'implicit':0} for cap in caps}
    for i,(regime,direction,n,cycle) in enumerate(product(('shared','disjoint'),('left','right'),(4,6,8,12),(False,True))):
        w,q,laws,target=chain(core,n,regime,direction,cycle);kw,common=args(b,w,q,laws,target);cb=CutBudget(max_cut_size=2,max_groups=256,max_footprints=16384,max_cuts=8192,max_states=262144,max_requalifications=4096)
        # Exact closed form for chain reachability: every grounded walk must
        # cross every forward edge; any optional return cycle adds only groups.
        expected={frozenset(('head0','head1'))}
        if regime=='shared':expected|={frozenset(('common',f'e{j}')) for j in range(n-1)}
        else:expected|={frozenset((f'e{j}a',f'e{j}b')) for j in range(n-1)}
        if n<=6:
            fp=brute_recursive(w,q,laws,target=target);truth=brute_cuts(fp,2)
            if truth!=expected:errors.append((i,'chain_oracle_formula',truth,expected))
        extra=dict(cut_budget=cb)
        row=dict(i=i,regime=regime,direction=direction,n=n,cycle=cycle,cuts=len(expected),common=common)
        for cap in caps:
            for m in ('symbolic','exhaustive','implicit'):
                if common>cap:continue
                a=solve(kw,cap-common,m,**extra)
                if a.work+common>cap or (a.complete and {frozenset(x.groups) for x in a.cuts}!=expected):errors.append((i,m,cap,a.status,a.reason))
                pooled[cap][m]+=a.complete
                if cap==caps[-1]:row[m]=dict(work=a.work,complete=a.complete,requests=a.requalifications,status=a.status,reason=a.reason,rank_nodes=a.rank_nodes_verified,source_states=a.source_states,counterexamples=len(a.counterexample_footprints))
        large.append(row)
    paired=[r for r in large if r['symbolic']['complete'] and r['exhaustive']['complete']]
    return dict(small=smallrows,large=large,summary=dict(errors=errors,small_n=len(smallrows),small_symbolic=sum(r['sym'] for r in smallrows),small_exhaustive=sum(r['exhaustive'] for r in smallrows),small_symbolic_wins=sum(r['sym']<r['exhaustive'] for r in smallrows),small_implicit=sum(r['implicit'] for r in smallrows),small_implicit_wins=sum(r['implicit']<min(r['sym'],r['exhaustive']) for r in smallrows),small_median=median(r['sym']/r['exhaustive'] for r in smallrows),large_n=len(large),paired=len(paired),paired_median=median(r['symbolic']['work']/r['exhaustive']['work'] for r in paired) if paired else None,pooled={str(k):v for k,v in pooled.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
