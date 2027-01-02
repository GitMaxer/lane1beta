"""Fresh nested sibling Cartesian proof/post-fit overlap cut transfer."""
import argparse,json,random
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .proofs import Query
from .nested_source_cuts import CutBudget
from .benchmark_nested_source_cuts import args,solve
from .test_nested_source_cuts import brute_footprints,brute_cuts
S='scope'
def fixture(core,seed,branches,choices):
    rng=random.Random(seed);types={x:'T' for x in ('a','b','c','z','yes','other')};roles=[core.Role(x,'T','T',True) for x in ('m','t','h','g')];rows=[];laws=[]
    groups=[f's{i}' for i in range(5+branches*2)];headgroups=['head0','head1','head2'];allg=groups+headgroups
    for g in headgroups:rows.append(('a','h','z',g))
    rows.extend(('a','g','yes',g) for g in rng.sample(allg,choices))
    # Actual observed intermediate is a genuine alternative to conditional m.
    if seed%3==0:rows.append(('a','m','b',rng.choice(allg)))
    for i in range(branches):
        p=f'p{i}';q=f'q{i}';u=f'u{i}';roles.extend(core.Role(x,'T','T',True) for x in (p,q,u))
        for g in rng.sample(allg,choices):rows.append(('a',p,'c',g))
        for g in rng.sample(allg,choices):rows.append(('c',q,'b',g))
        for g in rng.sample(allg,choices):rows.append(('b',u,'z',g))
        fit=tuple(rng.sample(allg,rng.randrange(2)))
        laws.append(core.Law(f'inner{i}',(p,q),'m',guard=('g','yes') if i%2 else None,sources=fit))
        laws.append(core.Law(f'sibling{i}',(u,),'t',sources=tuple(rng.sample(allg,rng.randrange(2)))))
    laws.append(core.Law('outer',('m','t'),'h',sources=tuple(rng.sample(allg,rng.randrange(2)))))
    if seed%4==0:rows.append(rng.choice(rows)) # duplicate group
    facts=tuple(core.Fact(f'f{i}',S,*row) for i,row in enumerate(rows));return core.Map(types,tuple(roles),facts),Query('a','h'),tuple(laws)
def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[];pooled={cap:{'symbolic':0,'exhaustive':0} for cap in (16384,65536,262144,1000000)}
    for i in range(32):
        w,q,laws=fixture(core,306000+i,(2,3,4,5)[i%4],(2,3)[i%2]);kw,common=args(b,w,q,laws)
        protected=('head0','head1','head2') if i%3==0 else ()
        excluded=('s0',) if i%5==0 else ();pairwise=i%4==0;head='head1' if i%7==0 else None
        cb=CutBudget(max_cut_size=2+i%2,max_groups=256,max_footprints=16384,max_cuts=8192,max_states=262144,max_requalifications=4096)
        extra=dict(cut_budget=cb,protected_groups=protected,caller_exclusions=excluded,pairwise_distinct_leaves=pairwise,head_group=head)
        fp=brute_footprints(w,q,laws,target='z',excluded=excluded,protected=protected,head_group=head,pairwise=pairwise);expected=brute_cuts(fp,cb.max_cut_size)
        row=dict(i=i,footprints=len(fp),cuts=len(expected),common=common)
        for cap in pooled:
            for m in ('symbolic','exhaustive'):
                if common>cap:continue
                r=solve(w,q,kw,cap-common,m,**extra)
                if r.work+common>cap or (r.complete and ({frozenset(c.groups) for c in r.cuts}!=expected or (m=='symbolic' and set(map(frozenset,r.footprints))!=fp))):errors.append((i,m,cap,r.status,r.reason))
                pooled[cap][m]+=r.complete
                if cap==1000000:row[m]=dict(complete=r.complete,work=r.work,requests=r.requalifications,status=r.status,reason=r.reason)
        rows.append(row)
    paired=[r for r in rows if r['symbolic']['complete'] and r['exhaustive']['complete']]
    return dict(rows=rows,summary=dict(errors=errors,n=len(rows),paired=len(paired),paired_median=median(r['symbolic']['work']/r['exhaustive']['work'] for r in paired) if paired else None,symbolic_wins=sum(r['symbolic']['work']<r['exhaustive']['work'] for r in paired),pooled={str(k):v for k,v in pooled.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
