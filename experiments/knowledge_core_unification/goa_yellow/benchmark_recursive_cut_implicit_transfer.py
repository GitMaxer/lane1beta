"""Fresh layered branching/reconverging recursive source-cut CEGAR transfer."""
import argparse,json,random
from pathlib import Path
from statistics import median
from itertools import combinations
from collections import defaultdict
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .proofs import Query
from .nested_source_cuts import CutBudget
from .benchmark_recursive_source_cuts import args,solve
S='scope';METHODS=('symbolic','exhaustive','implicit')
def fixture(core,seed,depth,width,regime,direction,guarded,cycle):
    rng=random.Random(seed);levels=[['root']]+[[f'x{i}_{j}' for j in range(width)] for i in range(1,depth)]+[['target']]
    types={x:'T' for level in levels for x in level}|{'yes':'T','no':'T'};roles=tuple(core.Role(p,'T','T',False) for p in ('h','step','edge'))+(core.Role('g','T','T',True),)
    rows=[];nid=0
    for i in range(len(levels)-1):
        for a in levels[i]:
            for b in levels[i+1]:
                # All lanes have a path; randomized crosslinks vary topology.
                if len(levels[i])>1 and len(levels[i+1])>1 and rng.random()<.30 and a[-1]!=b[-1]:continue
                if regime=='shared':gs=('common',f'edge{i}_{nid%3}')
                else:gs=(f'edge{nid}a',f'edge{nid}b')
                for g in gs:rows.append((a,'edge',b,g))
                nid+=1
    if cycle:
        for a in levels[-2]:rows.append((a,'edge','root','cycle'))
    if guarded:
        for level in levels[:-1]:
            for a in level:rows.extend(((a,'g','yes','g0'),(a,'g','yes','g1')))
    rows.extend((('root','h','target','head0'),('root','h','target','head1')))
    w=core.Map(types,roles,tuple(core.Fact(f'f{i}',S,*row) for i,row in enumerate(rows)));fit=('fit',) if seed%3==0 else ()
    laws=[core.Law('fold',('step',),'h',sources=fit),core.Law('seed',('edge',),'h',sources=fit)]
    for d in (('left','right') if direction=='mixed' else (direction,)):
        laws.append(core.Law('extend-'+d,('h','edge') if d=='left' else ('edge','h'),'step',guard=('g','yes') if guarded else None,sources=fit))
    return w,Query('root','h'),tuple(laws),'target'
def exact_cut_oracle(w,q,laws,target,protected=(),max_size=2):
    """Independent global Boolean LFP per explicit current exclusion/head.
    Uniform fit/no pairwise only. No source footprint algorithm."""
    groups=sorted(({r.source for r in w.facts}|{g for l in laws for g in l.sources})-set(protected));common=set(laws[0].sources);heads={r.source for r in w.lookup(S,q.subject,q.predicate) if r.obj==target}
    def survives(mask):
        cut=set(mask)
        if common&cut:return False
        for head in heads-cut-common:
            blocked=cut|common|{head};obs=defaultdict(set)
            for row in w.facts:
                if row.scope==S and row.source not in blocked and (row.subject,row.role,row.obj)!=(q.subject,q.predicate,target):obs[row.subject,row.role].add(row.obj)
            table={k:set(v) for k,v in obs.items()}
            for _ in range(1000):
                add=defaultdict(set)
                for l in laws:
                    for a in w.entities:
                        if l.guard and l.guard[1] not in obs[a,l.guard[0]]:continue
                        front={a}
                        for pred in l.path:front={t for v in front for t in table.get((v,pred),())}
                        add[a,l.head].update(front)
                changed=False
                for k,vals in add.items():
                    old=table.setdefault(k,set());new=vals-old;old.update(new);changed|=bool(new)
                if target in table.get((q.subject,q.predicate),set()):return True
                if not changed:break
            else:raise AssertionError('oracle round limit')
        return False
    if not survives(()):return set()
    cuts=set()
    for n in range(1,min(max_size,len(groups))+1):
        for a in combinations(groups,n):
            c=frozenset(a)
            if not any(x<c for x in cuts) and not survives(c):cuts.add(c)
    return cuts
def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[];pooled={cap:{m:0 for m in METHODS} for cap in (32768,131072,524288,1000000)}
    for i in range(24):
        depth=(3,4,5,6)[i%4];width=(2,3)[i%2];regime=('shared','disjoint')[i//2%2];direction=('left','right','mixed')[i%3];guarded=i%3==0;cycle=i%4==0
        w,q,laws,target=fixture(core,309000+i,depth,width,regime,direction,guarded,cycle);kw,common=args(b,w,q,laws,target)
        protected=('head0','head1') if i%5==0 else ();cb=CutBudget(max_cut_size=2,max_groups=256,max_footprints=16384,max_cuts=8192,max_states=262144,max_requalifications=4096)
        expected=exact_cut_oracle(w,q,laws,target,protected,2);row=dict(i=i,depth=depth,width=width,regime=regime,direction=direction,guarded=guarded,cycle=cycle,cuts=len(expected),common=common)
        for cap in pooled:
            for m in METHODS:
                if common>cap:continue
                r=solve(kw,cap-common,m,cut_budget=cb,protected_groups=protected)
                if r.work+common>cap or (r.complete and {frozenset(x.groups) for x in r.cuts}!=expected):errors.append((i,m,cap,r.status,r.reason))
                pooled[cap][m]+=r.complete
                if cap==1000000:row[m]=dict(complete=r.complete,work=r.work,requests=r.requalifications,status=r.status,reason=r.reason,counterexamples=len(r.counterexample_footprints),footprints=len(r.footprints),rank_nodes=r.rank_nodes_verified)
        rows.append(row)
    paired=[r for r in rows if r['implicit']['complete'] and r['exhaustive']['complete']];allpaired=[r for r in paired if r['symbolic']['complete']]
    return dict(rows=rows,summary=dict(errors=errors,n=len(rows),implicit_exhaustive_paired=len(paired),implicit_vs_exhaustive_median=median(r['implicit']['work']/r['exhaustive']['work'] for r in paired) if paired else None,implicit_wins=sum(r['implicit']['work']<r['exhaustive']['work'] for r in paired),all_paired=len(allpaired),implicit_vs_symbolic_median=median(r['implicit']['work']/r['symbolic']['work'] for r in allpaired) if allpaired else None,pooled={str(k):v for k,v in pooled.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
