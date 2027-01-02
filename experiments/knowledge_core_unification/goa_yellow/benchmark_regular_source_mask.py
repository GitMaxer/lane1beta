"""Fresh actual typed regular source-mask exact CEGAR/exhaustive transfer."""
import argparse,json,random
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core
from .benchmark_regular_recursive import mixed as right_mixed
from .benchmark_left_regular import mixed as left_mixed
from .benchmark_recursive_source_cuts import args,solve,chain
from .benchmark_recursive_cut_implicit_transfer import fixture as layered
from .test_regular_source_mask import add_head,exact_oracle
from .hkb_direct import bind_hkb_read
from .nested_source_cuts import CutBudget
ARMS=('implicit_generic','implicit_regular','exhaustive_generic','exhaustive_regular')
def trial(kw,cap,arm,extra):
    method,mode=arm.split('_');return solve(kw,cap,method,linear_mode='auto' if mode=='regular' else 'none',**extra)
def run(core):
    b=bind_hkb_read(core.read);errors=[];small=[];large=[]
    for i in range(32):
        fixture=left_mixed if i%2 else right_mixed;w,q,l=fixture(core,316000+i);w,q,l,target=add_head(core,w,q,l,316000+i)
        kw,common=args(b,w,q,l,target);cb=CutBudget(max_cut_size=2,max_groups=256,max_footprints=16384,max_cuts=8192,max_states=262144,max_requalifications=4096)
        protected=('headX','headY') if i%4==0 else ();excluded=('e2',) if i%5==0 else ()
        extra=dict(cut_budget=cb,protected_groups=protected,caller_exclusions=excluded)
        _,expected=exact_oracle(w,q,l,target,protected=protected,excluded=excluded,max_size=2)
        row=dict(i=i,orientation='left' if i%2 else 'right',cuts=len(expected),common=common)
        for arm in ARMS:
            r=trial(kw,1000000,arm,extra)
            if not r.complete or {frozenset(c.groups) for c in r.cuts}!=expected:errors.append((i,'typed',arm,r.status,r.reason))
            row[arm]=dict(work=r.work,complete=r.complete,requests=r.requalifications,rank_nodes=r.rank_nodes_verified,specialization=r.mask_specialization,specialized_checks=r.specialized_checks)
        small.append(row)
    caps=(32768,131072,524288,1000000);pooled={cap:{m:0 for m in ARMS} for cap in caps}
    for i in range(32):
        regime=('shared','disjoint')[i//2%2];direction=('left','right')[i%2]
        if i<16:
            n=(5,9,15,20)[i//4];cycle=i%3==0;w,q,l,target=chain(core,n,regime,direction,cycle);expected={frozenset(('head0','head1'))}
            if regime=='shared':expected|={frozenset(('common',f'e{j}')) for j in range(n-1)}
            else:expected|={frozenset((f'e{j}a',f'e{j}b')) for j in range(n-1)}
            params=dict(kind='chain',n=n,cycle=cycle)
        else:
            depth=(3,4,5,6)[(i-16)//4];width=2+i%2;guarded=i%3==0;cycle=i%4==0
            w,q,l,target=layered(core,317000+i,depth,width,regime,direction,guarded,cycle)
            _,expected=exact_oracle(w,q,l,target,max_size=2)
            params=dict(kind='layered',depth=depth,width=width,guarded=guarded,cycle=cycle)
        kw,common=args(b,w,q,l,target);extra=dict(cut_budget=CutBudget(max_cut_size=2,max_groups=256,max_footprints=16384,max_cuts=8192,max_states=262144,max_requalifications=4096))
        row=dict(i=i,regime=regime,direction=direction,cuts=len(expected),common=common,**params)
        for cap in caps:
            for arm in ARMS:
                if common>cap:continue
                r=trial(kw,cap-common,arm,extra)
                if r.work+common>cap or (r.complete and {frozenset(c.groups) for c in r.cuts}!=expected):errors.append((i,'scale',cap,arm,r.status,r.reason))
                pooled[cap][arm]+=r.complete
                if cap==caps[-1]:row[arm]=dict(work=r.work,complete=r.complete,requests=r.requalifications,rank_nodes=r.rank_nodes_verified,specialization=r.mask_specialization,specialized_checks=r.specialized_checks,status=r.status,reason=r.reason)
        large.append(row)
    def stat(rs,method):
        pairs=[r for r in rs if r[method+'_generic']['complete'] and r[method+'_regular']['complete']]
        return dict(n=len(rs),paired=len(pairs),regular_wins=sum(r[method+'_regular']['work']<r[method+'_generic']['work'] for r in pairs),median=median(r[method+'_regular']['work']/r[method+'_generic']['work'] for r in pairs) if pairs else None,regular_complete=sum(r[method+'_regular']['complete'] for r in rs),generic_complete=sum(r[method+'_generic']['complete'] for r in rs),regular_work=sum(r[method+'_regular']['work'] for r in pairs),generic_work=sum(r[method+'_generic']['work'] for r in pairs))
    return dict(small=small,large=large,summary=dict(errors=errors,typed={m:stat(small,m) for m in ('implicit','exhaustive')},scale={m:stat(large,m) for m in ('implicit','exhaustive')},pooled={str(k):v for k,v in pooled.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
