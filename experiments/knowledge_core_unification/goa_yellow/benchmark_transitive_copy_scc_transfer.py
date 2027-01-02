"""Independent fresh shifted non-ring copy SCCs, typed terminals and scale."""
import argparse,json,random
from itertools import product
from pathlib import Path
from dataclasses import replace
from .benchmark_proofs_hkb import load_core
from .benchmark_recursive_reasoning import S
from .benchmark_transitive_copy_scc import run,scaling
from .test_transitive_copy_scc import fixture
from .proofs import Query


def star(c,w,laws,r,seed):
    rng=random.Random(seed);hs=[f'h{i}' for i in range(r)];center=rng.choice(hs)
    # Replace ring by explicit bidirectional hub graph. No hidden or inferred
    # copy permissions; every local copy is an actual caller Law declaration.
    laws=tuple(l for l in laws if len(l.path)!=1 or l.path[0] not in hs)
    for i,h in enumerate(x for x in hs if x!=center):
        laws+=(c.Law(f'hub-in{i}',(h,),center),c.Law(f'hub-out{i}',(center,),h))
    others=[h for h in hs if h!=center]
    if len(others)>=2:
        a,b=rng.sample(others,2);laws+=(c.Law('hub-cross',(a,),b),)
    h=rng.choice(hs);other=[z for z in hs if z!=h]
    laws+=(c.Law('fourfold-redundant',tuple(rng.choice(other) for _ in range(4)),h),)
    if seed%4==0 and S in w.scope_versions:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) if rng.random()<.30 else l for l in laws)
    return laws


def small(c,seed):
    rng=random.Random(seed);n=rng.randrange(3,10);r=rng.randrange(2,9);guarded=seed%2==0
    edges=[] if seed%8==0 else [(i,j) for i,j in product(range(n),repeat=2) if rng.random()<.15]
    guards=[(a,rng.choice(('yes','no'))) for a in range(n) if rng.random()<.75]
    extra=[]
    if seed%8!=0:
        extra.extend((f'x{a}',f'h{rng.randrange(r)}',f'x{d}','actual-role-seed') for a,d in product(range(n),repeat=2) if rng.random()<.04)
        for a in range(n):
            if rng.random()<.40:extra.extend(((f'x{a}','p',f'y{a}','typed-left'),(f'y{a}','q',f'x{rng.randrange(n)}','typed-right')))
    w,q,laws=fixture(c,n,edges,roles_n=r,guarded=guarded,guards=guards,extra=extra,terminal=seed%8!=0,ternary=seed%3==0)
    laws=star(c,w,laws,r,seed+7);q=Query(f'x{rng.randrange(n)}',f'h{rng.randrange(r)}');target=f'x{rng.randrange(n)}'
    return w,q,laws,target


def protocol(c):
    cases=[]
    for i in range(96):
        seed=13142317+i*373;w,q,laws,target=small(c,seed);cases.append((seed,'small',len(w.entities),w,q,laws,target))
    for i,(n,r,reg) in enumerate(product((18,36,72,144),(3,6),('chain','cycle','typed'))):
        seed=14255191+i*311;w,q,laws,target=scaling(c,n,r,reg,seed);laws=star(c,w,laws,r,seed+13);q=Query('x0',f'h{r-1}');cases.append((seed,'shifted_'+reg,n,w,q,laws,target))
    return cases

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();c=load_core(a.hkb_core);r=run(c,protocol(c));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
