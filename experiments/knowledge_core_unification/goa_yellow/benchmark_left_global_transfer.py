"""Prospective unseen left-global suffix merge transfer vs plain/generic."""
import argparse,json,random
from itertools import product
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import oracle,actual,FULL,S
from .benchmark_left_regular import semantics
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .left_regular import certified_left_regular_read

def fixture(core,n,k,density,seed):
    rng=random.Random(seed);domains=[f'K{i}' for i in range(k)];entities={'a':'A','yes':'Flag','no':'Flag'}|{f'x{i}':domains[i%k] for i in range(n)}
    er={(a,b):f'e{a}_{b}' for a,b in product(domains,repeat=2)};tr={a:f'out{a}' for a in domains};hr={a:f'h{a}' for a in domains};gr={a:f'g{a}' for a in domains}
    roles=tuple(core.Role(p,a,b,False) for (a,b),p in er.items())+tuple(core.Role(p,'A',a,False) for a,p in tr.items())+tuple(core.Role(p,'A',a,False) for a,p in hr.items())+tuple(core.Role(p,'A','Flag',True) for p in gr.values())
    buckets=[[i for i in range(n) if i%k==j] for j in range(k)]
    for xs in buckets:rng.shuffle(xs)
    order=[x for i in range(max(map(len,buckets))) for xs in buckets if i<len(xs) for x in (xs[i],)]
    edges={(a,b) for a,b in zip(order,order[1:]+order[:1]) if a%k!=b%k}
    edges.update((a,b) for a,b in product(range(n),repeat=2) if a%k!=b%k and rng.random()<density)
    rows=[(f'x{i}',er[domains[i%k],domains[j%k]],f'x{j}',f'e{rng.randrange(6)}') for i,j in sorted(edges)]
    rows.extend(('a',tr[domains[i%k]],f'x{i}','seed') for i in rng.sample(range(n),min(5,n)))
    rows.extend(('a',hr[domains[i%k]],f'x{i}','direct') for i in rng.sample(range(n),min(3,n)))
    rows.extend(('a',gr[a],rng.choice(('yes','no')),'guard') for a in domains if rng.random()<.8)
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts);laws=[]
    for i,b in enumerate(domains):
        laws.append(core.Law(f'term{i}',(tr[b],),hr[b]))
        for j,a in enumerate(domains):
            if a==b:continue
            if (i-j)%k==1 or rng.random()<.55:
                laws.append(core.Law(f'next{j}_{i}',(hr[a],er[a,b]),hr[b],guard=(gr[b],'yes') if (i-j)%k!=1 and rng.random()<.3 else None))
        if k>=3:
            a=domains[(i-2)%k];mid=domains[(i-1)%k];laws.append(core.Law(f'skip{i}',(hr[a],er[a,mid],er[mid,b]),hr[b]))
        if k>=4:
            a=domains[(i-3)%k];m1=domains[(i-2)%k];m2=domains[(i-1)%k];laws.append(core.Law(f'long{i}',(hr[a],er[a,m1],er[m1,m2],er[m2,b]),hr[b]))
    return w,Query('a',hr[domains[0]]),tuple(laws)

def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[];caps=(4096,16384,65536,262144);wins={str(c):Counter() for c in caps};glob=partial(certified_left_regular_read,global_suffix=True)
    for i,(n,k,density,rep) in enumerate(product((24,48,96),(2,3,4),(.015,.07,.18),(0,1))):
        w,q,laws=fixture(core,n,k,density,72000+i*19+rep);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws);row={'n':n,'roles':k,'density':density,'rep':rep}
        for name,fn in [('plain',certified_left_regular_read),('global',glob),('delta',certified_recursive_read)]:
            r=fn(b,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL);row[name]={'work':r.work,'complete':r.complete,'reason':r.reason}
            if r.complete:
                z=actual(r.result) if name=='delta' else semantics(r.result)
                if z!=expected:errors.append((row,'full_mismatch'))
                row[name]['hits']=r.result.continuation_hits if name!='delta' else 0
            for cap in caps:
                x=fn(b,w,pin,q,laws,total_work_units=cap,budget=FULL)
                if x.complete:
                    wins[str(cap)][name]+=1;z=actual(x.result) if name=='delta' else semantics(x.result)
                    if z!=expected:errors.append((row,cap,'cap_mismatch'))
                elif x.result is not None:errors.append((row,cap,'partial'))
                assert x.work<=cap
        rows.append(row)
    groups={}
    for k,d in product((2,3,4),(.015,.07,.18)):
        sub=[r for r in rows if r['roles']==k and r['density']==d];r=[x['global']['work']/x['plain']['work'] for x in sub if x['global']['complete'] and x['plain']['complete']];g=[x['global']['work']/x['delta']['work'] for x in sub if x['global']['complete'] and x['delta']['complete']];groups[f'{k}/{d}']={'global_plain_median':median(r) if r else None,'global_delta_median':median(g) if g else None,'global_plain_wins':sum(z<1 for z in r),'global_plain_count':len(r)}
    return {'fresh_cases':len(rows),'groups':groups,'equal_pooled_certified_caps':wins,'rows':rows,'errors':errors}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2));assert not r['errors']
if __name__=='__main__':main()
