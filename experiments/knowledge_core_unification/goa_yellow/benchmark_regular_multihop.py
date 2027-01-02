"""Fresh actual U16 typed sparse regular-prefix closure comparison."""
import argparse,json,random
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import median
from collections import Counter
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,oracle,actual
from .benchmark_regular_recursive import semantics,check_expanded
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .regular_recursive import certified_regular_read,regular_recursive,verify_regular,expand_regular_witness,RegularCertified
from .regular_prefix import certified_prefix_regular
from .regular_prefix_verify import verify_prefix_regular
from .recursive_reasoning import certified_recursive_read
from .regular_trie import certified_trie_regular

def fixture(c,n,width,regime,seed):
    rng=random.Random(seed);domains=('A','B')
    buckets={d:[f'{d}{i}' for i in range(n//2)] for d in domains}
    entities={a:d for d,ns in buckets.items() for a in ns}|{f'v{i}':'V' for i in range(n)}|{'yes':'Flag','no':'Flag'}
    roles={};rows=[];laws=[]
    def role(name,a,b,functional=False):roles[name]=c.Role(name,a,b,functional);return name
    # Sparse directed and cross-typed paths with distinct role names;
    # all fixed per-case grammar chosen before evaluating results.
    def ext(name,a,b):
        if name in roles:return name
        role(name,a,b)
        for u in buckets[a]:
            if rng.random()<.90:
                for v in rng.sample(buckets[b],min(len(buckets[b]),rng.randrange(1,4))):
                    rows.append((u,name,v,f's{rng.randrange(12)}'))
                    if rng.random()<.07:rows.append((u,name,v,'corroborating'))
        return name
    heads={(d,i):role(f'h{d}{i}',d,'V') for d in domains for i in range(width)}
    guard={d:role(f'g{d}',d,'Flag',True) for d in domains}
    for d in domains:
        for u in buckets[d]:
            if rng.random()<.80:rows.append((u,guard[d],'yes' if rng.random()<.65 else 'no','guard'))
    grounded=seed%5!=0
    terminals={d:role(f't{d}',d,'V') for d in domains}
    if grounded:
        for d in domains:
            for u in buckets[d]:
                if rng.random()<.40:rows.append((u,terminals[d],f'v{rng.randrange(n)}','terminal_source'))
                if rng.random()<.03:rows.append((u,heads[d,0],f'v{rng.randrange(n)}','observed_head'))
    for i,d in enumerate(domains):
        mid=domains[(i+1)%2];tail=domains[(i+1)%2]
        for j in range(width):
            h=heads[d,j]
            # Every alternative uses explicit current rule; shared family
            # has common role prefixes, mixed has some, disjoint none.
            for k in range(min(width,3)):
                group=0 if regime=='shared' else k%2 if regime=='mixed' else k
                root=f'e{d}{group}_{j}' if regime=='disjoint' else f'e{d}{group}'
                second=f'f{mid}{group}_{j}' if regime=='disjoint' else f'f{mid}{group}'
                a=ext(root,d,mid);b=ext(second,mid,tail)
                prefix=(a,b)
                if seed%2==0:
                    third=f'z{tail}{group}_{j}' if regime=='disjoint' else f'z{tail}{group}';z=ext(third,tail,tail);prefix+=(z,)
                # Different tail roles; every head in SCC reachable.
                g=(guard[d],'yes') if k%3==1 else None
                laws.append(c.Law(f'{h}-next{k}',prefix+(heads[tail,(k+j+1)%width],),h,guard=g))
            # Terminal declaration, uses same prefix if shared and includes
            # extensional terminal role. For long prefix length3+terminal=4.
            laws.append(c.Law(f'{h}-terminal',(terminals[d],),h))
    for k in range(24):rows.append((buckets['A'][k%len(buckets['A'])],terminals['A'],f'v{k%n}','background'))
    # Background rows belong to different scope, never query evidence.
    count=len(rows);facts=tuple(c.Fact(f'f{k}',S if k<count-24 else 'other',a,p,b,s) for k,(a,p,b,s) in enumerate(rows))
    return c.Map(entities,tuple(roles.values()),facts),Query(buckets['A'][0],heads['A',0]),tuple(laws)

def verify_only(binding,w,pin,q,laws,cap):
    r=regular_recursive(binding,w,pin,q,laws,budget=replace(FULL,max_work_units=min(cap,FULL.max_work_units)))
    if not r.complete:return RegularCertified(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_prefix_regular(binding,w,laws,r,pin=pin,query=q,budget=replace(FULL,max_work_units=min(cap-r.work,FULL.max_work_units)))
    return RegularCertified(r.status if v.ok else 'hypothesis',v.reason,r if v.ok else None,r.work,v.work,r.work+v.work,v.ok)

def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];caps=(4096,16384,65536,262144,524288);wins={str(x):Counter() for x in caps}
    panels=list(product((48,120,168),(2,3,4),('shared','mixed','disjoint')))
    for i,(n,width,reg) in enumerate(panels):
        w,q,laws=fixture(c,n,width,reg,1429031+i*251)
        pin,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws)
        row=dict(n=n,width=width,regime=reg,expected_status=expected[0],expected_values=len(expected[1]),laws=len(laws),facts=len(w.facts),pin_work=fee)
        def call(mode,cap):
            if cap<fee:return None,cap
            remain=cap-fee
            if mode=='cold':r=certified_regular_read(b,w,pin,q,laws,total_work_units=remain,budget=FULL)
            elif mode=='delta':r=certified_recursive_read(b,w,pin,q,laws,total_work_units=remain,budget=FULL)
            elif mode=='verify':r=verify_only(b,w,pin,q,laws,remain)
            elif mode.startswith('wide'):r=certified_prefix_regular(b,w,pin,q,laws,total_work_units=remain,budget=FULL,query_wide=True,shared_verify=True,min_shared_prefix=2 if mode=='wide_multihop' else 1)
            elif mode.startswith('trie'):r=certified_trie_regular(b,w,pin,q,laws,total_work_units=remain,budget=FULL,shared_verify=mode=='trie_both')
            else:r=certified_prefix_regular(b,w,pin,q,laws,total_work_units=remain,budget=FULL,shared_verify=mode=='both')
            if r.complete and (actual(r.result) if mode=='delta' else semantics(r.result))!=expected:errors.append((mode,n,width,reg,cap,'oracle'))
            if not r.complete and r.result is not None:errors.append((mode,n,width,reg,cap,'partial'))
            assert r.work+fee<=cap
            return r,r.work+fee
        modes=('cold','trie_both','wide_both','wide_multihop')
        for m in modes:
            r,used=call(m,FULL.max_work_units)
            row[m]=dict(work=used,complete=r.complete,reason=r.reason,read_work=r.read_work,verification_work=r.verification_work)
            if r.complete and m in ('wide_multihop','wide_both'):
                valid=verify_regular(b,w,laws,r.result,pin=pin,query=q,budget=FULL)
                if not valid.ok:errors.append((n,width,reg,'ordinary_verify',valid.reason))
                for v in r.result.values[:3]:
                    check_expanded(w,laws,r.result,expand_regular_witness(r.result,v.object),v)
            for cap in caps:
                x,_=call(m,cap);wins[str(cap)][m]+=int(x is not None and x.complete)
        rows.append(row)
    summary={}
    for reg in ('shared','mixed','disjoint'):
        same=[r for r in rows if r['regime']==reg];warm=[r for r in same if r['cold']['complete'] and r['wide_multihop']['complete']]
        summary[reg]=dict(paired=len(warm),wins=sum(r['wide_multihop']['work']<r['cold']['work'] for r in warm),median_ratio=median(r['wide_multihop']['work']/r['cold']['work'] for r in warm),work={m:sum(r[m]['work'] for r in same) for m in modes},complete={m:sum(r[m]['complete'] for r in same) for m in modes})
    return dict(rows=rows,summary=summary,equal_caps=wins,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
