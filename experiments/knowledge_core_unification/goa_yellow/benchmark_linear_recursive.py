"""Fresh exact linear-SCC specialization actual HKB comparison."""
import argparse,json,random
from itertools import product
from collections import Counter
from pathlib import Path
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,actual,FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .recursive_reasoning import certified_recursive_read,recursive_reason
from .linear_recursive import certified_linear_read,linear_recursive,verify_linear,expand_linear_witness

def semantics(r):return r.status,{v.object:v.status for v in r.values}

def check_expanded(w,laws,r,steps,v):
    by={l.key:l for l in laws}
    for i,n in enumerate(steps):
        if n.kind=='observed':
            rows=tuple(f for f in w.lookup(S,n.subject,n.predicate) if f.obj==n.object)
            assert rows and n.rank==0 and [(f.key,f.source) for f in rows]==[(f.id,f.source) for f in n.receipts]
            assert all(f.version==w.version and f.scope_version==w.scope_versions[S] for f in n.receipts)
        else:
            l=by[n.law];assert n.predicate==l.head and all(0<=j<i for j in n.children)
            current=n.subject
            for p,j in zip(l.path,n.children):
                c=steps[j];assert c.predicate==p and c.subject==current;current=c.object
            assert current==n.object and n.rank==1+max(steps[j].rank for j in n.children)
    assert (steps[-1].subject,steps[-1].predicate,steps[-1].object)==(r.query.subject,r.query.predicate,v.object)

def run(core):
    binding=bind_hkb_read(core.read);errors=[];checks=expands=0;random_rows=[]
    for seed in range(12000,12240):
        rng=random.Random(seed);n=rng.randrange(3,14);edges=[(a,b) for a,b in product(range(n),repeat=2) if rng.random()<rng.uniform(.04,.40)]
        extra=[(f'x{a}',p,f'x{b}',f'ext{rng.randrange(4)}') for a,p,b in product(range(n),('reach','step'),range(n)) if rng.random()<.028]
        if edges and seed%7==0:
            a,b=rng.choice(edges);extra.append((f'x{a}','edge',f'x{b}','corroborating'))
        w,q,laws=fixture(core,n,edges,direction='left' if seed%2 else 'right',seed=seed%3!=0,extra=extra)
        pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws)
        a=certified_linear_read(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
        b=certified_recursive_read(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
        if not a.complete or semantics(a.result)!=expected or not b.complete or actual(b.result)!=expected:errors.append((seed,a.reason,b.reason,expected))
        else:
            checks+=1
            for v in a.result.values:
                steps=expand_linear_witness(a.result,v.object);check_expanded(w,laws,a.result,steps,v);expands+=1
        random_rows.append({'seed':seed,'linear':a.work,'delta':b.work,'direction':'left' if seed%2 else 'right','seed_law':seed%3!=0})
    scale=[];caps=(512,2048,8192,32768,131072,524288);wins={str(c):Counter() for c in caps}
    for ori,n,variant in product(('left','right'),(12,24,48,96,144),('chain','cycle','branch','dense')):
        rng=random.Random(31000+n);edges=[(i,i+1) for i in range(n-1)]
        if variant=='cycle':edges.append((n-1,0))
        if variant=='branch':edges.extend((i,i+3) for i in range(n-3))
        if variant=='dense':edges=list(set(edges)|{(a,b) for a,b in product(range(n),repeat=2) if rng.random()<.12})
        edges=sorted(edges);w,q,laws=fixture(core,n,edges,direction=ori,extra=[('x0','step','x1','extra_seed')]);pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws)
        row={'direction':ori,'n':n,'variant':variant,'edges':len(edges)}
        for method,fn in (('linear',certified_linear_read),('delta',certified_recursive_read)):
            r=fn(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
            row[method]={'complete':r.complete,'work':r.work,'read_work':r.read_work,'verification_work':r.verification_work,'reason':r.reason}
            if r.complete:
                z=semantics(r.result) if method=='linear' else actual(r.result)
                if z!=expected:errors.append((row,'full_mismatch',z,expected))
                row[method]['values']=len(r.result.values)
                row[method]['proof_entries']=len(r.result.tree)+len(r.result.values) if method=='linear' else len(r.result.nodes)
            for cap in caps:
                x=fn(binding,w,pin,q,laws,total_work_units=cap,budget=FULL)
                if x.complete:
                    wins[str(cap)][method]+=1
                    z=semantics(x.result) if method=='linear' else actual(x.result)
                    if z!=expected:errors.append((row,cap,'cap_mismatch'))
                elif x.result is not None:errors.append((row,cap,'uncertified_exposed'))
                assert x.work<=cap
        scale.append(row)
    w,q,laws=fixture(core,6,[(0,1),(1,2),(2,3)])
    negatives=[('guarded',*fixture(core,6,[(0,1)],guarded=True,guards=[(0,'yes')])),('functional_head',*fixture(core,6,[(0,1)],functional=True)),('stale_law',*fixture(core,6,[(0,1)],stale=True)),('competitor',w,q,laws+(core.Law('competitor',('jump',),'reach'),)),('intensional_edge',w,q,laws+(core.Law('edge_derived',('jump',),'edge'),)),('wrong_query',w, type(q)('x0','step'),laws),('nonlinear_recursion',w,q,tuple(core.Law(l.key,('reach','reach'),'step') if l.key=='advance' else l for l in laws))]
    neg=[]
    for name,w,q,laws in negatives:
        pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);r=linear_recursive(binding,w,pin,q,laws,budget=FULL)
        if r.complete or r.values or r.tree:errors.append((name,'unsafe_specialization'))
        neg.append({'case':name,'status':r.status,'reason':r.reason,'work':r.work})
    return {'random_actual_HKB_cases':len(random_rows),'exact_oracle_both_certified':checks,'expanded_ordered_witnesses':expands,'errors':errors,'random':random_rows,'scale':scale,'equal_pooled_certified_caps':wins,'negative_controls':neg}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('scale','random')},indent=2));assert not r['errors']
if __name__=='__main__':main()
