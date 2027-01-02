"""Fresh actual HKB positive recursion oracle, no native or memory writes."""
import argparse,json,random
from itertools import product
from collections import defaultdict,Counter
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .recursive_reasoning import recursive_reason,verify_recursive,RecursiveBudget,certified_recursive_read
from .proofs import Query
S='scope'
FULL=RecursiveBudget(max_work_units=1000000,max_demands=4096,max_rows=16384,max_values=32768,max_states=131072,max_rank=4096,max_rounds=8192)

def fixture(core,n,edges,*,direction='left',guarded=False,guards=(),seed=True,extra=(),functional=False,stale=False):
    entities={f'x{i}':'T' for i in range(n)}|{'yes':'Flag','no':'Flag'}
    roles=tuple(core.Role(p,'T','T',functional if p=='reach' else False) for p in ('edge','reach','step','jump'))+(core.Role('g','T','Flag',True),)
    rows=[(f'x{a}','edge',f'x{b}',f'e{i%5}') for i,(a,b) in enumerate(edges)] + [(f'x{a}','g',v,'gsrc') for a,v in guards]+list(extra)
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts)
    laws=[core.Law('fold',('step',),'reach'),core.Law('advance',('reach','edge') if direction=='left' else ('edge','reach'),'step',guard=('g','yes') if guarded else None)]
    if seed:laws.append(core.Law('seed',('edge',),'reach',fit_versions=((S,'stale'),) if stale else ()))
    return w,Query('x0','reach'),tuple(laws)

def oracle(w,q,laws):
    """Independent global finite bottom-up synchronous relational closure.

    This is test-only (enumerates all actual fixture entities & facts), not
    production query-local extraction. No source-support claim.
    """
    if any(w.schema[l.head].functional or any(w.scope_versions.get(s)!=v for s,v in l.fit_versions) for l in laws):return ('refused',{})
    obs=defaultdict(set)
    for f in w.facts:
        if f.scope==S:obs[f.subject,f.role].add(f.obj)
    rel={k:set(v) for k,v in obs.items()}
    for _ in range(1000):
        additions=defaultdict(set)
        for law in laws:
            for a,k in w.entities.items():
                if k!=w.schema[law.head].domain:continue
                if law.guard:
                    p,v=law.guard;g=obs[a,p]
                    if len(g)>1:return ('refused',{}) # named fixtures scope conflict reached
                    if v not in g:continue
                front={a}
                for p in law.path:front={b for u in front for b in rel.get((u,p),())}
                additions[a,law.head].update(front)
        changed=False
        for k,vs in additions.items():
            target=rel.setdefault(k,set());new=vs-target;changed|=bool(new);target.update(new)
        if not changed:break
    else:raise AssertionError('oracle convergence bound')
    direct=obs[q.subject,q.predicate];values=rel.get((q.subject,q.predicate),set())
    return ('unknown' if not values else 'fact' if values<=direct else 'conditional_derived',{v:'observed' if v in direct else 'conditional_law' for v in values})

def actual(r):return r.status,{v:r.nodes[i].kind for v,i in r.values}

def mixed(core,seed):
    rng=random.Random(seed);n=rng.randrange(3,9);names=[f'x{i}' for i in range(n)];entities={a:'T' for a in names}|{'yes':'Flag','no':'Flag'}
    intens=[f'i{i}' for i in range(rng.randrange(2,5))];leaves=['p','q','u'];roles=tuple(core.Role(p,'T','T',False) for p in intens+leaves)+(core.Role('g','T','Flag',True),)
    rows=[(a,p,b,f's{rng.randrange(6)}') for a,p,b in product(names,intens+leaves,names) if rng.random()<(.12 if p in leaves else .025)]
    rows += [(a,'g',rng.choice(('yes','no')),'gs') for a in names if rng.random()<.65]
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts)
    laws=[]
    # Explicit ring makes all intensional roles query-reachable. Alternate
    # path length, direction, number of recursive premises, guard and seed.
    for i,h in enumerate(intens):
        other=intens[(i+1)%len(intens)];path=[other]
        for _ in range(rng.randrange(4)):
            p=rng.choice([x for x in intens+leaves if x!=h]);path.insert(rng.randrange(len(path)+1),p)
        laws.append(core.Law(f'cycle{i}',tuple(path),h,guard=('g','yes') if rng.random()<.30 else None))
        if rng.random()<.80:laws.append(core.Law(f'seed{i}',tuple(rng.choices(leaves,k=rng.randrange(1,4))),h))
        if rng.random()<.60:
            cand=[x for x in intens+leaves if x!=h];laws.append(core.Law(f'alt{i}',tuple(rng.choices(cand,k=rng.randrange(1,5))),h,guard=('g','yes') if rng.random()<.30 else None))
    return w,Query(names[0],intens[0]),tuple(laws)

def run(core):
    binding=bind_hkb_read(core.read);random_cases=[]
    for seed in range(3100,3260):
        rng=random.Random(seed);n=rng.randrange(3,10);edges=[(a,b) for a,b in product(range(n),repeat=2) if rng.random()<rng.uniform(.08,.35)]
        guard=seed%4==0;guards=[(a,rng.choice(('yes','no'))) for a in range(n) if rng.random()<.7] if guard else []
        extra=[(f'x{a}','reach',f'x{b}','external') for a,b in product(range(n),repeat=2) if rng.random()<.025]
        random_cases.append((str(seed),*fixture(core,n,edges,direction='left' if seed%2 else 'right',guarded=guard,guards=guards,seed=seed%5!=0,extra=extra)))
    random_cases.extend((f'mixed-{seed}',*mixed(core,seed)) for seed in range(8270,8420))
    named=[('cycle_without_seed',*fixture(core,6,[(0,1),(1,2),(2,0)],seed=False)),('cycle_with_seed',*fixture(core,6,[(0,1),(1,2),(2,0)])),('cycle_actual_observed_seed',*fixture(core,6,[(0,1),(1,2),(2,0)],seed=False,extra=[('x0','reach','x1','external')])),('missing_guard',*fixture(core,6,[(0,1),(1,2)],guarded=True)),('false_guard',*fixture(core,6,[(0,1),(1,2)],guarded=True,guards=[(0,'no')])),('conflicting_guard',*fixture(core,6,[(0,1),(1,2)],guarded=True,guards=[(0,'yes'),(0,'no')])),('functional_head',*fixture(core,6,[(0,1),(1,2)],functional=True)),('stale_law',*fixture(core,6,[(0,1)],stale=True))]
    errors=[];verify=0;certify=0;named_out={};work=[]
    for name,w,q,laws in random_cases+named:
        pin,pc=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws)
        for method in ('delta','dirty_scan','scan'):
            r=recursive_reason(binding,w,pin,q,laws,budget=FULL,method=method)
            if actual(r)!=expected:errors.append((name,method,actual(r),expected,r.reason))
            assert r.work<=FULL.max_work_units and not r.execution_permitted and not r.write_permitted
            if r.complete:
                v=verify_recursive(binding,w,laws,r,pin=pin,query=q,budget=FULL)
                if not v.ok:errors.append((name,method,'verify',v.reason))
                verify+=v.ok
                cv=verify_recursive(binding,w,laws,r,pin=pin,query=q,budget=FULL,completeness_mode='closure')
                if not cv.ok:errors.append((name,method,'closure_certificate',cv.reason))
                certify+=cv.ok
            if name in {x[0] for x in named}:named_out.setdefault(name,{})[method]={'status':r.status,'values':len(r.values),'work':r.work,'reason':r.reason,'max_rank':max((n.rank for n in r.nodes),default=0),'missing_guards':r.missing_guards}
        work.append((name,))
    scale=[];caps=(256,1024,4096,16384,65536);qualified={str(c):Counter() for c in caps};total_caps=(1024,4096,16384,65536,262144,1000000);certified={str(c):Counter() for c in total_caps}
    for direction,n,variant in product(('left','right'),(8,16,32,64,96),('chain','cycle','branches')):
        edges=[(i,i+1) for i in range(n-1)]
        if variant=='cycle':edges.append((n-1,0))
        if variant=='branches':edges.extend((i,i+3) for i in range(n-3))
        w,q,laws=fixture(core,n,edges,direction=direction);pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws);row={'direction':direction,'n':n,'variant':variant}
        for method in ('delta','dirty_scan','scan'):
            r=recursive_reason(binding,w,pin,q,laws,budget=FULL,method=method)
            row[method]={'work':r.work,'complete':r.complete,'values':len(r.values),'states':r.states,'rows':r.rows,'demands':r.demands,'max_rank':max((n.rank for n in r.nodes),default=0)}
            if r.complete:
                v=verify_recursive(binding,w,laws,r,pin=pin,query=q,budget=FULL,completeness=False);row[method]['witness_work']=v.work
                if not v.ok:errors.append((row,'witness_mismatch',v.reason))
                v=verify_recursive(binding,w,laws,r,pin=pin,query=q,budget=FULL);row[method]['closure_verification_work']=v.work;row[method]['closure_verified']=v.ok
                if v.ok:row[method]['total_accepted_work']=r.work+v.work
                cv=verify_recursive(binding,w,laws,r,pin=pin,query=q,budget=FULL,completeness_mode='closure')
                row[method]['certificate_work']=cv.work;row[method]['certificate_verified']=cv.ok
                if cv.ok:row[method]['certificate_total_work']=r.work+cv.work
                else:errors.append((row,'closure_certification_failure',cv.reason))
            if r.complete and actual(r)!=expected:errors.append((row,'full_mismatch'))
            for cap in caps:
                x=recursive_reason(binding,w,pin,q,laws,budget=replace(FULL,max_work_units=cap),method=method)
                if x.complete:
                    qualified[str(cap)][method]+=1
                    if actual(x)!=expected:errors.append((row,method,cap,'cap_mismatch'))
                elif x.values or x.nodes:errors.append((row,method,cap,'partial_exposed'))
                assert x.work<=cap
            for cap in total_caps:
                x=certified_recursive_read(binding,w,pin,q,laws,total_work_units=cap,budget=FULL,method=method)
                if x.complete:
                    certified[str(cap)][method]+=1
                    if actual(x.result)!=expected:errors.append((row,method,cap,'certified_cap_mismatch'))
                elif x.result is not None:errors.append((row,method,cap,'uncertified_exposed'))
                assert x.work<=cap
        scale.append(row)
    return {'actual_HKB_cases':len(random_cases)+len(named),'oracle_checks':3*(len(random_cases)+len(named)),'mixed_random_SCC_cases':150,'verified_rank_and_replay':verify,'verified_rank_and_closure_certificate':certify,'errors':errors,'named':named_out,'scale':scale,'equal_caps':qualified,'equal_pooled_certified_caps':certified,'method_scope':'cold catalog admission included in all; caller pin issue equal outside read; pooled certified caps include independent final-table closure verification; no native inference or write'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('scale','named')},indent=2));assert not r['errors']
if __name__=='__main__':main()
