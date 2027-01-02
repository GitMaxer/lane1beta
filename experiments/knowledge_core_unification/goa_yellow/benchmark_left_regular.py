"""Fresh actual HKB mixed-type fixed-root left-linear grammar tests."""
import argparse,json,random
from itertools import product
from collections import Counter
from pathlib import Path
from statistics import median
from functools import partial
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import oracle,actual,FULL,S,fixture
from .benchmark_regular_recursive import check_expanded
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .linear_recursive import certified_linear_read
from .left_regular import certified_left_regular_read,left_regular,verify_left_regular,expand_left_regular_witness

def semantics(r):return r.status,{v.object:v.status for v in r.values}

def mixed(core,seed):
    rng=random.Random(seed);k=rng.randrange(1,4);domains=[f'K{i}' for i in range(k)];entities={'a':'A','other':'A','yes':'Flag','no':'Flag'};names={}
    for d in domains:
        names[d]=[f'{d}x{i}' for i in range(rng.randrange(2,7))];entities.update({a:d for a in names[d]})
    n=rng.randrange(max(2,k),6);heads=[f'h{i}' for i in range(n)];ht={h:domains[i%k] for i,h in enumerate(heads)}
    er={(a,b):f'e{a}_{b}' for a,b in product(domains,repeat=2)};tr={a:f'out{a}' for a in domains};guards=[f'g{i}' for i in range(n)]
    roles=tuple(core.Role(h,'A',ht[h],False) for h in heads)+tuple(core.Role(p,a,b,False) for (a,b),p in er.items())+tuple(core.Role(p,'A',a,False) for a,p in tr.items())+tuple(core.Role(g,'A','Flag',True) for g in guards)
    rows=[]
    for (a,b),p in er.items():rows.extend((u,p,v,f'e{rng.randrange(5)}') for u,v in product(names[a],names[b]) if rng.random()<.23)
    for a in domains:rows.extend((u,tr[a],v,f't{rng.randrange(4)}') for u,v in product(('a','other'),names[a]) if rng.random()<.20)
    for h in heads:rows.extend((u,h,v,'direct') for u,v in product(('a','other'),names[ht[h]]) if rng.random()<.09)
    for g in guards:rows.extend((u,g,rng.choice(('yes','no')),'gs') for u in ('a','other') if rng.random()<.7)
    if rows and seed%7==0:
        u,p,v,_=rng.choice([x for x in rows if x[1] not in guards] or rows);rows.append((u,p,v,'corroborating'))
    facts=tuple(core.Fact(f'f{i}',S,u,p,v,src) for i,(u,p,v,src) in enumerate(rows));w=core.Map(entities,roles,facts)
    laws=[]
    def chain(a,b,length):
        if length==0:return ()
        mids=[rng.choice(domains) for _ in range(length-1)];d=[a,*mids,b];return tuple(er[x,y] for x,y in zip(d,d[1:]))
    for i,h in enumerate(heads):
        lead=heads[(i+1)%n];a,b=ht[lead],ht[h];length=rng.randrange(0 if a==b else 1,4)
        laws.append(core.Law(f'cycle{i}',(lead,)+chain(a,b,length),h,guard=(guards[i],'yes') if rng.random()<.35 else None))
        if rng.random()<.8:
            d=rng.choice(domains);length=rng.randrange(0 if d==b else 1,4);laws.append(core.Law(f'term{i}',(tr[d],)+chain(d,b,length),h,guard=(guards[i],'yes') if rng.random()<.3 else None))
        if rng.random()<.7:
            lead=rng.choice([x for x in heads if x!=h]);a=ht[lead];length=rng.randrange(0 if a==b else 1,4);laws.append(core.Law(f'alt{i}',(lead,)+chain(a,b,length),h,guard=(rng.choice(guards),'yes') if rng.random()<.3 else None))
    return w,Query('a',heads[0]),tuple(laws)

def scaling(core,n,variant,states):
    rng=random.Random(59000+n+states);domains=[f'K{i}' for i in range(states)];entities={'a':'A','other':'A','yes':'Flag','no':'Flag'}|{f'x{i}':domains[i%states] for i in range(n)}
    er={(a,b):f'e{a}_{b}' for a,b in product(domains,repeat=2)};tr={a:f'out{a}' for a in domains};hr={a:f'h{a}' for a in domains};gr={(a,b):f'g{a}_{b}' for a,b in product(domains,repeat=2)}
    roles=tuple(core.Role(p,a,b,False) for (a,b),p in er.items())+tuple(core.Role(p,'A',a,False) for a,p in tr.items())+tuple(core.Role(p,'A',a,False) for a,p in hr.items())+tuple(core.Role(p,'A','Flag',True) for p in gr.values())
    edges={(i,i+1) for i in range(n-1)}
    if variant=='cycle':edges.add((n-1,0))
    if variant in ('branch','guarded'):
        j=3 if states==2 else 2;edges.update((i,i+j) for i in range(n-j))
    if variant=='dense':edges.update((a,b) for a,b in product(range(n),repeat=2) if rng.random()<.12 and a%states!=b%states)
    rows=[(f'x{i}',er[domains[i%states],domains[j%states]],f'x{j}','edge') for i,j in sorted(edges)]
    rows.extend([('a',tr[domains[0]],'x0','seed'),('other',hr[domains[0]],'x0','irrelevant_other')]);rows.extend(('a',hr[domains[i%states]],f'x{i}','external') for i in range(0,n,23))
    if variant=='guarded':
        rows.extend(('a',gr[a,b],'yes' if (i-j)%states==1 else 'no','guard') for i,a in enumerate(domains) for j,b in enumerate(domains) if i!=j and (i+j)%3)
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts);laws=[]
    for i,b in enumerate(domains):
        laws.append(core.Law(f'term{i}',(tr[b],),hr[b]))
        for j,a in enumerate(domains):
            if a==b:continue
            guard=(gr[a,b],'yes') if variant=='guarded' and ((states==2 and i==1) or (states>2 and (i-j)%states!=1)) else None
            laws.append(core.Law(f'next{j}_{i}',(hr[a],er[a,b]),hr[b],guard=guard))
        if states>2:
            a=domains[(i-2)%states];mid=domains[(i-1)%states];laws.append(core.Law(f'skip{i}',(hr[a],er[a,mid],er[mid,b]),hr[b]))
    return w,Query('a',hr[domains[0]]),tuple(laws)

def run(core):
    binding=bind_hkb_read(core.read);errors=[];checks=expands=shared_checks=global_checks=0;random_rows=[];shared_fn=partial(certified_left_regular_read,shared_suffix=True);global_fn=partial(certified_left_regular_read,global_suffix=True)
    for seed in range(41000,41240):
        w,q,laws=mixed(core,seed);pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws)
        a=certified_left_regular_read(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL);b=certified_recursive_read(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL);c=shared_fn(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
        if not c.complete or semantics(c.result)!=expected:errors.append((seed,'shared_mismatch',c.reason))
        else:shared_checks+=1
        d=global_fn(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
        if not d.complete or semantics(d.result)!=expected:errors.append((seed,'global_mismatch',d.reason))
        else:global_checks+=1
        if not a.complete or semantics(a.result)!=expected or not b.complete or actual(b.result)!=expected:errors.append((seed,a.reason,b.reason,expected))
        else:
            checks+=1
            for v in a.result.values:check_expanded(w,laws,a.result,expand_left_regular_witness(a.result,v.object),v);expands+=1
        random_rows.append({'seed':seed,'left':a.work,'delta':b.work,'states':len(a.result.tree) if a.complete else 0,'values':len(a.result.values) if a.complete else 0,'left_shared':c.work,'shared_prefix_hits':c.result.prefix_hits if c.complete else 0,'left_global':d.work,'global_continuation_hits':d.result.continuation_hits if d.complete else 0})
    scale=[];caps=(1024,4096,16384,65536,262144,1000000);wins={str(c):Counter() for c in caps}
    for n,variant,states in product((12,24,48,96,144),('chain','cycle','branch','dense','guarded'),(2,3)):
        w,q,laws=scaling(core,n,variant,states);pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws);row={'n':n,'variant':variant,'automaton_roles':states}
        for method,fn in (('left',certified_left_regular_read),('left_shared',shared_fn),('left_global',global_fn),('delta',certified_recursive_read)):
            r=fn(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
            row[method]={'complete':r.complete,'work':r.work,'read_work':r.read_work,'verification_work':r.verification_work,'reason':r.reason}
            if r.complete:
                z=semantics(r.result) if method.startswith('left') else actual(r.result)
                if z!=expected:errors.append((row,'full_mismatch',z,expected))
                row[method]['values']=len(r.result.values);row[method]['prefix_hits']=r.result.prefix_hits if method.startswith('left') else 0;row[method]['continuation_hits']=r.result.continuation_hits if method.startswith('left') else 0;row[method]['proof_entries']=len(r.result.tree)+len(r.result.values) if method.startswith('left') else len(r.result.nodes)
            for cap in caps:
                x=fn(binding,w,pin,q,laws,total_work_units=cap,budget=FULL)
                if x.complete:
                    wins[str(cap)][method]+=1;z=semantics(x.result) if method.startswith('left') else actual(x.result)
                    if z!=expected:errors.append((row,cap,'cap_mismatch'))
                elif x.result is not None:errors.append((row,cap,'uncertified_exposed'))
                assert x.work<=cap
        scale.append(row)
    w,q,laws=fixture(core,6,[(0,1),(1,2)],direction='left')
    negatives=[('right_linear',*fixture(core,6,[(0,1)],direction='right')),('functional_head',*fixture(core,6,[(0,1)],functional=True)),('stale_law',*fixture(core,6,[(0,1)],stale=True)),('nonlinear',w,q,tuple(core.Law(l.key,('reach','reach'),'step') if l.key=='advance' else l for l in laws)),('intensional_suffix',w,q,laws+(core.Law('new_edge',('jump',),'edge'),)),('no_intensional_query',w,Query('x0','edge'),laws),('guard_conflict',*fixture(core,6,[(0,1)],direction='left',guarded=True,guards=[(0,'yes'),(0,'no')]))]
    neg=[]
    for name,w,q,laws in negatives:
        pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);r=left_regular(binding,w,pin,q,laws,budget=FULL)
        if r.complete or r.tree or r.values:errors.append((name,'unsafe_specialization'))
        neg.append({'case':name,'status':r.status,'reason':r.reason,'work':r.work})
    narrow=[]
    for n in (12,48,96,144):
        w,q,laws=fixture(core,n,[(i,i+1) for i in range(n-1)],direction='left');pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws);row={'n':n}
        for k,f in [('narrow',certified_linear_read),('left',certified_left_regular_read),('left_shared',shared_fn),('left_global',global_fn),('delta',certified_recursive_read)]:
            x=f(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL);row[k]={'work':x.work,'complete':x.complete}
            if not x.complete or (actual(x.result) if k=='delta' else semantics(x.result))!=expected:errors.append((row,'narrow_comparison_mismatch'))
        narrow.append(row)
    return {'narrow_grammar_control':narrow,'random_actual_HKB_cases':len(random_rows),'exact_oracle_both_certified':checks,'shared_exact_oracle':shared_checks,'global_exact_oracle':global_checks,'expanded_ordered_witnesses':expands,'errors':errors,'random':random_rows,'scale':scale,'equal_pooled_certified_caps':wins,'negative_controls':neg}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('scale','random')},indent=2));assert not r['errors']
if __name__=='__main__':main()
