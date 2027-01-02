"""Fresh actual HKB right-linear product automaton vs general certified delta."""
import argparse,json,random
from itertools import product
from collections import Counter
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import oracle,actual,FULL,S,fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .linear_recursive import certified_linear_read
from .regular_recursive import certified_regular_read,regular_recursive,verify_regular,expand_regular_witness

def semantics(r):return r.status,{v.object:v.status for v in r.values}

def check_expanded(w,laws,r,steps,v):
    by={l.key:l for l in laws}
    for i,n in enumerate(steps):
        if n.kind=='observed':
            rows=tuple(f for f in w.lookup(S,n.subject,n.predicate) if f.obj==n.object)
            assert rows and n.rank==0 and [(f.key,f.source) for f in rows]==[(f.id,f.source) for f in n.receipts]
            assert all(f.version==w.version and f.scope_version==w.scope_versions[S] for f in n.receipts)
        else:
            l=by[n.law];assert n.predicate==l.head and all(0<=j<i for j in n.children) and len(l.path)==len(n.children)
            current=n.subject
            for p,j in zip(l.path,n.children):
                c=steps[j];assert c.predicate==p and c.subject==current;current=c.object
            if l.guard:
                g=steps[n.guard];assert 0<=n.guard<i and g.kind=='observed' and (g.subject,g.predicate,g.object)==(n.subject,*l.guard)
            else:assert n.guard is None
            assert current==n.object and n.rank==1+max(steps[j].rank for j in n.children)
    assert (steps[-1].subject,steps[-1].predicate,steps[-1].object)==(r.query.subject,r.query.predicate,v.object)

def mixed(core,seed):
    rng=random.Random(seed);k=rng.randrange(1,4);domains=[f'K{i}' for i in range(k)];entities={};names={}
    for d in domains:
        names[d]=[f'{d}x{i}' for i in range(rng.randrange(2,7))];entities.update({a:d for a in names[d]})
    values=[f'v{i}' for i in range(rng.randrange(3,10))];entities.update({v:'V' for v in values});entities.update({'yes':'Flag','no':'Flag'})
    n=rng.randrange(max(2,k),6);heads=[f'h{i}' for i in range(n)];hd={h:domains[i%k] for i,h in enumerate(heads)}
    er={(a,b):f'e{a}_{b}' for a,b in product(domains,repeat=2)};tr={a:f'out{a}' for a in domains};gr={a:f'g{a}' for a in domains}
    roles=tuple(core.Role(h,hd[h],'V',False) for h in heads)+tuple(core.Role(p,a,b,False) for (a,b),p in er.items())+tuple(core.Role(p,a,'V',False) for a,p in tr.items())+tuple(core.Role(p,a,'Flag',True) for a,p in gr.items())
    rows=[]
    for (a,b),p in er.items():
        rows.extend((u,p,v,f'e{rng.randrange(5)}') for u,v in product(names[a],names[b]) if rng.random()<.23)
    for a in domains:
        rows.extend((u,tr[a],v,f't{rng.randrange(4)}') for u,v in product(names[a],values) if rng.random()<.16)
        rows.extend((u,gr[a],rng.choice(('yes','no')),'gs') for u in names[a] if rng.random()<.7)
    for h in heads:rows.extend((u,h,v,'direct') for u,v in product(names[hd[h]],values) if rng.random()<.035)
    if rows and seed%7==0:
        u,p,v,_=rng.choice([x for x in rows if x[1] not in gr.values()] or rows);rows.append((u,p,v,'corroborating'))
    facts=tuple(core.Fact(f'f{i}',S,u,p,v,src) for i,(u,p,v,src) in enumerate(rows));w=core.Map(entities,roles,facts)
    laws=[]
    def chain(a,b,length):
        if length==0:return ()
        mids=[rng.choice(domains) for _ in range(length-1)];d=[a,*mids,b];return tuple(er[x,y] for x,y in zip(d,d[1:]))
    for i,h in enumerate(heads):
        tail=heads[(i+1)%n];a,b=hd[h],hd[tail];length=rng.randrange(0 if a==b else 1,4)
        laws.append(core.Law(f'cycle{i}',chain(a,b,length)+(tail,),h,guard=(gr[a],'yes') if rng.random()<.35 else None))
        if rng.random()<.8:
            d=rng.choice(domains);length=rng.randrange(0 if a==d else 1,4);laws.append(core.Law(f'term{i}',chain(a,d,length)+(tr[d],),h,guard=(gr[a],'yes') if rng.random()<.2 else None))
        if rng.random()<.7:
            tail=rng.choice([x for x in heads if x!=h]);b=hd[tail];length=rng.randrange(0 if a==b else 1,4);laws.append(core.Law(f'alt{i}',chain(a,b,length)+(tail,),h,guard=(gr[a],'yes') if rng.random()<.25 else None))
    return w,Query(names[hd[heads[0]]][0],heads[0]),tuple(laws)

def scaling(core,n,variant,states):
    # Mixed type product states: h_i maps type i to shared value type.
    rng=random.Random(47000+n+states);domains=[f'K{i}' for i in range(states)];entities={f'x{i}':domains[i%states] for i in range(n)}|{f'v{i}':'V' for i in range(n)}|{'yes':'Flag','no':'Flag'}
    er={(a,b):f'e{a}_{b}' for a,b in product(domains,repeat=2)};tr={a:f'out{a}' for a in domains};gr={a:f'g{a}' for a in domains};hr={a:f'h{a}' for a in domains}
    roles=tuple(core.Role(p,a,b,False) for (a,b),p in er.items())+tuple(core.Role(p,a,'V',False) for a,p in tr.items())+tuple(core.Role(p,a,'V',False) for a,p in hr.items())+tuple(core.Role(p,a,'Flag',True) for a,p in gr.items())
    edges={(i,i+1) for i in range(n-1)}
    if variant=='cycle':edges.add((n-1,0))
    if variant in ('branch','guarded'):
        jump=3 if states==2 else 2;edges.update((i,i+jump) for i in range(n-jump))
    if variant=='dense':edges.update((a,b) for a,b in product(range(n),repeat=2) if rng.random()<.085 and a%states!=b%states)
    rows=[(f'x{i}',er[domains[i%states],domains[j%states]],f'x{j}','edge') for i,j in sorted(edges)]
    rows.extend((f'x{i}',tr[domains[i%states]],f'v{i}','seed') for i in range(n))
    rows.extend((f'x{i}',hr[domains[i%states]],f'v{i}','external') for i in range(0,n,11))
    if variant=='guarded':rows.extend((f'x{i}',gr[domains[i%states]],'yes' if i%7 else 'no','guard') for i in range(n) if i%9)
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts);laws=[]
    for i,a in enumerate(domains):
        laws.append(core.Law(f'term{i}',(tr[a],),hr[a]))
        for j,b in enumerate(domains):
            if a==b:continue
            guard=(gr[a],'yes') if variant=='guarded' and ((states==2 and i==1) or (states>2 and (j-i)%states!=1)) else None
            laws.append(core.Law(f'next{i}_{j}',(er[a,b],hr[b]),hr[a],guard=guard))
        # Additional typed prefix of length two, different nonterminal tail.
        if states>2:
            b=domains[(i+1)%states];c=domains[(i+2)%states]
            laws.append(core.Law(f'skip{i}',(er[a,b],er[b,c],hr[c]),hr[a]))
    return w,Query('x0',hr[domains[0]]),tuple(laws)

def run(core):
    binding=bind_hkb_read(core.read);errors=[];checks=expands=0;random_rows=[]
    for seed in range(21500,21740):
        w,q,laws=mixed(core,seed);pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws)
        a=certified_regular_read(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL);b=certified_recursive_read(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
        if not a.complete or semantics(a.result)!=expected or not b.complete or actual(b.result)!=expected:errors.append((seed,a.reason,b.reason,expected))
        else:
            checks+=1
            for v in a.result.values:check_expanded(w,laws,a.result,expand_regular_witness(a.result,v.object),v);expands+=1
        random_rows.append({'seed':seed,'regular':a.work,'delta':b.work,'states':len(a.result.tree) if a.complete else 0,'values':len(a.result.values) if a.complete else 0})
    scale=[];caps=(1024,4096,16384,65536,262144,1000000);wins={str(c):Counter() for c in caps}
    for n,variant,states in product((12,24,48,96,144),('chain','cycle','branch','dense','guarded'),(2,3)):
        w,q,laws=scaling(core,n,variant,states);pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws)
        row={'n':n,'variant':variant,'automaton_roles':states}
        for method,fn in (('regular',certified_regular_read),('delta',certified_recursive_read)):
            r=fn(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
            row[method]={'complete':r.complete,'work':r.work,'read_work':r.read_work,'verification_work':r.verification_work,'reason':r.reason}
            if r.complete:
                z=semantics(r.result) if method=='regular' else actual(r.result)
                if z!=expected:errors.append((row,'full_mismatch',z,expected))
                row[method]['values']=len(r.result.values);row[method]['proof_entries']=len(r.result.tree)+len(r.result.values) if method=='regular' else len(r.result.nodes)
            for cap in caps:
                x=fn(binding,w,pin,q,laws,total_work_units=cap,budget=FULL)
                if x.complete:
                    wins[str(cap)][method]+=1;z=semantics(x.result) if method=='regular' else actual(x.result)
                    if z!=expected:errors.append((row,cap,'cap_mismatch'))
                elif x.result is not None:errors.append((row,cap,'uncertified_exposed'))
                assert x.work<=cap
        scale.append(row)
    w,q,laws=fixture(core,6,[(0,1),(1,2)],direction='right')
    negatives=[('left_linear',*fixture(core,6,[(0,1)],direction='left')),('functional_head',*fixture(core,6,[(0,1)],functional=True)),('stale_law',*fixture(core,6,[(0,1)],stale=True)),('nonlinear',w,q,tuple(core.Law(l.key,('reach','reach'),'step') if l.key=='advance' else l for l in laws)),('intensional_prefix',w,q,laws+(core.Law('new_edge',('jump',),'edge'),)),('no_intensional_query',w,Query('x0','edge'),laws),('guard_conflict',*fixture(core,6,[(0,1)],direction='right',guarded=True,guards=[(0,'yes'),(0,'no')]))]
    neg=[]
    for name,w,q,laws in negatives:
        pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);r=regular_recursive(binding,w,pin,q,laws,budget=FULL)
        if r.complete or r.tree or r.values:errors.append((name,'unsafe_specialization'))
        neg.append({'case':name,'status':r.status,'reason':r.reason,'work':r.work})
    narrow=[]
    for n in (12,48,96,144):
        w,q,laws=fixture(core,n,[(i,i+1) for i in range(n-1)],direction='right');pin,_=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S);expected=oracle(w,q,laws);row={'n':n}
        for k,f in [('narrow',certified_linear_read),('regular',certified_regular_read),('delta',certified_recursive_read)]:
            x=f(binding,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL);row[k]={'work':x.work,'complete':x.complete}
            if not x.complete or (actual(x.result) if k=='delta' else semantics(x.result))!=expected:errors.append((row,'narrow_comparison_mismatch'))
        narrow.append(row)
    return {'narrow_grammar_control':narrow,'random_actual_HKB_cases':len(random_rows),'exact_oracle_both_certified':checks,'expanded_ordered_witnesses':expands,'errors':errors,'random':random_rows,'scale':scale,'equal_pooled_certified_caps':wins,'negative_controls':neg}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('scale','random')},indent=2));assert not r['errors']
if __name__=='__main__':main()
