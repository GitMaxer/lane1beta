"""Fresh actual HKB nonlinear transitive copy-SCC vs strong generic closure."""
import argparse,json,random
from itertools import product
from collections import Counter,defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .transitive_copy_scc import certified_transitive_scc_read,expand_transitive_witness,verify_expanded_transitive_witness
from .test_transitive_copy_scc import fixture


def finite_oracle(world,q,laws):
    """Independent global finite bit-row Datalog closure for test only.

    No copy-SCC or transitivity shortcut. Every declared rule is applied to
    actual current relation masks until no change. Observed-only guards.
    Test population has no actual functional clash (named controls separate).
    """
    names=tuple(world.entities);ix={x:i for i,x in enumerate(names)};n=len(names);obs=defaultdict(lambda:[0]*n)
    for f in world.facts:
        if f.scope==S:obs[f.role][ix[f.subject]]|=1<<ix[f.obj]
    by=defaultdict(list)
    for l in laws:by[l.head].append(l)
    relevant=set();todo=[q.predicate]
    while todo:
        h=todo.pop()
        if h in relevant:continue
        relevant.add(h);todo.extend(p for l in by[h] for p in l.path if p in by)
    selected=[l for l in laws if l.head in relevant]
    if any(world.scope_versions.get(scope)!=v for l in selected for scope,v in l.fit_versions):return 'refused',{}
    rel={p:list(obs[p]) for p in world.schema};types={k:tuple(i for i,a in enumerate(names) if world.entities[a]==k) for k in set(world.entities.values())}
    for _ in range(1000):
        changed=False
        for l in selected:
            h=rel[l.head];r=world.schema[l.head]
            for i in types[r.domain]:
                if l.guard:
                    p,z=l.guard;g=obs[p][i]
                    if g.bit_count()>1:return 'refused',{}
                    if not g&(1<<ix[z]):continue
                front=1<<i
                for p in l.path:
                    nextmask=0;rows=rel[p];x=front
                    while x:
                        bit=x&-x;x^=bit;nextmask|=rows[bit.bit_length()-1]
                    front=nextmask
                    if not front:break
                new=front&~h[i]
                if new:h[i]|=new;changed=True
        if not changed:break
    else:raise AssertionError('finite independent oracle convergence')
    i=ix[q.subject];row=rel[q.predicate][i];direct=obs[q.predicate][i];values={a:'observed' if direct>>j&1 else 'conditional_law' for j,a in enumerate(names) if row>>j&1}
    return 'unknown' if not row else 'fact' if row&~direct==0 else 'conditional_derived',values


def fresh(c,seed):
    rng=random.Random(seed);n=rng.randrange(3,10);roles_n=rng.randrange(2,7);edges=[(a,b) for a,b in product(range(n),repeat=2) if rng.random()<rng.uniform(.06,.30)]
    guarded=seed%3!=0;guards=[(a,rng.choice(('yes','no'))) for a in range(n) if rng.random()<.7]
    extra=[(f'x{a}',f'h{rng.randrange(roles_n)}',f'x{b}','actual-role-seed') for a,b in product(range(n),repeat=2) if rng.random()<.055]
    for a in range(n):
        if rng.random()<.45:extra.extend(((f'x{a}','p',f'y{a}','typed-left'),(f'y{a}','q',f'x{rng.randrange(n)}','typed-right')))
    w,q,laws=fixture(c,n,edges,roles_n=roles_n,guarded=guarded,guards=guards,extra=extra,terminal=seed%8!=0,ternary=seed%4==0)
    # Genuine different copy graphs, multiple competing copies and pure
    # concat declarations (all retained and checked), not ring relabel only.
    for j in range(rng.randrange(1,roles_n+1)):
        a,d=rng.sample(range(roles_n),2);laws+= (c.Law(f'copy-alt{j}',(f'h{a}',),f'h{d}'),)
    if seed%3==0:
        h=rng.randrange(roles_n);rest=[r for r in range(roles_n) if r!=h];laws+=(c.Law('alt-binary',tuple(f'h{rng.choice(rest)}' for _ in range(2)),f'h{h}'),)
    # Unrelated stale law may exist but not be selected. Schema/entity content
    # fixed by actual Map; actual observations in other scope never copied.
    if seed%7==0:
        w=c.Map(w.entities,w.roles+(c.Role('aux','T','T',False),c.Role('auxleaf','T','T',False)),w.facts+(c.Fact('other-row','other','x0','h0','x1','foreign-scope'),));laws+=(c.Law('unrelated-stale',('auxleaf',),'aux',fit_versions=(('other','stale'),)),)
    if seed%5==0 and S in w.scope_versions:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) if l.key!='unrelated-stale' and rng.random()<.4 else l for l in laws)
    q=Query(f'x{rng.randrange(n)}',f'h{rng.randrange(roles_n)}');target=f'x{rng.randrange(n)}'
    return w,q,laws,target


def scaling(c,n,r,reg,seed):
    rng=random.Random(seed);edges=[(i,i+1) for i in range(n-1)];guarded=reg=='guarded';guards=[];extra=[]
    if reg=='cycle':edges.append((n-1,0))
    if reg in ('branch','guarded'):edges.extend((i,i+3) for i in range(n-3))
    if reg=='dense':edges.extend((i,j) for i,j in product(range(n),repeat=2) if rng.random()<.08)
    if reg=='typed':
        # Every chain link grounded by mixed actual SCC seed (different role)
        # or two-hop typed terminal, no trivial uniform extensional traversal.
        retained=[]
        for i,j in edges:
            if i%3==0:extra.append((f'x{i}',f'h{i%r}',f'x{j}','actual-role'))
            elif i%3==1:extra.extend(((f'x{i}','p',f'y{i}','typed-left'),(f'y{i}','q',f'x{j}','typed-right')))
            else:retained.append((i,j))
        edges=retained
    if guarded:
        guards=[(i,'yes' if i%9 else 'no') for i in range(n) if i%11]
        # Preserve some current grounding across inactive/missing terminal
        # guards, while others limit graph reach.
        extra.extend((f'x{i}',f'h{i%r}',f'x{i+1}','actual-role') for i in range(n-1) if i%11==0 or i%9==0)
    extra.extend((f'x{i}',f'h{(i+1)%r}',f'x{(i+1)%n}','actual-additional') for i in range(0,n,17) if i+1<n)
    w,q,laws=fixture(c,n,edges,roles_n=r,guarded=guarded,guards=guards,extra=extra,ternary=True)
    # Additional deterministic copy shortcut and second pure concat.
    if r>2:laws+=(c.Law('copy-shortcut',('h0',),'h2'),c.Law('alternative-binary',('h0','h2'),'h1'))
    return w,q,laws,f'x{n-1}'


def run(c,cases=None):
    b=bind_hkb_read(c.read);rows=[];tot=Counter();caps=(1024,4096,16384,65536,262144,1000000);coverage={str(cap):Counter() for cap in caps}
    if cases is None:
        cases=[]
        for i in range(160):
            seed=11023117+i*337;w,q,laws,target=fresh(c,seed);cases.append((seed,'small',len(w.entities),* (w,q,laws,target)))
        for i,(n,r,reg) in enumerate(product((12,24,48,96),(2,4),('chain','cycle','branch','dense','guarded','typed'))):
            seed=12033181+i*313;cases.append((seed,reg,n,*scaling(c,n,r,reg,seed)))
    for i,(seed,reg,n,w,q,laws,target) in enumerate(cases):
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=finite_oracle(w,q,laws);row={'seed':seed,'regime':reg,'n':n,'expected_values':len(expected[1])}
        a=certified_transitive_scc_read(b,w,pin,q,laws,total_work_units=1000000,budget=FULL)
        assert a.complete,(seed,reg,a.reason)
        assert (a.status,{v.object:v.status for v in a.result.values})==expected
        row['specialized']={'complete':a.complete,'work':a.work,'read':a.read_work,'verify':a.verification_work,'compact_entries':len(a.result.tree)+len(a.result.values)+int(a.result.root_cycle is not None),'max_rank_bound':max((v.rank_bound for v in a.result.values),default=0),'rows':a.result.rows,'slots':a.result.slots}
        tot['actual_worlds']+=1;tot['specialized_oracle_checks']+=1
        for method in ('delta','dirty_scan','scan'):
            z=certified_recursive_read(b,w,pin,q,laws,total_work_units=1000000,budget=FULL,method=method,completeness_mode='closure')
            row[method]={'complete':z.complete,'work':z.work,'read':z.read_work,'verify':z.verification_work,'reason':z.reason}
            if z.complete:
                assert (z.status,{v:z.result.nodes[j].kind for v,j in z.result.values})==expected and z.result.missing_guards==a.result.missing_guards
                tot['generic_exact_checks']+=1;row[method]['nodes']=len(z.result.nodes);row[method]['max_rank']=max((z.result.nodes[j].rank for _,j in z.result.values),default=0)
        # Every small result witness, plus predetermined scaling far target
        # if present, independently replay actual ordered rows and law ranks.
        selected=list(expected[1]) if reg=='small' else [target] if target in expected[1] else []
        aw=0;vw=0;maxrank=0;nodes=0
        for t in selected:
            x=expand_transitive_witness(a.result,t,total_work_units=1000000,budget=FULL);assert x.complete,x.reason
            v=verify_expanded_transitive_witness(b,w,laws,a.result,x,pin=pin,query=q,budget=FULL);assert v.ok,v.reason
            aw+=x.work;vw+=v.work;nodes+=len(x.nodes);maxrank=max(maxrank,x.nodes[-1].rank);tot['expanded_actual_witnesses']+=1
        row['selected_witnesses']={'count':len(selected),'expand_work':aw,'verify_work':vw,'nodes':nodes,'max_actual_rank':maxrank,'base_plus_witness':a.work+aw+vw,'scope':'all small values; predefined far target if present on scaling'}
        for cap in caps:
            for method in ('specialized','delta','dirty_scan','scan'):
                z=row[method]
                if z['complete'] and z['work']<=cap:coverage[str(cap)][method]+=1
        # Actual low-cap replay sample incl both small and scaling; hard
        # structural failures never converted to successful lower thresholds.
        if i%10==0:
            for cap in caps[:-1]:
                z=certified_transitive_scc_read(b,w,pin,q,laws,total_work_units=cap,budget=FULL);assert z.complete==(a.work<=cap) and z.work<=cap and (z.complete or z.result is None);tot['actual_specialized_cap_replays']+=1
                d=certified_recursive_read(b,w,pin,q,laws,total_work_units=cap,budget=FULL,method='delta');assert d.complete==(row['delta']['complete'] and row['delta']['work']<=cap);tot['actual_generic_cap_replays']+=1
        rows.append(row)
    ratios={}
    for reg in sorted({z['regime'] for z in rows}):
        rr=[z for z in rows if z['regime']==reg];paired=[]
        for z in rr:
            gs=[z[k]['work'] for k in ('delta','dirty_scan','scan') if z[k]['complete']]
            if gs:paired.append((z['specialized']['work'],min(gs)))
        ratios[reg]={'n':len(rr),'paired':len(paired),'wins':sum(a<b for a,b in paired),'median_ratio':median(a/b for a,b in paired) if paired else None,'specialized_work':sum(a for a,b in paired),'strong_generic_work':sum(b for a,b in paired),'specialized_complete':len(rr),'generic_any_complete':len(paired)}
    return {'summary':dict(tot),'rows':rows,'ratios':ratios,'measured_work_cap_coverage':{k:dict(v) for k,v in coverage.items()},'scope':'actual pinned HKB, all relevant declarations and independent current compact closure; strongest generic delta/dirty/full scan same complete proof objective; explicit separate materialized witness costs, no native or knowledge writes'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
