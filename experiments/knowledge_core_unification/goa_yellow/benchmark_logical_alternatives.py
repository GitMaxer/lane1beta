"""Actual HKB independent selected logical alternatives, equal pooled limits."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from math import hypot,fsum
import random,json
try:
    from .logical_alternatives import *
    from .benchmark_proofs_hkb import load_core,OWNER
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin,CatalogBudget
    from .extraction import GraphRequest,NavigationSeed
    from .benchmark_nested_reasoning import oracle as acyclic_oracle
    from .benchmark_recursive_reasoning import oracle as recursive_oracle,S
except ImportError:
    from logical_alternatives import *
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core,OWNER
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,CatalogBudget
    from experiments.knowledge_core_unification.goa_yellow.extraction import GraphRequest,NavigationSeed
    from experiments.knowledge_core_unification.goa_yellow.benchmark_nested_reasoning import oracle as acyclic_oracle
    from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_reasoning import oracle as recursive_oracle,S

FAMILIES=('direct_same','direct_distinct','direct_unknown','flat_same','flat_distinct','flat_union','nested','recursive','recursive_unknown','conflict')
CAPS=(4096,5120,6144,8192,12288,16384,32768,131072)
CB=CatalogBudget(max_work_units=1000000,max_catalog_laws=1024,max_selected_laws=32,max_dependency_roles=1024,max_dependency_depth=16)

def make(b,h,seed,f,n):
    rng=random.Random(seed*701+n);subs=[f'a{i}' for i in range(n)];entities={s:'T' for s in (*subs,'x','y','z','out','other')};rows=[];laws=()
    for i,a in enumerate(subs):
        m=f'm{i}';entities[m]='T';target='x' if f.endswith('same') or f in ('nested','recursive') else 'x' if i%2 else 'y'
        if f.startswith('direct') or f=='conflict':
            if not(f=='direct_unknown' and i==n-1):rows.append((a,'head',target,f'source{i}'))
            if f=='conflict' and i==n-1:rows.append((a,'head','x' if target=='y' else 'y','conflict_source'))
        else:
            rows.append((a,'edge',m,f'source{i}'))
            if f.startswith('recursive'):
                # Variable depth and alternative branch, same actual root
                # slot shape; observed terminal may be absent on all/one.
                u=m
                for j in range(2+rng.randrange(5 if seed%2 else 2)):
                    v=f't{i}_{j}';entities[v]='T';rows.append((u,'edge',v,f'chain{i}_{j}'));u=v
                if f!='recursive_unknown' or i<n-1:rows.append((u,'head',target,f'terminal{i}'))
                if i%2==0 and f=='recursive':rows.append((a,'head',target,f'direct{i}'))
            else:
                rows.append((m,'leaf',target,f'leaf{i}'))
                if f=='flat_union' and i%2==0:rows.append((a,'head','z',f'obs{i}'))
                if f=='nested' and i%3==0:rows.append((a,'head','x',f'obs{i}'))
    if f.startswith('flat'):laws=(h.Law('flat',('edge','leaf'),'head'),)
    elif f=='nested':laws=(h.Law('first',('edge',),'mid'),h.Law('second',('mid','leaf'),'head'))
    elif f.startswith('recursive'):laws=(h.Law('fold',('step',),'head'),h.Law('adv',('edge','head'),'step'))
    roles=(h.Role('head','T','T',f=='conflict'),h.Role('edge','T','T',False),h.Role('leaf','T','T',False),h.Role('mid','T','T',False),h.Role('step','T','T',False))
    facts=tuple(h.Fact(f'f{seed}_{i}',S,a,p,v,s) for i,(a,p,v,s) in enumerate(rows))+(h.Fact('other_scope','OTHER',subs[0],'head','other','unrelated_source'),)
    w=h.Map(entities,roles,facts);relevant=laws
    # Unrelated full caller declaration background raises actual admission
    # work per candidate without altering external cue geometry or oracle.
    noise=(0,24,96)[seed%3]
    if noise:
        roles=(*roles,h.Role('bgLeaf','T','T',False),*(h.Role(f'bg{i}','T','T',False) for i in range(noise)))
        laws=(*laws,*(h.Law(f'noise{i}',('bgLeaf',),f'bg{i}',fit_versions=((S,'unrelated_stale'),) if i%7==0 else ()) for i in range(noise)))
        w=h.Map(entities,roles,facts)
    pin,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=CB)
    # Dense external cue; equal vectors and near ties in actual transformed
    # 64D space. Active-zone outsider and below threshold distractor.
    raw=tuple(rng.uniform(-1,1) for _ in range(64));scale=hypot(*raw);cue=tuple(x/scale for x in raw)
    seeds=[]
    for i,a in enumerate(subs):
        v=cue if i%2==0 else tuple(cue[j]+(1e-8 if j==i else 0.) for j in range(64))
        seeds.append(NavigationSeed(a,0,v))
    seeds.extend((NavigationSeed(subs[0],1,cue),NavigationSeed('out',2,cue),NavigationSeed('other',0,tuple(-x for x in cue))))
    rng.shuffle(seeds);nav=NavigationBatch(OWNER,w.version,S,tuple(seeds));req=GraphRequest(OWNER,w.version,S,('head',),cue=cue,active_zones=(0,1),min_score=.999999,expected_scope_version=w.scope_versions[S]);t=LogicalAlternativeTask(NavigationIntent(req,max_candidates=32,max_seeds=8),pin,laws)
    # Independently specify actual intended selected candidate IDs and exact
    # rank from external cue, not use GOA's selected candidate receipt.
    norm=lambda z:tuple(x/hypot(*z) for x in z)
    qe=norm(cue);hits=[]
    for s in seeds:
        if s.zone not in (0,1):continue
        score=max(-1.,min(1.,fsum(a*b for a,b in zip(qe,norm(s.vector)))))
        if score>=req.min_score:hits.append((s.subject,s.zone,score))
    ranked=[];seen=set()
    for z in sorted(hits,key=lambda x:(-x[2],x[0],x[1])):
        if z[0] not in seen:seen.add(z[0]);ranked.append(z)
    expect={}
    for a in subs:
        fn=recursive_oracle if f.startswith('recursive') else acyclic_oracle
        status,vals=fn(w,Query(a,'head'),relevant)
        status='conflict' if status=='refused' else status
        expect[a]=(status,tuple(sorted((v,'observed' if s=='observed' else 'conditional') for v,s in vals.items())))
    sets=[tuple(v for v,_ in vals) for _,vals in expect.values()]
    invariant=sets[0] if all(status in ('fact','conditional_derived') for status,_ in expect.values()) and all(z==sets[0] for z in sets) else ()
    return w,t,nav,pc,tuple(ranked),expect,invariant

def run_case(b,c,cap,p):
    w,t,nav,pc,rank,expected,invariant=c
    if pc>cap:return {'work':cap,'qualified':0,'complete':0,'invariant':0,'nav_complete':0,'unsafe':0,'nav_work':0,'logical_work':0,'dispatch_work':0}
    r=read_logical_alternatives(b,w,t,nav,budget=cap-pc,policy=p)
    assert r.work+pc<=cap and not r.identity_verified and not r.execution_permitted and not r.write_permitted
    qualified=0
    if r.selected_batch_complete:assert tuple((a.subject,a.zone,a.score) for a in r.alternatives)==rank
    for a in r.alternatives:
        assert not a.identity_verified and not a.execution_permitted and not a.write_permitted
        if a.logical_read is not None:
            assert a.logical_read.primary_qualified and (a.status,a.values)==expected[a.subject],(p,a.subject,a.status,a.values,expected[a.subject])
            qualified+=1
        else:assert not a.values
        # All directly observed root rows are retained; source/context
        # provenance is not inferred from similarity or hidden other scope.
        rows=w.lookup(S,a.subject,t.navigation.request.roles[0]);assert tuple((x.id,x.source,x.context) for x in a.head_observations)==tuple((x.key,x.source,x.scope) for x in rows)
    if r.invariant_conditional_values:assert r.every_candidate_qualified and r.selected_batch_complete and r.invariant_conditional_values==invariant
    return {'work':pc+r.work,'qualified':qualified,'complete':int(r.every_candidate_qualified),'invariant':int(bool(r.invariant_conditional_values)),'nav_complete':int(r.selected_batch_complete),'unsafe':0,'nav_work':r.navigation_work,'logical_work':r.logical_work,'dispatch_work':r.dispatch_work+r.aggregate_work}

def panel(b,h,seeds,sizes):
    rows=[]
    for seed in seeds:
        for f in FAMILIES:
            for n in sizes:
                c=make(b,h,seed,f,n);version=c[0].version
                for cap in CAPS:
                    arms={p:run_case(b,c,cap,p) for p in POLICIES};assert c[0].version==version;rows.append((seed,f,n,cap,arms))
    def summary(rr):return {p:{k:sum(r[4][p][k] for r in rr) for k in ('work','qualified','complete','invariant','nav_complete','unsafe','nav_work','logical_work','dispatch_work')}|{'queries':len(rr),'intents':sum(r[2] for r in rr)} for p in POLICIES}
    regress={}
    for control in ('sequential','fair'):
        for candidate in ('observed_first','observed_fair'):
            g={}
            for seed,f,n,cap,arms in rows:
                for key in ('owner:'+str(seed),'family:'+f,'n:'+str(n),'cap:'+str(cap),'background:'+str(seed%3)):
                    v=g.setdefault(key,[0]*6)
                    for i,k in enumerate(('qualified','complete','invariant')):v[2*i]+=arms[control][k];v[2*i+1]+=arms[candidate][k]
            regress[control+'_vs_'+candidate]={k:v for k,v in g.items() if any(v[i+1]<v[i] for i in (0,2,4))}
    return {'subgroup_regressions':regress,'summary':summary(rows),'by_family':{f:summary([r for r in rows if r[1]==f]) for f in FAMILIES},'by_cap':{str(c):summary([r for r in rows if r[3]==c]) for c in CAPS},'by_background':{str(k):summary([r for r in rows if r[0]%3==k]) for k in range(3)},'seeds':tuple(seeds),'sizes':sizes}

def run(h):
    b=bind_hkb_read(h.read);a=panel(b,h,range(334101,334105),(2,4));c=panel(b,h,range(335201,335204),(3,5))
    return {'source_sha256':sha256(Path(__file__).with_name('logical_alternatives.py').read_bytes()).hexdigest(),'primary':a,'confirmation':c,'scope':'actual pinned HKB independent external batch rank and per-subject closure; invariant conditional only selected batch, no identity or truth'}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
