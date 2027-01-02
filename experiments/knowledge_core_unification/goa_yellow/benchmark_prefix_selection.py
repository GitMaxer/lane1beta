"""Actual current exact right-regular operator headroom and gated policy."""
import argparse,random,json
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from dataclasses import replace
from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core,OWNER
from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_reasoning import FULL,S,oracle,fixture as narrow_fixture
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,CatalogBudget
from experiments.knowledge_core_unification.goa_yellow.proofs import Query
from experiments.knowledge_core_unification.goa_yellow.regular_recursive import certified_regular_read
from experiments.knowledge_core_unification.goa_yellow.regular_prefix import certified_prefix_regular
from experiments.knowledge_core_unification.goa_yellow.recursive_portfolio import recursive_portfolio_read
from experiments.knowledge_core_unification.goa_yellow.benchmark_regular_recursive import semantics
from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_reasoning import actual
CAPS=(4096,16384,65536,262144,524288);MODES=('cold','prefix','portfolio')
SPLITS={'fit':489101,'cal':490101,'gate':491101,'held':492101}
FAMILIES=('narrow','shared','mixed','disjoint')
CB=CatalogBudget()
def fixture(h,family,seed,shift):
    rng=random.Random(seed)
    n=rng.randrange(4,17)
    if family=='narrow':
        # Ring/chords in training, funnel/hub in held; actual narrow exact law.
        edges=[]
        for a in range(n):
            picks={((a+1)%n)} if not shift else {0 if a else n-1}
            if rng.random()<.6:picks.add(rng.randrange(n))
            edges.extend((a,b) for b in sorted(picks))
        return narrow_fixture(h,n,edges,direction='right',seed=seed%5!=0)
    ds=('A','B');buckets={d:[f'{d}{i}' for i in range(n)] for d in ds}
    entities={a:d for d,ns in buckets.items() for a in ns}|{f'v{i}':'V' for i in range(n+3)}|{'yes':'Flag','no':'Flag'}
    roles={};rows=[];laws=[];width=rng.choice((2,3))
    def role(name,d,t,func=False):roles[name]=h.Role(name,d,t,func);return name
    # Alternating domain ladder; every grammar role has fresh local topology.
    def ext(name,d,t):
        if name in roles:return name
        role(name,d,t)
        for i,u in enumerate(buckets[d]):
            if rng.random() < (.15 if not shift else .10):continue
            if shift and seed%2:
                cand=[buckets[t][0],buckets[t][rng.randrange(n)]]
            elif shift:
                cluster=i//3;local=buckets[t][cluster*3:min(n,cluster*3+3)]
                cand=rng.sample(local,min(len(local),rng.randint(1,3)))
                if rng.random()<.3:cand.append(buckets[t][rng.randrange(n)])
            else:
                cand=[buckets[t][(i+1)%n]]
                cand.extend(rng.sample(buckets[t],rng.randrange(min(3,n))))
            for v in sorted(set(cand)):
                rows.append((S,u,name,v,f'src{rng.randrange(11)}'))
                if rng.random()<.08:rows.append((S,u,name,v,'independent'))
        return name
    heads={(d,i):role(f'h{d}{i}',d,'V') for d in ds for i in range(width)}
    guards={d:role(f'g{d}',d,'Flag',True) for d in ds}
    terms={d:role(f't{d}',d,'V') for d in ds}
    grounded=(seed%5!=0)
    for d in ds:
        for i,a in enumerate(buckets[d]):
            if rng.random()<(.9 if not shift else .6):
                rows.append((S,a,guards[d],'yes' if rng.random()<(.6 if not shift else .2+.6*(seed%2)) else 'no','guard'))
            if grounded and rng.random()<.35:rows.append((S,a,terms[d],f'v{rng.randrange(n+3)}','terminal'))
            if grounded and rng.random()<.05:rows.append((S,a,heads[d,rng.randrange(width)],f'v{rng.randrange(n+3)}','direct'))
    for i,d in enumerate(ds):
        t=ds[1-i]
        for j in range(width):
            for k in range(width):
                # Shared group also crosses nonterminal head; mixed includes
                # singleton group and common group based on law index.
                group='common' if family=='shared' or family=='mixed' and (j+k)%3 else f'{j}_{k}'
                a=ext(f'a{d}{group}',d,t);b=ext(f'b{d}{group}',t,t)
                p=(a,b)
                if seed%3==0 or family=='shared' and seed%4==0:p+=(ext(f'c{d}{group}',t,t),)
                guard=(guards[d],rng.choice(('yes','no'))) if rng.random()<.5 else None
                laws.append(h.Law(f'law{d}{j}_{k}',p+(heads[t,k],),heads[d,j],guard=guard))
            laws.append(h.Law(f'term{d}{j}',(terms[d],),heads[d,j]))
    # Background same entity/role different current scope must never contribute.
    for i in range(10):rows.append(('other',buckets['A'][i%n],terms['A'],f'v{i%(n+3)}','other'))
    # Ensure primary scope exists even on an ungrounded sparse generation.
    if not any(s==S for s,*_ in rows):rows.append((S,buckets['A'][0],guards['A'],'no','guard'))
    facts=tuple(h.Fact(f'f{k}',s,a,p,v,src) for k,(s,a,p,v,src) in enumerate(rows))
    return h.Map(entities,tuple(roles.values()),facts),Query(buckets['A'][rng.randrange(n)],heads['A',0]),tuple(laws)

def features(world,q,laws):
    # All declared reachable grammar in these fixtures. No observation.
    meter=1;heads=set()
    for l in laws:meter+=2;heads.add(l.head)
    counts=Counter();prefixes=[];root=guarded=0
    for l in laws:
        meter+=4+len(l.path)
        p=l.path[:-1] if l.path[-1] in heads else l.path
        d=world.schema[l.head].domain;meter+=2
        root+=int(l.head==q.predicate);guarded+=int(l.guard is not None)
        prefixes.append((d,p))
        for i in range(2,len(p)+1):meter+=1+i;counts[d,p[:i]]+=1
    overlap=0;mx=0
    for d,p in prefixes:
        meter+=1;shared=False
        for i in range(2,len(p)+1):
            meter+=1+i;v=counts[d,p[:i]];mx=max(mx,v);shared|=v>1
        overlap+=int(shared)
    meter+=len(heads)+len(prefixes)+len(counts)+8
    return dict(laws=len(laws),heads=len(heads),hops=sum(len(p) for _,p in prefixes),overlap=overlap/len(laws),multiplicity=mx,guard=guarded/len(laws),root=root),meter

def rule(f):
    return 'portfolio' if f['laws']<=3 else 'prefix' if f['laws']>=4 and f['overlap']>=.5 else 'cold'
def route(b,w,q,laws,cap,mode,fee,expected):
    if fee>cap:return [False,cap,'deferred','feature_budget']
    avail=cap-fee
    try:p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=replace(CB,max_work_units=min(avail,CB.max_work_units)))
    except ValueError as e:return [False,cap,'deferred','pin:'+str(e)]
    remain=avail-pc
    kwargs=dict(total_work_units=remain,budget=FULL)
    if mode=='cold':r=certified_regular_read(b,w,p,q,laws,**kwargs)
    elif mode=='prefix':r=certified_prefix_regular(b,w,p,q,laws,**kwargs,query_wide=True,shared_verify=True,min_shared_prefix=2)
    else:r=recursive_portfolio_read(b,w,p,q,laws,**kwargs)
    used=fee+pc+r.work
    assert used<=cap and not r.execution_permitted and not r.write_permitted
    if r.complete:
        if mode!='portfolio' or r.operator=='right_regular':got=semantics(r.result)
        elif r.operator=='generic':got=actual(r.result)
        else:got=(r.result.status,{x.object:x.status for x in r.result.values})
        assert got==expected,(mode,got,expected)
    else:assert r.result is None
    return [r.complete,used,r.status,r.reason]
def build(h,b,part):
    rows=[];base=SPLITS[part]
    for j,fam in enumerate(FAMILIES):
        for i in range(8):
            seed=base+j*100+i*7;w,q,laws=fixture(h,fam,seed,part=='held')
            f,fee=features(w,q,laws);expected=oracle(w,q,laws);assert expected[0]!='refused'
            trials={}
            for cap in CAPS:
                trials[str(cap)]={m:{v:route(b,w,q,laws,cap,m,p,expected) for v,p in [('free',0),('rule',fee+1),('learn',fee+5)]} for m in MODES}
            rows.append(dict(seed=seed,family=fam,features=f,fee=fee,expected_status=expected[0],expected_count=len(expected[1]),trials=trials))
    return rows
def flat(rows,action,fee):
    return [(r['seed'],r['family'],cap,r['trials'][str(cap)][action(r,cap)][fee]) for r in rows for cap in CAPS]
def metrics(rs):
    return dict(n=len(rs),qualified=sum(t[3][0] for t in rs),work=sum(t[3][1] for t in rs),completed_work=sum(t[3][1] for t in rs if t[3][0]))
def delta(a,b):
    # Lex coverage; work only matched qualified observations. Never reward faster refusal.
    group=defaultdict(lambda:[0,0]);gain=loss=old=new=0
    for x,y in zip(a,b):
        assert x[:3]==y[:3]
        p,q=x[3],y[3]
        gain+=int(q[0] and not p[0]);loss+=int(p[0] and not q[0])
        group[(x[1],x[2])][0]+=int(p[0]);group[(x[1],x[2])][1]+=int(q[0])
        if p[0] and q[0]:old+=p[1];new+=q[1]
    return dict(gain=gain,loss=loss,net=gain-loss,matched_old=old,matched_new=new,saving=(old-new)/old if old else 0,group_losses={str(k):v for k,v in group.items() if v[1]<v[0]})
def score(z):return (-sum(t[3][0] for t in z),sum(t[3][1] for t in z if t[3][0]))
def oracle_choose(r,cap,fee):
    return min(MODES,key=lambda m:(not r['trials'][str(cap)][m][fee][0],r['trials'][str(cap)][m][fee][1],m))
def freeze_static(fit):
    return {cap:min(MODES,key=lambda m:(-sum(r['trials'][str(cap)][m]['free'][0] for r in fit),sum(r['trials'][str(cap)][m]['free'][1] for r in fit if r['trials'][str(cap)][m]['free'][0]),m)) for cap in CAPS}
def controls(rows,static):
    z={m:flat(rows,lambda r,c,m=m:m,'free') for m in MODES}
    z['fixed_cap']=flat(rows,lambda r,c:static[c],'free')
    z['shape_rule']=flat(rows,lambda r,c:rule(r['features']),'rule')
    for f in ('free','rule','learn'):z['oracle_'+f]=flat(rows,lambda r,c,f=f:oracle_choose(r,c,f),f)
    return z
def support(d):return d['net']>=3 or d['saving']>.05
def gate(control,cand):
    d=delta(control,cand)
    return not d['group_losses'] and d['loss']==0 and (d['net']>=3 or d['saving']>=.05)
THR={'overlap':(.25,.5,.75),'guard':(.25,.5,.75),'laws':(2,4,8,16),'heads':(2,4,8,16),'hops':(2,4,8,16),'multiplicity':(2,4,8,16),'root':(2,4,8,16),'cap':CAPS[:-1]}
def feat(r,c,k):return c if k=='cap' else r['features'][k]
def train(fit,cal,static):
    # All thresholds predefined; one stump, two leaves, no continuous fit.
    bounds={k:(min(r['features'][k] for r in fit),max(r['features'][k] for r in fit)) for k in fit[0]['features']}
    candidates=[]
    for k,ts in THR.items():
        for t in ts:
            choices=[]
            for side in (False,True):
                members=[(r,c) for r in fit for c in CAPS if (feat(r,c,k)>t)==side]
                if len({r['seed'] for r,c in members})<8:break
                choices.append(min(MODES,key=lambda m:(-sum(r['trials'][str(c)][m]['learn'][0] for r,c in members),sum(r['trials'][str(c)][m]['learn'][1] for r,c in members if r['trials'][str(c)][m]['learn'][0]),m)))
            if len(choices)==2:candidates.append(dict(k=k,t=t,actions=choices,bounds=bounds))
    fixed=controls(cal,static)
    passed=[]
    for m in candidates:
        res=flat(cal,lambda r,c,m=m:action(m,r,c),'learn')
        if all(gate(fixed[k],res) for k in ('fixed_cap','shape_rule')):passed.append((score(res),str(m),m))
    return (min(passed)[2] if passed else None),len(candidates),len(passed)
def action(m,r,c):
    if any(not a<=r['features'][k]<=b for k,(a,b) in m['bounds'].items()):return rule(r['features'])
    return m['actions'][int(feat(r,c,m['k'])>m['t'])]
def summarize(rows,static,model=None):
    z=controls(rows,static)
    if model:z['learner']=flat(rows,lambda r,c:action(model,r,c),'learn')
    return {'metrics':{k:metrics(v) for k,v in z.items()},'delta_fixed':{k:delta(z['fixed_cap'],v) for k,v in z.items()},'delta_rule':{k:delta(z['shape_rule'],v) for k,v in z.items()},'by_family_cap':{f+':'+str(c):{k:metrics([x for x in v if x[1]==f and x[2]==c]) for k,v in z.items()} for f in FAMILIES for c in CAPS}}
def run(h):
    b=bind_hkb_read(h.read);fit=build(h,b,'fit');cal=build(h,b,'cal');static=freeze_static(fit)
    zf=controls(fit,static);zc=controls(cal,static)
    try_model=all(support(delta(z['fixed_cap'],z['oracle_free'])) for z in (zf,zc))
    model,ncand,npass=train(fit,cal,static) if try_model else (None,0,0)
    gate_rows=build(h,b,'gate');g=controls(gate_rows,static)
    model_gate=bool(model and all(gate(g[k],flat(gate_rows,lambda r,c:action(model,r,c),'learn')) for k in ('fixed_cap','shape_rule')))
    held=build(h,b,'held') # no tuning afterwards
    parts=dict(fit=fit,cal=cal,gate=gate_rows,held=held)
    import experiments.knowledge_core_unification.goa_yellow as pkg
    pins={n:sha256((Path(pkg.__file__).parent/n).read_bytes()).hexdigest() for n in ('regular_prefix.py','regular_prefix_verify.py','regular_recursive.py','recursive_portfolio.py','recursive_reasoning.py','law_catalog.py')}
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('PREFIX_SELECTION_PROTOCOL.md').read_bytes()).hexdigest(),source_pins=pins,caps=CAPS,static=static,try_model=try_model,candidates=ncand,cal_pass=npass,model=model,gate_pass=model_gate,parts=parts,summary={name:summarize(rows,static,model if name!='held' or model_gate else None) for name,rows in parts.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='parts'},indent=2))
