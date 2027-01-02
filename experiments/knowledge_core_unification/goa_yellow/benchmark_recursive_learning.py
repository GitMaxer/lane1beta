"""Learn selection only among exact current grammar-eligible recursive operators.

Actual same-call portfolio admission + independent selected operator
verification. Optional separately metered root slot cardinalities are shape
only, no future reachable labels/values or HKB memory. Typed grammar hard gate.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import Counter,defaultdict,deque
from hashlib import sha256
from pathlib import Path
import math,random,json
try:
    from .recursive_portfolio import _PaidEngine,_classify,PortfolioRead,recursive_portfolio_read
    from .recursive_reasoning import _Stop,_Refuse,certified_recursive_read,verify_recursive
    from .linear_recursive import _Linear,verify_linear
    from .left_regular import _Left,verify_left_regular
    from .regular_recursive import _Regular,verify_regular
    from .law_catalog import CatalogBudget,caller_catalog_pin
    from .hkb_direct import bind_hkb_read
    from .benchmark_recursive_reasoning import fixture,oracle,actual,FULL,S
    from .benchmark_recursive_portfolio import mk,background,EXPECTED,sem
    from .benchmark_left_regular import scaling as left_scaling
    from .benchmark_regular_recursive import scaling as right_scaling
    from .benchmark_proofs_hkb import load_core,OWNER
except ImportError:
    from recursive_snapshot.recursive_portfolio import _PaidEngine,_classify,PortfolioRead,recursive_portfolio_read
    from recursive_snapshot.recursive_reasoning import _Stop,_Refuse,certified_recursive_read,verify_recursive
    from recursive_snapshot.linear_recursive import _Linear,verify_linear
    from recursive_snapshot.left_regular import _Left,verify_left_regular
    from recursive_snapshot.regular_recursive import _Regular,verify_regular
    from recursive_snapshot.law_catalog import CatalogBudget,caller_catalog_pin
    from recursive_snapshot.hkb_direct import bind_hkb_read
    from recursive_snapshot.benchmark_recursive_reasoning import fixture,oracle,actual,FULL,S
    from recursive_snapshot.benchmark_recursive_portfolio import mk,background,EXPECTED,sem
    from recursive_snapshot.benchmark_left_regular import scaling as left_scaling
    from recursive_snapshot.benchmark_regular_recursive import scaling as right_scaling
    from recursive_snapshot.benchmark_proofs_hkb import load_core,OWNER

SEEDS={k:tuple(range(s,s+6)) for k,s in [('fit',271101),('cal',271311),('gate',271701),('held',272209)]}
CAPS=(4096,32768,262144)
FAMILIES=tuple(EXPECTED)
LENGTH=4
OPS=('narrow','left_global','right_regular','generic')
STATIC=('portfolio','generic_direct','gated_generic','prefer_left','prefer_right','prefer_narrow')
MODELS=('grammar_mean','probe_mean','probe_conservative','safe')
CB=CatalogBudget(max_work_units=1000000,max_catalog_laws=1024,max_selected_laws=32,max_dependency_roles=1024,max_dependency_depth=16)

@dataclass(frozen=True)
class Case:
    world:object
    q:object
    laws:tuple
    pin:object
    pin_work:int
    expected:tuple
    family:str
    n:int

def make(binding,core,seed,family,n,bg,phase,part):
    # Identical local root shape across shallow/deep stages for the narrow
    # grammar. Hidden path length/density changes beyond the first root step.
    if family in ('narrow_left','narrow_right'):
        edges=[(i,i+1) for i in range(n-1)]
        if phase and part=='held':edges.extend((i,i+3) for i in range(1,n-3))
        w,q,laws=fixture(core,n,edges,direction='left' if family=='narrow_left' else 'right',
                        extra=[('x0','reach','x1','external')])
    elif family in ('left_regular','right_regular'):
        # Hold typed grammar (two/three product roles) fixed within episode.
        k=2+seed%2;variant='chain' if not phase else 'branch' if part=='held' else 'chain'
        w,q,laws=(left_scaling if family=='left_regular' else right_scaling)(core,n,variant,k)
    else:
        w,q,laws=mk(core,family,n,seed)
        # For mixed/general and both-regular root local edge cardinality
        # preserved at one without exposing actual depth to selector.
        if family in ('mixed_general','both_regular','functional_extensional','acyclic'):
            rows=w.lookup(S,'x0','edge')
            keep=next((x for x in rows if x.obj=='x1'),None)
            if keep:w=w.revise(retract=tuple(x.key for x in rows if x.key!=keep.key))
    expected=oracle(w,q,laws)
    w,laws=background(core,w,laws,bg)
    pin,pc=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S,budget=CB)
    return Case(w,q,laws,pin,pc,expected,family,n)

def root_shape(e):
    # Separately paid bounded shape-only local probe. Read actual immutable
    # tuple cardinality, never row values/provenance or onward adjacency.
    roles={e.q.predicate}
    for _,ls in e.byhead.items():
        for l in ls:
            e.charge(1+len(l.path));roles.add(l.path[0])
            if l.guard:e.charge();roles.add(l.guard[0])
    e.charge(len(roles)*(1+len(roles).bit_length()))
    counts=[];kind=e.world.entities[e.q.subject]
    for p in sorted(roles)[:8]:
        e.charge();role=e.world.schema[p]
        if role.domain!=kind:continue
        e.charge(2);rows=e.world.lookup(e.pin.context,e.q.subject,p)
        if type(rows) is not tuple:raise _Refuse('invalid_root_shape')
        counts.append(len(rows))
    return (len(roles)>8,tuple(counts))

def history_key(history):
    if not history:return (0,0)
    return (1 if sum(x[0] for x in history)<len(history) else 2,
            min(4,int(5*sum(x[1] for x in history)/len(history))))

def context(adm,cap,shape=None,history=()):
    return (adm.kind,adm.eligible,min(len(adm.selected_laws)//2,10),min(len(adm.recursive_roles),6),
            cap//4096, min(5,adm.work*6//max(1,cap)),shape,history_key(history))

def levels(k):
    return (k,k[:7],k[:6],k[:5],k[:4],k[:2])

def model_fee(adm):
    return 8+len(adm.eligible)*14

def train(rows):
    out=defaultdict(lambda:[0,0.,0.,0.,set()]);work=0
    for owner,k,arms in rows:
        for xx in levels(k):
            for m,(q,c) in arms.items():
                a=out[xx,m];a[0]+=1;a[1]+=q;a[2]+=q*q;a[3]+=c;a[4].add(owner);work+=5
    return dict(out),work

def predict(k,m,tab,conservative):
    for xx in levels(k):
        a=tab.get((xx,m))
        if a and a[0]>=12 and len(a[4])>=3:
            n,q,qq,c,_=a;mu=q/n;var=max(0.,qq/n-mu*mu)
            return mu-(1.28*math.sqrt(var/n) if conservative else 0)-.1*c/n
    return -1.

@dataclass(frozen=True)
class Outcome:
    complete:bool
    exact:bool
    work:int
    operator:str|None
    status:str
    reason:str
    fee:int
    probe_work:int
    key:tuple|None
    raw_shape:tuple|None
    eligible:tuple
    admission_kind:str
    admission_work:int=0
    catalog_work:int=0
    unsafe:bool=False

def checked(c,r,op,total,fee=0,probe=0,key=None,shape=None,adm=None):
    complete=bool(r is not None and r.complete)
    if complete:
        got=sem(r.result,op)
        exact=got==c.expected
        if not exact:raise AssertionError(('incorrect_certified',c.family,op,got,c.expected))
    else:
        exact=False
        assert r is None or r.result is None
    return Outcome(complete,exact,total,op,r.status if r else 'hypothesis',r.reason if r else 'caller_pin_budget',fee,probe,key,shape,
                   adm.eligible if adm else (),adm.kind if adm else '',adm.work if adm else 0,adm.catalog_work if adm else 0)

def read_variant(binding,c,cap,policy,history=(),table=None,force=None,probe_features=False,charge_model=False):
    """Private benchmark dispatch. Actual admission and eligibility re-run
    every call; never an external cached admission or user-selectable bypass."""
    room=cap-c.pin_work
    if room<0:return checked(c,None,None,0)
    if policy=='portfolio':
        r=recursive_portfolio_read(binding,c.world,c.pin,c.q,c.laws,total_work_units=room,budget=FULL,catalog_budget=CB)
        return checked(c,r,r.operator,c.pin_work+r.work,adm=r.admission)
    if policy=='generic_direct':
        r=certified_recursive_read(binding,c.world,c.pin,c.q,c.laws,total_work_units=room,budget=FULL,catalog_budget=CB)
        return checked(c,r,'generic',c.pin_work+r.work)
    rb=replace(FULL,max_work_units=min(room,FULL.max_work_units));e=_PaidEngine(binding,c.world,c.pin,c.q,c.laws,rb,'delta',CB)
    adm=_classify(e);fee=probe=0;k=None;shape=None
    def outcome(status,reason,op=None,result=None,verify=0,complete=False,fallback=None):
        total=e.work+verify;assert total<=room
        r=PortfolioRead(status,reason,adm,op,result,e.work,verify,total,complete,fallback)
        return checked(c,r,op,c.pin_work+total,fee,probe,k,shape,adm)
    if adm.status!='admitted':return outcome('hypothesis' if adm.status=='deferred' else 'refused',adm.reason)
    op=adm.preferred;want_model=policy in ('grammar_mean','probe_mean','probe_conservative') or charge_model
    if policy=='safe' and table:
        # Safe table learned/calibrated only on grammar keys. No fee when empty.
        want_model=True
    root_wanted=probe_features or policy in ('probe_mean','probe_conservative')
    nl=len(adm.selected_laws);nr=2*nl+1
    # Conservative bounded shape probe fee preflight. Skip model entirely
    # when fee/reserve cannot be paid; static admission remains authoritative.
    probe_bound=8*nl+nr*(1+nr.bit_length())+24 if root_wanted else 0
    affordable=room-e.work>=model_fee(adm)+probe_bound+1
    if len(adm.eligible)>1 and want_model and affordable:
        try:
            if root_wanted:
                start=e.work
                try:shape=root_shape(e)
                finally:probe=e.work-start
            e.charge(model_fee(adm));fee=model_fee(adm)
            k=context(adm,cap,shape,history)
            if policy=='safe':
                op=table.get(k,adm.preferred)
            elif force is None:
                preds={m:predict(k,m,table,policy=='probe_conservative') for m in adm.eligible}
                op=max(adm.eligible,key=lambda m:(preds[m],m==adm.preferred,m))
        except _Stop as ex:return outcome('hypothesis',str(ex),op)
        except _Refuse as ex:return outcome('refused',str(ex),op)
    else:k=None if want_model and len(adm.eligible)>1 else context(adm,cap,shape,history)
    if force is not None:
        # Test-only requested arm: never permit an ineligible operator.
        if force not in adm.eligible:return outcome('refused','forced_operator_ineligible')
        op=force
    elif policy=='gated_generic':op='generic'
    elif policy=='prefer_left' and 'left_global' in adm.eligible:op='left_global'
    elif policy=='prefer_right' and 'right_regular' in adm.eligible:op='right_regular'
    elif policy=='prefer_narrow' and 'narrow' in adm.eligible:op='narrow'
    if op not in adm.eligible:return outcome('refused','internal_operator_ineligible')
    try:e.charge()
    except _Stop as ex:return outcome('hypothesis',str(ex),op)
    fallback=None
    if op=='generic':r=e.run()
    else:
        if op=='narrow':s=_Linear(binding,c.world,c.pin,c.q,c.laws,rb,CB)
        elif op=='left_global':s=_Left(binding,c.world,c.pin,c.q,c.laws,rb,CB,global_suffix=True)
        else:s=_Regular(binding,c.world,c.pin,c.q,c.laws,rb,CB)
        s.engine=e;r=s.run()
        if r.status=='ineligible':
            fallback=r.reason;op='generic'
            try:e.charge()
            except _Stop as ex:return outcome('hypothesis',str(ex),op,fallback=fallback)
            r=e.run()
    if not r.complete:return outcome(r.status,r.reason,op,fallback=fallback)
    vb=replace(FULL,max_work_units=min(room-e.work,FULL.max_work_units))
    kw={'pin':c.pin,'query':c.q,'budget':vb,'catalog_budget':CB}
    if op=='narrow':v=verify_linear(binding,c.world,c.laws,r,**kw)
    elif op=='left_global':v=verify_left_regular(binding,c.world,c.laws,r,**kw)
    elif op=='right_regular':v=verify_regular(binding,c.world,c.laws,r,**kw)
    else:v=verify_recursive(binding,c.world,c.laws,r,**kw,completeness_mode='closure')
    if not v.ok:return outcome('hypothesis',v.reason,op,verify=v.work,fallback=fallback)
    return outcome(r.status,v.reason,op,r,v.work,True,fallback)

def episodes(binding,core,part):
    for seed in SEEDS[part]:
        for fi,family in enumerate(FAMILIES):
            bg=(0,24,96)[(seed+fi)%3]
            for cap in CAPS:
                cases=[]
                for j in range(LENGTH):
                    phase=j>=LENGTH//2
                    n=(6+(seed+fi+j)%5) if not phase else (24+(seed+fi+j)%13)
                    if part=='held':n=(8+(seed+fi+j)%7) if not phase else (40+(seed+fi+j)%17)
                    cases.append(make(binding,core,seed*100+fi,family,n,bg,phase,part))
                yield str(seed),family,cap,tuple(cases)

def collect_labels(binding,episode,cap,owner,probe_features):
    hist=deque(maxlen=3);rows=[];pairs=[];work=0;barrier=[]
    for c in episode:
        base=read_variant(binding,c,cap,'portfolio');work+=base.work
        if len(base.eligible)>1:
            arms={};details={};k=None;shape=None
            for op in base.eligible:
                r=read_variant(binding,c,cap,'forced',hist,force=op,probe_features=probe_features,charge_model=True)
                work+=r.work
                if k is None:k=r.key;shape=r.raw_shape
                if r.key!=k:raise AssertionError('paired admission/probe mismatch')
                arms[op]=(float(r.complete),r.work/cap);details[op]=(r.complete,r.work)
            if k is not None:
                rows.append((owner,k,arms));pairs.append((owner,k,(base.complete,base.work),details))
                best=max(details,key=lambda op:(details[op][0],-details[op][1],op))
                signature=tuple((l.key,l.head,l.path,l.guard,l.sources,l.fit_versions) for l in c.laws)
                barrier.append((k[:7],signature,base.admission_work,base.catalog_work,c.pin_work,c.n,best,tuple((op,details[op][0]) for op in details)))
        hist.append((base.complete,base.work/cap))
    return rows,pairs,work,barrier

def calibrate(fit,cal):
    def group(rows):
        out=defaultdict(list)
        for owner,k,base,details in rows:
            for m,x in details.items():out[k,m].append((owner,base,x))
        return out
    f,c=group(fit),group(cal);approved={};supported=0;work=0
    for (k,m),a in f.items():
        b=c.get((k,m),[]);work+=3*(len(a)+len(b))
        if min(len(a),len(b))<8 or min(len({x[0] for x in a}),len({x[0] for x in b}))<3:continue
        supported+=1
        def good(z):
            return all(not x[1][0] or x[2][0] for x in z) and sum(x[2][1] for x in z)<.98*sum(x[1][1] for x in z)
        if good(a) and good(b):
            gain=sum(x[1][1]-x[2][1] for x in b)
            if k not in approved or gain>approved[k][0]:approved[k]=(gain,m)
    return {k:x[1] for k,x in approved.items()},{'supported':supported,'safe_keys':len(approved),'work':work}

def barrier_stats(rows):
    def measure(exact):
        group=defaultdict(list)
        for k,signature,aw,cw,pw,n,best,profile in rows:
            diagnostic=(k,signature,aw,cw,pw) if exact else k
            group[diagnostic].append((n,best,profile))
        mixed=[x for x in group.values() if len({v[0] for v in x})>1]
        return {'groups':len(group),'different_depth_groups':len(mixed),
                'different_best_operator_groups':sum(len({v[1] for v in x})>1 for x in mixed),
                'different_certified_feasibility_groups':sum(len({v[2] for v in x})>1 for x in mixed)}
    return {'coarse_observed_key':measure(False),'exact_declaration_and_paid_admission':measure(True)}

def run_episode(binding,ep,cap,policy,models,safe):
    history=deque(maxlen=3);out=[]
    for c in ep:
        if policy=='safe' and not safe:
            r=read_variant(binding,c,cap,'portfolio')
        else:
            tab=safe if policy=='safe' else models.get('probe' if policy.startswith('probe') else 'grammar',{})
            r=read_variant(binding,c,cap,policy,history,tab)
        out.append(r);history.append((r.complete,r.work/cap))
    return out

def summary(rr):
    return {'queries':len(rr),'complete':sum(x.complete for x in rr),'exact':sum(x.exact for x in rr),
            'work':sum(x.work for x in rr),'fee':sum(x.fee for x in rr),'probe_work':sum(x.probe_work for x in rr),
            'unsafe':sum(x.unsafe for x in rr),'operators':dict(Counter(str(x.operator) for x in rr)),
            'statuses':dict(Counter(x.status for x in rr))}

def run(core):
    binding=bind_hkb_read(core.read);panels={p:list(episodes(binding,core,p)) for p in SEEDS}
    models={};labels={};pairs={};datawork={};barriers={};fitwork=0
    for kind in ('grammar','probe'):
        for part in ('fit','cal'):
            rr=[];pp=[];bb=[];work=0
            for owner,family,cap,ep in panels[part]:
                a,b,c,d=collect_labels(binding,ep,cap,owner,kind=='probe');rr+=a;pp+=b;work+=c;bb+=d
            labels[kind,part]=rr;pairs[kind,part]=pp;datawork[kind+'_'+part]=work;barriers[kind+'_'+part]=barrier_stats(bb)
        models[kind],w=train(labels[kind,'fit']);fitwork+=w
    safe,calibration=calibrate(pairs['grammar','fit'],pairs['grammar','cal'])
    parts={};raw={};drift={}
    for part in ('cal','gate','held'):
        rr=[]
        for owner,family,cap,ep in panels[part]:
            arm={m:run_episode(binding,ep,cap,m,models,safe) for m in (*STATIC,*MODELS)}
            rr.append((owner,family,cap,arm))
        raw[part]=rr;parts[part]={m:summary([r for z in rr for r in z[3][m]]) for m in (*STATIC,*MODELS)}
        drift[part]={m:summary([r for z in rr for r in z[3][m][LENGTH//2:]]) for m in (*STATIC,*MODELS)}
    # Held paired diagnostic after policy evaluations; never fed to model
    # or calibration. Full actual query work charged in diagnostics separately.
    held_barrier=[];held_work=0
    for owner,family,cap,ep in panels['held']:
        _,_,w,d=collect_labels(binding,ep,cap,owner,True);held_work+=w;held_barrier+=d
    barriers['probe_held_diagnostic']=barrier_stats(held_barrier)
    cal=parts['cal'];baseline=max(STATIC,key=lambda m:(cal[m]['exact'],-cal[m]['work']))
    candidate=max(MODELS,key=lambda m:(cal[m]['exact'],-cal[m]['work']))
    g=parts['gate'];groups={}
    for owner,family,cap,a in raw['gate']:
        for k in ('owner:'+owner,'family:'+family,'cap:'+str(cap)):
            z=groups.setdefault(k,[0,0]);z[0]+=sum(r.exact for r in a[baseline]);z[1]+=sum(r.exact for r in a[candidate])
    admit=g[candidate]['exact']>=g[baseline]['exact'] and all(z[1]>=z[0] for z in groups.values()) and g[candidate]['work']+fitwork+calibration['work']<.98*g[baseline]['work']
    return {'parts':parts,'drift_second_half':drift,'seeds':SEEDS,'caps':CAPS,'episode_length':LENGTH,
            'labels':{k+'_'+p:len(v) for (k,p),v in labels.items()},'fit_work':fitwork,'data_collection_work':datawork,
            'calibration':calibration,'information_barrier':barriers,'held_diagnostic_work':held_work,
            'cal_baseline':baseline,'cal_candidate':candidate,'gate_regressing_groups':{k:v for k,v in groups.items() if v[1]<v[0]},
            'admitted':admit,'selected':candidate if admit else baseline,
            'source_pins':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).with_name('recursive_snapshot') if Path(__file__).with_name('recursive_snapshot').exists() else Path(__file__).parent).glob('*.py') if p.name in ('recursive_portfolio.py','recursive_reasoning.py','linear_recursive.py','left_regular.py','regular_recursive.py','law_catalog.py','hkb_direct.py','benchmark_recursive_portfolio.py')},
            'scope':'actual pinned HKB caller-catalog-scoped recursion, hard typed grammar eligibility; exact same-call current verification; no truth promotion or native execution'}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_core(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
