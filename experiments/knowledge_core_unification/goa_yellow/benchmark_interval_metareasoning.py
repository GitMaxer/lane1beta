"""Actual-HKB independently audited clique intervals as metareasoning state.

The caller declares exact or bounded-gap interval utility, never truth.
Shared fully classified current graph; all solver/audit/selection work paid.
No proof of global optimum unless independent lower==upper.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import math,json
try:
    from .anytime_cover import audited_cover_escrow
    from .root_certificate import root_certificate_max_clique
    from .hybrid_clique import hybrid_max_clique
    from .budget_audit import audit_root_certificate,audit_hybrid_result,worst_case_audit_reserve
    from .fact_compatibility import fact_graph
    from .benchmark_clique_routing import make_case,independent_pairs,exact_oracle,load_actual,FIT_FAMILIES,NOVEL
except ImportError:
    from anytime_snapshot.anytime_cover import audited_cover_escrow
    from anytime_snapshot.root_certificate import root_certificate_max_clique
    from anytime_snapshot.hybrid_clique import hybrid_max_clique
    from anytime_snapshot.budget_audit import audit_root_certificate,audit_hybrid_result,worst_case_audit_reserve
    from anytime_snapshot.fact_compatibility import fact_graph
    from benchmark_clique_routing import make_case,independent_pairs,exact_oracle,load_actual,FIT_FAMILIES,NOVEL

SEEDS={k:tuple(range(s,s+6)) for k,s in [('fit',212101),('cal',212311),('gate',212701),('held',213209)]}
FACTORS=(20,60,200)
INTENTS=('exact','interval')
ACTIONS=('stop','cover','root','root_opt','hybrid')
STATIC=('one_cover','one_root','one_root_opt','probe_cover','probe_root','probe_root_opt','gap','voi')
MODELS=('mean','conservative','safe')

@dataclass(frozen=True)
class Interval:
    lower:int
    upper:int
    receipts:tuple
    graph:object
    @property
    def gap(self):return self.upper-self.lower

@dataclass(frozen=True)
class Attempt:
    interval:Interval|None
    work:int
    solver_work:int
    audit_work:int

def execute(g,mode,cap):
    if cap<=0 or mode=='stop':return Attempt(None,0,0,0)
    if mode=='cover':
        r=audited_cover_escrow(g,cap)
        return Attempt(Interval(r.audit.lower,r.audit.upper,(('cover',r),),g) if r.ok else None,r.work,r.result.work if r.result else 0,r.audit.work)
    kind='hybrid' if mode=='hybrid' else 'root_certificate'
    reserve=0 if mode=='root_opt' else worst_case_audit_reserve(g.size,kind)
    if reserve>cap:return Attempt(None,0,0,0)
    solver_cap=cap-reserve
    if mode=='hybrid':
        r=hybrid_max_clique(g,solver_cap,policy='always_color');s=r.search
        a=audit_hybrid_result(g,r,solver_budget=solver_cap,audit_budget=cap-s.work)
        upper=g.size
    else:
        r=root_certificate_max_clique(g,solver_cap);s=r.search
        a=audit_root_certificate(g,r,solver_budget=solver_cap,audit_budget=cap-s.work)
        upper=r.independent_upper
    assert s.work+a.work<=cap
    z=Interval(len(s.witness),upper,((mode,r,a),),g) if a.ok else None
    if z is not None:assert z.lower<=z.upper
    return Attempt(z,s.work+a.work,s.work,a.work)

def combine(a,b):
    if a is None:return b
    if b is None:return a
    if a.graph is not b.graph:raise ValueError('foreign graph interval')
    lower=max(a.lower,b.lower);upper=min(a.upper,b.upper)
    if lower>upper:raise ValueError('inconsistent independently audited intervals')
    return Interval(lower,upper,a.receipts+b.receipts,a.graph)

def target(intent,n):return 0 if intent=='exact' else max(1,n//8)
def value(z,n,goal):
    if z is None:return 0.
    # Explicit caller interval tolerance: accepted interval is one point,
    # optional precision value one-quarter point. Partial remains visible.
    return float(z.gap<=goal)+.25*(1-z.gap/max(1,n))

def probe(g,cap):
    # Budget previously committed to a cheap escrowed interval. Current graph
    # already authenticated; no pair reconstruction or new geometry.
    if cap<1:return Attempt(None,0,0,0)
    a=execute(g,'cover',max(0,min(cap//3,24*g.size)-1))
    return Attempt(a.interval,a.work+1,a.solver_work,a.audit_work)

def key(z,n,remaining,goal,cap):
    # Only independently audited current interval and paid resource receipts.
    # No hidden graph degree scan, optimum, family or vertex identities.
    return (0 if z is None else min(4,z.gap*5//max(1,n)),
            0 if z is None else min(4,z.lower*5//max(1,n)),
            0 if z is None else min(4,z.upper*5//max(1,n)),
            min(4,remaining//max(1,20*n)),goal==0,min(4,cap//max(1,40*n)),z is not None)
def levels(k):return (k,k[:5],(k[0],k[3],k[4],k[6]),(k[0],k[4],k[6]),(k[4],k[6]),())

def train(rows):
    tab=defaultdict(lambda:[0,0.,0.,0.,set()]);work=0
    for owner,k,actions in rows:
        for xx in levels(k):
            for m,(gain,cost) in actions.items():
                a=tab[xx,m];a[0]+=1;a[1]+=gain;a[2]+=gain*gain;a[3]+=cost;a[4].add(owner);work+=5
    return dict(tab),work

def predict(k,m,tab,conservative):
    for xx in levels(k):
        a=tab.get((xx,m))
        if a and a[0]>=12 and len(a[4])>=3:
            n,g,gg,c,_=a;mu=g/n;var=max(0.,gg/n-mu*mu)
            return mu-(1.28*math.sqrt(var/n) if conservative else 0)-.1*c/n
    return -1.

MODEL_FEE=10+len(ACTIONS)*14
COMBINE_FEE=3

def gap_action(z,n,remaining,goal,cap,voi=False):
    if z is not None:
        if z.gap==0:return 'stop'
        if z.gap<=goal:
            if not voi:return 'stop'
            # Upper bound on additional precision bonus; a new paid audit's
            # minimum header work sets a conservative break-even comparison.
            if .25*z.gap/max(1,n)<=.1*(28+5*max(1,(n+63)//64))/cap:return 'stop'
    if remaining>worst_case_audit_reserve(n,'root_certificate')+max(8,n*8):
        return 'root'
    return 'cover'

def evaluate(g,opt,build_work,cap,intent,policy,model=None,safe_table=None):
    # Empty safe table exactly bypasses model runtime and selection fee.
    if policy=='safe' and not safe_table:policy='gap'
    n=g.size;goal=target(intent,n);used=0;fee=0;z=None;calls=0;stop=False;solver=audit=0
    def charge_attempt(a):
        nonlocal used,calls,solver,audit
        used+=a.work;calls+=1;solver+=a.solver_work;audit+=a.audit_work
    if policy.startswith('one_'):
        used+=1;fee+=1
        a=execute(g,policy[4:],cap-used);charge_attempt(a);z=a.interval
    else:
        p=probe(g,cap);charge_attempt(p);fee+=1;z=p.interval
        if z is not None and z.gap==0:stop=True
        else:
            remaining=cap-used
            if policy=='safe':
                # One bounded context lookup + actual model/feature fee only
                # on supported switch. Unapproved contexts retain cheap gap.
                if remaining<=MODEL_FEE+COMBINE_FEE:
                    if remaining<=4+COMBINE_FEE:stop=True
                    else:
                        used+=4;fee+=4;m=gap_action(z,n,cap-used,goal,cap);stop=m=='stop'
                else:
                    k=key(z,n,remaining,goal,cap);selected=safe_table.get(k)
                    if selected is None:
                        used+=4+12;fee+=16;m=gap_action(z,n,cap-used,goal,cap);stop=m=='stop'
                    else:
                        used+=MODEL_FEE;fee+=MODEL_FEE;m=selected;stop=m=='stop'
            elif policy in MODELS:
                if remaining<=MODEL_FEE+COMBINE_FEE:
                    stop=True
                else:
                    used+=MODEL_FEE;fee+=MODEL_FEE
                    k=key(z,n,remaining,goal,cap)
                    m=max(ACTIONS,key=lambda x:(0. if x=='stop' else predict(k,x,model,policy=='conservative'),x=='stop',x))
                    stop=m=='stop'
            elif policy in ('gap','voi'):
                if remaining<=4+COMBINE_FEE:stop=True
                else:
                    used+=4;fee+=4;m=gap_action(z,n,cap-used,goal,cap,policy=='voi');stop=m=='stop'
            else:
                if remaining<=1+COMBINE_FEE:stop=True
                else:
                    used+=1;fee+=1;m=policy[6:];stop=False
            if not stop:
                used+=COMBINE_FEE;fee+=COMBINE_FEE
                a=execute(g,m,cap-used);charge_attempt(a);z=combine(z,a.interval)
    assert used<=cap and (z is None or 0<=z.lower<=opt<=z.upper<=n)
    return {'accepted':int(z is not None and z.gap<=goal),'exact':int(z is not None and z.gap==0),
            'valid':int(z is not None),'quality':value(z,n,goal),'gap':n if z is None else z.gap,
            'lower':0 if z is None else z.lower,'upper':n if z is None else z.upper,
            'work':build_work+used,'build_work':build_work,'incremental_work':used,'solver_work':solver,'audit_work':audit,'fee':fee,'calls':calls,'stop':int(stop),'unsafe':0}

def graph_case(core,seed,task,family,n):
    c=make_case(core,seed,task,family,n=n)
    ids,yes,no=independent_pairs(c);opt=exact_oracle(yes)
    pair_cap=n+n*(n-1)//2
    fg=fact_graph(c.world,scope='C',version=c.world.version,scope_version=c.world.scope_versions['C'],
                  keys=c.keys,budget=pair_cap,build_budget=10**8,constructor='selected')
    assert fg.complete and fg.graph is not None and fg.build_receipt.ok
    g=fg.graph
    assert g.ids==ids and all(g.rows[i]==sum(1<<j for j in yes[i]) and g.forbidden[i]==sum(1<<j for j in no[i]) for i in range(n))
    return g,opt,fg.work+fg.build_receipt.work

def label_case(g,opt,cap,intent,owner):
    p=probe(g,cap);work=p.work;z=p.interval;remaining=cap-p.work
    if (z is not None and z.gap==0) or remaining<=MODEL_FEE+COMBINE_FEE:return None,work
    n=g.size;goal=target(intent,n);start=value(z,n,goal);acts={};details={}
    base=gap_action(z,n,remaining-4,goal,cap)
    a=execute(g,base,max(0,remaining-4-COMBINE_FEE)) if base!='stop' else Attempt(None,0,0,0)
    q=combine(z,a.interval);base_cost=4+(COMBINE_FEE+a.work if base!='stop' else 0)
    baseline=(int(q is not None and q.gap<=goal),value(q,n,goal),base_cost)
    work+=base_cost
    for m in ACTIONS:
        if m=='stop':
            q=z;cost=MODEL_FEE
        else:
            a=execute(g,m,remaining-MODEL_FEE-COMBINE_FEE)
            q=combine(z,a.interval);cost=a.work+MODEL_FEE+COMBINE_FEE
        work+=cost
        assert q is None or q.lower<=opt<=q.upper
        acts[m]=(value(q,n,goal)-start,cost/cap)
        details[m]=(int(q is not None and q.gap<=goal),value(q,n,goal),cost)
    return (str(owner),key(z,n,remaining,goal,cap),acts,baseline,details),work

def calibrate(fit,cal,model):
    # Independent owner-group residual bound for actual predicted versus
    # realized incremental utility. With six groups finite 80% rank is max;
    # 90% rank exceeds available groups and is unbounded.
    residuals=defaultdict(list)
    for owner,k,acts,base,details in cal:
        for m,(gain,cost) in acts.items():
            predicted=predict(k,m,model,False)
            if predicted!=-1.:
                residuals[owner].append(max(0.,predicted-(gain-.1*cost)))
    maxima=[max(v) for v in residuals.values() if v];rank=math.ceil((len(maxima)+1)*.8)
    offset=sorted(maxima)[rank-1] if rank<=len(maxima) and rank>0 else None
    def aggregate(rows):
        out=defaultdict(list)
        for owner,k,acts,base,details in rows:
            for m,stat in details.items():out[k,m].append((owner,base,stat))
        return out
    f,c=aggregate(fit),aggregate(cal);approved={};supported=0;work=0
    for (k,m),left in f.items():
        right=c.get((k,m),[]);work+=3*(len(left)+len(right))
        if min(len(left),len(right))<12 or min(len({x[0] for x in left}),len({x[0] for x in right}))<3:continue
        supported+=1
        # Strict paired acceptance/quality noninferiority and >2% additional
        # work reduction on both FIT and CAL, including model fee.
        def good(data):
            return all(b[0]>=a[0] and b[1]+1e-12>=a[1] for _,a,b in data) and sum(b[2] for _,a,b in data)<.98*sum(a[2] for _,a,b in data)
        if good(left) and good(right):
            score0=sum(a[2]-b[2] for _,a,b in right)
            if k not in approved or score0>approved[k][0]:approved[k]=(score0,m)
    return {k:x[1] for k,x in approved.items()},{'groups':len(maxima),'upper80_overprediction_offset':offset,'upper90_unbounded':True,'supported_action_keys':supported,'safe_keys':len(approved),'work':work}

def summarize(rr):
    return {m:{k:sum(z[5][m][k] for z in rr) for k in ('accepted','exact','valid','quality','gap','lower','upper','work','build_work','incremental_work','solver_work','audit_work','fee','calls','stop','unsafe')}
      |{'attempts':len(rr)} for m in (*STATIC,*MODELS)}

def run(core):
    model={};parts={};rows={};samples=[];cal_samples=[];fit_data=fit_work=cal_data=0;safe_table={};calibration={}
    for part,seeds in SEEDS.items():
        rr=[];families=NOVEL if part=='held' else FIT_FAMILIES
        sizes=(24,36) if part=='held' else (12,20)
        pending=[]
        for seed in seeds:
            for task,family in enumerate(families):
                for n in sizes:
                    g,opt,bw=graph_case(core,seed,task+17*n,family,n)
                    for factor in FACTORS:
                        cap=n*factor
                        for intent in INTENTS:
                            if part in ('fit','cal'):
                                sample,work=label_case(g,opt,cap,intent,seed)
                                if part=='fit':
                                    fit_data+=work
                                    if sample:samples.append(sample)
                                else:
                                    cal_data+=work
                                    if sample:cal_samples.append(sample)
                            if part!='fit':pending.append((family,n,factor,intent,seed,g,opt,bw,cap))
        if part=='fit':
            model,fit_work=train((a,b,c) for a,b,c,_,_ in samples);continue
        if part=='cal':safe_table,calibration=calibrate(samples,cal_samples,model)
        for family,n,factor,intent,seed,g,opt,bw,cap in pending:
            arms={m:evaluate(g,opt,bw,cap,intent,m,model,safe_table) for m in (*STATIC,*MODELS)}
            rr.append((family,n,factor,intent,seed,arms))
        rows[part]=rr;parts[part]=summarize(rr)
    by_intent={p:{i:summarize([r for r in rr if r[3]==i]) for i in INTENTS} for p,rr in rows.items()}
    # Explicit caller intent determines eligibility/utility; choose strongest
    # CAL control separately, never let a model choose the user's objective.
    baselines={};candidates={}
    for i in INTENTS:
        cal=by_intent['cal'][i]
        baselines[i]=max(STATIC,key=lambda m:(cal[m]['accepted'],cal[m]['quality'],-cal[m]['work']))
        candidates[i]=max(MODELS,key=lambda m:(cal[m]['accepted'],cal[m]['quality'],-cal[m]['work']))
    composite={}
    for part,rr in rows.items():
        composite[part]={}
        for name,policy in (('static',baselines),('candidate',candidates)):
            composite[part][name]={k:sum(r[5][policy[r[3]]][k] for r in rr) for k in ('accepted','exact','valid','quality','work','incremental_work','build_work','fee','unsafe')}
    g=composite['gate'];groups={}
    for family,n,factor,intent,seed,a in rows['gate']:
        baseline=baselines[intent];candidate=candidates[intent]
        for k in ('family:'+family,'cap_factor:'+str(factor),'intent:'+intent,'owner:'+str(seed)):
            z=groups.setdefault(k,[0,0,0.,0.]);z[0]+=a[baseline]['accepted'];z[1]+=a[candidate]['accepted'];z[2]+=a[baseline]['quality'];z[3]+=a[candidate]['quality']
    a,b=g['static'],g['candidate']
    admit=b['accepted']>=a['accepted'] and b['quality']>=a['quality'] and all(z[1]>=z[0] and z[3]+1e-9>=z[2] for z in groups.values()) and b['work']+fit_work+calibration['work']<.98*a['work']
    return {'parts':parts,'by_intent':by_intent,'composite':composite,
       'seeds':SEEDS,'cap_factors':FACTORS,'fit_labels':len(samples),'cal_labels':len(cal_samples),'model_bins':len(model),'fit_work':fit_work,'fit_data_work':fit_data,'cal_data_work':cal_data,'calibration':calibration,
       'cal_baseline':baselines,'cal_candidate':candidates,'gate_regressing_groups':{k:v for k,v in groups.items() if v[1]<v[0] or v[3]+1e-9<v[2]},
       'admitted':admit,'selected':candidates if admit else baselines,
       'source_pins':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).with_name('anytime_snapshot') if Path(__file__).with_name('anytime_snapshot').exists() else Path(__file__).parent).glob('*.py') if p.name in ('anytime_cover.py','root_certificate.py','hybrid_clique.py','budget_audit.py','fact_compatibility.py','operators.py','graph_builder.py','constructor_selector.py','transpose_graph.py')},
       'scope':'actual HKB current pair classification and metered validated constructor; independently audited structural interval only; exact iff lower==upper; no truth/identity/native authority'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_actual(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
