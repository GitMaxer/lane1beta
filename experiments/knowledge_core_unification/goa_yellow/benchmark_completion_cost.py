"""Detached measured strict PathRead budget feasibility / completion cost.

Predict resources, never answer truth. Actual HKB semantic oracle independent.
A refusal to spend is unresolved, not an epistemic refusal. No monotonicity
assumption: retain all success/fail grid observations and separate tail bound.
"""
from __future__ import annotations
from dataclasses import replace
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
import math, json, os
try:
    from .path_read import read_path
    from .proofs import Query
    from .benchmark_distinct_routing import make_case,FIT_FAMILIES,NOVEL,load_actual
except ImportError:
    from cost_snapshot.path_read import read_path
    from cost_snapshot.proofs import Query
    from benchmark_distinct_routing import make_case,FIT_FAMILIES,NOVEL,load_actual

SEEDS={k:tuple(range(s,s+8)) for k,s in [('fit',152101),('cal',152311),('gate',152701),('held',153209)]}
CAPS=(64,96,128,192,256,384,512,768,1024,1536,2048,4096)
INF=8192
METHODS=('always','native','lower','cheap_first','learned_low','learned_conservative','learned_request')
COST_SCHEMA='explicit metered PathRead operations; predictor bounded logical tokens; no physical ATP'

def classify(r):
    if r.stop=='stale_law':return 'refused',()
    a=r.result
    if a is None:return 'unresolved',()
    if a.status in ('fact','derived') and a.complete:
        if a.status=='derived' and not r.independent_plan:return 'unresolved',()
        return a.status,tuple(sorted(w.object for w in a.witnesses))
    if a.status=='unknown' and a.complete:return 'unknown',()
    if a.status=='refused' and a.reason in ('conflicting_conclusion','conflicting_derivation','different_functional_observation','stale_or_unverified_law'):
        return 'refused',()
    return 'unresolved',()

def evaluate(c,r):
    state=classify(r)
    return state==c.expected and state[0]!='unresolved',state[0] in ('fact','derived') and state!=c.expected,state[0]

def probe(c,cap):
    # Common actual FAST current head read. No-law direct answers can stop.
    q=Query(c.query.subject,c.query.predicate)
    return read_path(c.world,owner=c.owner,context='C',query=q,laws=(),budget=min(92,cap),direct_cap=90)

def terminal(c,p):
    state=classify(p)
    return not c.laws or state[0]=='refused'

def continuation(c,cap):
    return read_path(c.world,owner=c.owner,context='C',query=Query(c.query.subject,c.query.predicate),
                     laws=c.laws,budget=max(0,cap),direct_cap=0,audit_laws=True)

def features(c,p):
    # Deliberately no entity/fact IDs, family, hidden row count, truth or hash.
    laws=c.laws;prefixes=[l.path[:i] for l in laws for i in range(1,len(l.path)+1)]
    d=p.direct_stage
    rows=d.extraction.rows_inspected if d else 0
    key=(min(len(laws),4),max((len(l.path) for l in laws),default=0),
         min(sum(l.guard is not None for l in laws),2),len(set(prefixes))<len(prefixes),
         min(sum(len(l.fit_versions) for l in laws),2),min(rows,3),p.work_units//16,
         bool(d and d.verification.ok))
    fee=sum(2+len(l.path)+(2 if l.guard else 0)+len(l.fit_versions) for l in laws)+12
    return key,fee

def levels(k):
    # Hierarchical backoff predeclared before data.
    return (k,k[:5],k[:4],k[:3],k[:2],k[:1],())

def quantile(xs,p):
    if not xs:return INF
    return sorted(xs)[min(len(xs)-1,max(0,math.ceil(p*len(xs))-1))]

def tail_cost(records):
    # Separate first successful cap & stable observed tail; failures after a
    # successful cap remain regressions and not silently collapsed to threshold.
    successes=[r['cap'] for r in records if r['exact']]
    tail=INF
    for r in reversed(records):
        if not r['exact']:break
        tail=r['cap']
    regression=sum(a['exact'] and not b['exact'] for a,b in zip(records,records[1:]))
    return min(successes,default=INF),tail,regression

def collect(core,part):
    families=NOVEL if part=='held' else FIT_FAMILIES
    cases=[]
    for seed in SEEDS[part]:
        for task,family in enumerate(families):
            c=make_case(core,seed,task+17,family);version=c.world.version
            records=[]
            for cap in CAPS:
                p=probe(c,cap)
                if terminal(c,p):r=p;work=p.work_units
                else:r=continuation(c,cap-p.work_units-1);work=p.work_units+1+r.work_units
                exact,unsafe,status=evaluate(c,r)
                assert work<=cap and c.world.version==version and not r.execution_permitted and not unsafe
                observed_key,_=features(c,p)
                records.append({'key':observed_key,'cap':cap,'exact':exact,'unsafe':unsafe,'status':status,'work':work,
                                'stop':r.stop,'probe_work':p.work_units,'positive':exact and status in ('fact','derived')})
            p=probe(c,CAPS[-1]);key,fee=features(c,p)
            first,tail,regress=tail_cost(records)
            cases.append({'case':c,'key':key,'fee':fee,'records':records,'tail':tail,'first':first,'regressions':regress,
                          'trainable':not terminal(c,p),'probe':p,'last_cost':next((r['work'] for r in reversed(records) if r['exact']),INF)})
    return cases

def fit(cases):
    buckets=defaultdict(list);cost_buckets=defaultdict(list);grid=defaultdict(lambda:defaultdict(lambda:[0,0]))
    work=0
    for x in cases:
        if not x['trainable']:continue
        for key in levels(x['key']):
            buckets[key].append(x['tail']);cost_buckets[key].append(x['last_cost']);work+=3
        for r in x['records']:
            for key in levels(r['key']):
                pair=grid[key][r['cap']];pair[0]+=1;pair[1]+=int(r['exact']);work+=3
    # Offline sort work approximation conservative n ceil(log2 n); actual
    # inference constant-time quantile/lookup, no scanning training rows.
    model={}
    for k,v in buckets.items():
        work+=2*len(v)*max(1,math.ceil(math.log2(max(2,len(v)))))
        model[k]=(len(v),quantile(v,.1),quantile(v,.9),(quantile(cost_buckets[k],.5),quantile(cost_buckets[k],.9)),
                  {cap:tuple(z) for cap,z in grid[k].items()})
    return model,work

def predict(key,model,cap):
    fee=0
    for k in levels(key):
        fee+=1;entry=model.get(k)
        if entry is not None and (entry[0]>=6 or not k):
            n,low,high,med,pairs=entry
            # At exact predeclared cap, never interpolate monotonicity.
            # Backoff if the actual low-cap probe key has no FIT cap rows.
            a,b=pairs.get(cap,(0,0));fee+=4
            if a<6 and k:continue
            return low,high,med,(b+.5)/(a+1),a,fee
    return INF,INF,(INF,INF),.5,0,fee

def calibrate(cases,model):
    residuals=defaultdict(list);low_residuals=defaultdict(list);cost_residuals=defaultdict(list);work=0
    # Use owner-group maxima, not cap rows as independent samples. INF is a
    # right censor; unresolved tail cannot certify a finite upper bound.
    for x in cases:
        if not x['trainable']:continue
        key=x['key'];lo,hi,med,_,_,fee=predict(key,model,CAPS[-1]);work+=fee+3
        residuals[x['case'].group].append(max(0,x['tail']-hi))
        low_residuals[x['case'].group].append(max(0,lo-x['first']))
        cost_residuals[x['case'].group].append(max(0,x['last_cost']-med[1]))
    # With eight exchangeable owner groups, 90% conformal rank ceil(9*.9)=9
    # exceeds data: honest unbounded upper interval; use 80% rank as auxiliary.
    up=[max(v) for v in residuals.values()];down=[max(v) for v in low_residuals.values()]
    n=len(up);rank=math.ceil((n+1)*.8)
    up80=sorted(up)[rank-1] if rank<=n else INF
    down80=sorted(down)[rank-1] if rank<=n else INF
    work80=sorted(max(v) for v in cost_residuals.values())[rank-1] if rank<=n else INF
    return {'groups':n,'upper90':INF,'upper80_offset':up80,'lower80_offset':down80,'measured_work80_offset':work80,'work':work}

def lower_bound(c):
    # Necessary pre-read work to reach any law (including an early stale
    # refusal). Cannot count ALL path slots: guards can make them irrelevant.
    if not c.laws:return 0
    l=c.laws[0]
    return 2+2+len(l.path)+(2 if l.guard else 0)+len(l.fit_versions)

def run_policy(c,cap,method,model,cal):
    request=0;abstain=False;predicted=None
    if method=='native':
        r=read_path(c.world,owner=c.owner,context='C',query=Query(c.query.subject,c.query.predicate),laws=c.laws,
                    budget=cap,direct_cap=90,audit_laws=bool(c.laws));work=r.work_units
        exact,unsafe,status=evaluate(c,r)
        assert work<=cap and not r.execution_permitted and not unsafe
        return dict(exact=exact,unsafe=unsafe,status=status,work=work,abstain=False,request=0,predicted=None)
    p=probe(c,cap);work=p.work_units
    if terminal(c,p):r=p
    else:
        rem=cap-work
        if method in ('lower','cheap_first'):
            fee=2 # fixed first-law check and dispatch comparison
            if rem<=fee:abstain=True
            else:
                work+=fee;rem-=fee
                abstain=rem-1<lower_bound(c)
            if method=='cheap_first' and not abstain:
                # deterministic cheap first: exact shallow attempt before full
                # residual fallback; charges entire unsuccessful attempt.
                ceiling=96
                if rem>2*ceiling:
                    trial=continuation(c,ceiling-1);work+=1+trial.work_units;rem=cap-work
                    # No oracle used for decision; terminal epistemic result.
                    if classify(trial)[0]!='unresolved':r=trial
                    else:r=None
                else:r=None
            else:r=None
        elif method.startswith('learned'):
            key,fee=features(c,p)
            lo,hi,med,prob,n,pfee=predict(key,model,cap)
            fee+=pfee
            if rem<=fee:abstain=True
            else:
                work+=fee;rem-=fee
                predicted=(lo,hi,med,prob)
                if method=='learned_low':
                    abstain=cap<lo and prob<.25 and n>=6
                elif method=='learned_conservative':
                    low=max(0,lo-cal['lower80_offset'])
                    abstain=cap<low and prob<.10 and n>=6
                else:
                    # An advisory request is explicitly NOT a truth result.
                    # Strict interval unbounded => don't suggest arbitrary finite
                    # budget; only request finite upper80 when calibrated.
                    upper=min(INF,hi+cal['upper80_offset'])
                    request=upper if cap<upper<INF else 0
                    abstain=bool(request and prob<.25)
            r=None
        else:r=None
        if abstain or cap-work<1:
            return dict(exact=False,unsafe=False,status='unresolved',work=work,abstain=True,request=request,predicted=predicted)
        if r is None:
            r=continuation(c,cap-work-1);work+=1+r.work_units
    exact,unsafe,status=evaluate(c,r)
    assert 0<=work<=cap and not r.execution_permitted and not unsafe
    return dict(exact=exact,unsafe=unsafe,status=status,work=work,abstain=False,request=request,predicted=predicted)

def diagnostics(cases,model,cal):
    out=Counter()
    for x in cases:
        if not x['trainable']:continue
        lo,hi,med,p,n,fee=predict(x['key'],model,CAPS[-1]);upper=min(INF,hi+cal['upper80_offset'])
        out['queries']+=1;out['censored']+=x['tail']==INF;out['regressions']+=x['regressions']
        out['finite_upper80']+=upper<INF;out['finite_upper80_success']+=upper<INF and x['tail']<=upper
        out['raw_upper_finite']+=hi<INF;out['raw_upper_success']+=hi<INF and x['tail']<=hi
        out['lower_first_overpredict']+=lo>x['first']
        workupper=min(INF,med[1]+cal['measured_work80_offset'])
        out['measured_work_upper80_finite']+=workupper<INF;out['measured_work_upper80_success']+=workupper<INF and x['last_cost']<=workupper
        out['measured_work_median_abs_error_sum']+=abs(med[0]-x['last_cost'])
        for r in x['records']:
            _,_,_,p,n,_=predict(r['key'],model,r['cap'])
            out['grid_rows']+=1;out['brier_sum']+=(p-r['exact'])**2
    return dict(out)

def run(core):
    model={};cal={};parts={};rows={};diag={};fit_work=0;fit_data=0
    for part in SEEDS:
        cases=collect(core,part)
        if part=='fit':
            model,fit_work=fit(cases);fit_data=sum(r['work'] for x in cases for r in x['records'])
            continue
        if part=='cal':cal=calibrate(cases,model)
        diag[part]=diagnostics(cases,model,cal);diag[part]['all_cases']=len(cases);diag[part]['all_grid_regressions']=sum(x['regressions'] for x in cases);rr=[]
        for x in cases:
            c=x['case']
            for cap in CAPS:
                arm={m:run_policy(c,cap,m,model,cal) for m in METHODS}
                rr.append((c.family,cap,c.group,arm))
        rows[part]=rr
        parts[part]={m:{'exact':sum(z[3][m]['exact'] for z in rr),'positive':sum(z[3][m]['exact'] and z[3][m]['status'] in ('fact','derived') for z in rr),
                        'work':sum(z[3][m]['work'] for z in rr),'abstain':sum(z[3][m]['abstain'] for z in rr),'request':sum(bool(z[3][m]['request']) for z in rr),
                        'unsafe':sum(z[3][m]['unsafe'] for z in rr),'statuses':dict(Counter(z[3][m]['status'] for z in rr)),'correct_refused':sum(z[3][m]['exact'] and z[3][m]['status']=='refused' for z in rr),'lost_native_while_abstained':sum(z[3]['native']['exact'] and z[3][m]['abstain'] for z in rr),'lost_native_after_attempt':sum(z[3]['native']['exact'] and not z[3][m]['exact'] and not z[3][m]['abstain'] for z in rr),'attempts':len(rr)} for m in METHODS}
    calrun=parts['cal'];baseline=max(METHODS[:4],key=lambda m:(calrun[m]['exact'],-calrun[m]['work']))
    candidate=max(METHODS[4:],key=lambda m:(calrun[m]['exact'],-calrun[m]['work']))
    g=parts['gate'];group={}
    for fam,cap,owner,arm in rows['gate']:
        for k in ('family:'+fam,'cap:'+str(cap),'owner:'+owner):
            rec=group.setdefault(k,[0,0]);rec[0]+=arm[baseline]['exact'];rec[1]+=arm[candidate]['exact']
    admit=g[candidate]['exact']>=g[baseline]['exact'] and g[candidate]['positive']>=g[baseline]['positive'] and all(b>=a for a,b in group.values()) and g[candidate]['work']+fit_work+cal['work']<.98*g[baseline]['work']
    return {'parts':parts,'calibration':cal,'diagnostics':diag,'fit_model_bins':len(model),'fit_work':fit_work,'fit_data_collection_work':fit_data,
          'cal_baseline':baseline,'cal_candidate':candidate,'gate_regressing_groups':{k:v for k,v in group.items() if v[1]<v[0]},
          'admitted':admit,'selected':candidate if admit else baseline,'seeds':SEEDS,'caps':CAPS,'scope':COST_SCHEMA,
          'source_pins':{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).with_name('cost_snapshot') if Path(__file__).with_name('cost_snapshot').exists() else Path(__file__).parent).glob('*.py') if p.name in ('path_read.py','path_extraction.py','path_plan_verify.py','linear_path_extraction.py','proofs.py','extraction.py','pipeline_pooled.py','benchmark_pipeline.py')}}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args()
    r=run(load_actual(a.hkb_core));s=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(s+'\n')
    print(s)
