#!/usr/bin/env python3
"""GOA B02: observed-audit depth policy, protected simple queries, OOD fallback."""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, time
from pathlib import Path
import numpy as np
from l1 import World, Query, Meter, PRI, CTX, BUDGETS, ACTIONS, Result

DEPTHS=np.asarray(BUDGETS,dtype=int)

@dataclasses.dataclass
class Observed:
    answer: int|None
    kind: str
    cert: tuple
    refusal: str
    work: object
    prefix: int

def run_observed(w,q,budget):
    """Inference only; cannot access the synthetic gold oracle."""
    t=time.perf_counter_ns()
    meter=Meter(w,q,int(budget));node=q.start;cert=[];ref=""
    for r in q.roles:
        obj,cc,state=meter.inspect(node,r)
        if state=="missing":
            a,b=PRI+2*r,PRI+2*r+1
            mid,c1,s1=meter.inspect(node,a)
            if s1=="ok":
                obj,c2,s2=meter.inspect(mid,b);cc=c1+c2;state=s2
            else:
                obj=None;cc=();state=s1
        if state!="ok":
            ref=state;break
        cert.append(cc);node=obj
    prefix=meter.work.probes;geo=meter.geometry()
    if len(cert)==len(q.roles):answer=node;kind="proof"
    elif ref=="conflict":answer=None;kind="abstain"
    elif geo is not None:answer=geo;kind="hypothesis"
    else:answer=None;kind="abstain"
    meter.work.elapsed_ns=time.perf_counter_ns()-t
    return Observed(answer,kind,tuple(cert),ref,meter.work,prefix)

def evaluate(w,q,a):
    """Only final independent evaluation may call synthetic truth."""
    correct=a.answer==w.truth(q)
    valid=a.kind=='proof' and w.certificate_check(q,a.answer,a.cert)
    utility=(1. if correct and valid else -2.) if a.kind=='proof' else (
        (.4 if correct else -.5) if a.kind=='hypothesis' else 0.)
    return correct,valid,utility

def observed_single(w,c,s,r):
    vv={f.obj for f in w.observed[c,s,r] if f.verified}
    if len(vv)>1:return None,"conflict"
    if vv:return next(iter(vv)),"ok"
    return None,"missing"

def observed_both(w,c,s,r):
    """Independent direct and explicitly known 2-relation composition."""
    d,ds=observed_single(w,c,s,r)
    mid,as_=observed_single(w,c,s,PRI+2*r)
    comp=None;cs=as_
    if as_=="ok":comp,cs=observed_single(w,c,mid,PRI+2*r+1)
    return d,ds,comp,cs

def audit(w,q):
    """Observed proxy only; no ground truth access. Refuse disagreements."""
    node=q.start;double=0
    for r in q.roles:
        d,ds,a,as_=observed_both(w,q.context,node,r)
        if ds=='conflict' or as_=='conflict':
            return None,0.,'conflict'
        if ds=='ok' and as_=='ok':
            if d!=a:return None,0.,'disagreement'
            double+=1;node=d
        elif ds=='ok':node=d
        elif as_=='ok':node=a
        else:return None,0.,'missing'
    # Single-source paths have lower weight. Audit agreement is not truth.
    return node,.5+.5*double/len(q.roles),'ok'

def feedback(a,target,state):
    if target is None:
        # Unknown/no corroborated target provides no semantic supervision.
        # A discovered source conflict is a reason for conservative refusal.
        return 0. if a.kind=='abstain' else (-.25 if state in ('conflict','disagreement') else 0.)
    correct=a.answer==target
    if a.kind=='proof':return 1. if correct else -2.
    if a.kind=='hypothesis':return .4 if correct else -.5
    return 0.

def context_diagnostics(w):
    rows=[]
    for c in range(CTX):
        pair=agree=conflict=0;n=len(w.calibration)*PRI
        for s in w.calibration:
            for r in range(PRI):
                d,ds,a,as_=observed_both(w,c,int(s),r)
                if ds=='conflict' or as_=='conflict':conflict+=1
                if ds=='ok' and as_=='ok':
                    pair+=1;agree+=int(d==a)
        # Stabilized disagreement estimate; finite even at zero paired support.
        rows.append(np.array([w.coverage[c,:PRI].mean(),w.coverage[c,PRI:].mean(),
             w.coherence[c,:PRI].mean(),w.coherence[c,PRI:].mean(),
             w.fanout[c,:PRI].mean()/8,w.fanout[c,PRI:].mean()/8,
             pair/n,(pair-agree+.5)/(pair+1),conflict/n],dtype=float))
    return np.stack(rows)

def features(w,q,diag):
    return np.concatenate([w.features(q),diag[q.context]])

def build_panel(seed,side,dim,qcount,drift,fit):
    w=World(seed,side,dim,drift)
    diag=context_diagnostics(w)
    qs=w.queries(qcount)
    feats=np.stack([features(w,q,diag) for q in qs])
    rr=[[run_observed(w,q,b) for b in DEPTHS] for q in qs]
    panel={"seed":seed,"w":w,"diag":diag,"queries":qs,"features":feats,
           "depth":np.array([len(q.roles) for q in qs]),"results":rr}
    if fit:
        audits=[audit(w,q) for q in qs]
        panel['audit_states']={}
        for _,_,s in audits:panel['audit_states'][s]=panel['audit_states'].get(s,0)+1
        panel['weight']=np.array([v[1] if v[0] is not None else (.25 if v[2] in ('conflict','disagreement') else 0.) for v in audits])
        panel['feedback']=np.array([[feedback(a,target,state) for a in row] for row,(target,_,state) in zip(rr,audits)])
    return panel

def fit_score(fit,ridge=1.0):
    x=np.concatenate([p['features'] for p in fit]);y=np.concatenate([p['feedback'] for p in fit]);w=np.concatenate([p['weight'] for p in fit])
    pen=ridge*np.eye(x.shape[1]);pen[0,0]=1e-8
    return np.linalg.solve(x.T@(x*w[:,None])+pen,x.T@(y*w[:,None]))

def ood_fit(fit):
    diag=np.concatenate([p['diag'] for p in fit]);groups=np.repeat(np.arange(len(fit)),CTX)
    mean=diag.mean(axis=0);sd=np.maximum(diag.std(axis=0),.02)
    z=(diag-mean)/sd
    d=np.sqrt(np.mean((z[:,None]-z[None,:])**2,axis=-1))
    d[groups[:,None]==groups[None,:]]=np.inf
    scores=d.min(axis=1)
    # finite-sample quantile using observed FIT distance only.
    threshold=float(np.quantile(scores,.95,method='higher'))
    return {"mean":mean,"sd":sd,"reference":z,"threshold":threshold,"lwo":scores}

def ood_score(guard,diag):
    z=(diag-guard['mean'])/guard['sd']
    return np.sqrt(np.mean((z[:,None]-guard['reference'][None,:])**2,axis=-1)).min(axis=1)

def allocate(scores,eligible,lam,return_log=False):
    """No prefix borrowing; terminal exact budget.

    Batch admission may count future eligible descriptors, but never see future
    answers/outcomes. Policy score at step i depends only on current features.
    """
    eligible=np.asarray(eligible,dtype=bool);n=len(eligible)
    remain=np.cumsum(eligible[::-1])[::-1]-eligible.astype(int)
    out=np.ones(n,dtype=int);credit=0;log=[]
    for i in range(n):
        if not eligible[i]:
            a=1
        else:
            feasible=[j for j,b in enumerate(DEPTHS) if 0<=credit+16-b<=8*int(remain[i])]
            a=max(feasible,key=lambda j:(scores[i,j]-lam*(DEPTHS[j]-16),-abs(j-1),-j))
        out[i]=a;credit+=16-int(DEPTHS[a]);log.append(credit)
        assert credit>=0
    assert credit==0
    assert np.all(out[~eligible]==1)
    return (out,np.asarray(log)) if return_log else out

def fit_lambda(fit,model):
    candidates=(0.,.0025,.005,.01,.02,.04,.08)
    values=[]
    for lam in candidates:
        numerator=denominator=0.
        for p in fit:
            a=allocate(p['features']@model,p['depth']>1,lam)
            numerator+=float((p['feedback'][np.arange(len(a)),a]*p['weight']).sum())
            denominator+=float(p['weight'].sum())
        values.append(numerator/max(denominator,1))
    return candidates[int(np.argmax(values))],dict(zip(map(str,candidates),values))

def summarise(p,choice,truths=None):
    """Evaluate only after all route decisions are frozen."""
    qlist=p['queries'];rows=p['results'];w=p['w'];out={}
    def add(k,v):out[k]=out.get(k,0)+v
    for q,row,j in zip(qlist,rows,choice):
        a=row[int(j)];correct,valid,u=evaluate(w,q,a)
        group='simple' if len(q.roles)==1 else 'complex'
        for k,v in [('queries',1),('utility',u),('correct',int(correct)),
                    ('certificate_valid',int(valid)),('proof_correct',int(valid and correct)),
                    ('false_proof',int(a.kind=='proof' and not (valid and correct))),
                    ('wrong_hypothesis',int(a.kind=='hypothesis' and not correct)),
                    ('correct_hypothesis',int(a.kind=='hypothesis' and correct)),
                    ('abstain',int(a.kind=='abstain')),('productive_probes',a.prefix if a.kind=='proof' or a.refusal=='conflict' else int(DEPTHS[j])),
                    (f'budget_{DEPTHS[j]}',1),(f'{group}_queries',1),(f'{group}_utility',u),
                    (f'{group}_correct',int(correct)),(f'{group}_false_proof',int(a.kind=='proof' and not (valid and correct))),
                    (f'{group}_proof_correct',int(correct and valid))]:
            add(k,v)
        for k,v in dataclasses.asdict(a.work).items():add(k,v)
    assert out['probes']==len(choice)*16
    return out

def shuffled(choice,eligible,rng):
    out=choice.copy();out[eligible]=rng.permutation(choice[eligible]);return out

def choose_all(p,model,guard,lam,repeats=8):
    n=len(p['queries']);x=p['features'];scores=x@model
    ood=ood_score(guard,p['diag']);ok=ood<=guard['threshold']
    complex_=p['depth']>1
    allowed=complex_ & np.array([ok[q.context] for q in p['queries']])
    all_=np.ones(n,dtype=bool)
    fixed=np.ones(n,dtype=int)
    raw=allocate(scores,all_,lam)
    protect=allocate(scores,complex_,lam)
    guarded=allocate(scores,allowed,lam)
    # Strong transparent depth heuristic: prefer saving for depth2 and spending
    # at depth4; no learned utility or context selection. Fixed 16 at depth3
    # where possible, exact same budget envelope.
    depth_bias=(p['depth']-3).astype(float)
    heur=np.stack([-depth_bias,np.zeros(n),depth_bias],axis=1)
    static=allocate(heur,complex_,0.)
    plans={'fixed_refine16':fixed,'unguarded_depth':raw,
           'protected_depth':protect,'guarded_depth':guarded,
           'static_depth_heuristic':static}
    rng=np.random.default_rng(p['seed']+192_837)
    for i in range(repeats):
        plans[f'guarded_quota_shuffle_{i}']=shuffled(guarded,allowed,rng)
        plans[f'protected_quota_shuffle_{i}']=shuffled(protect,complex_,rng)
    for key in ('protected_depth','guarded_depth','static_depth_heuristic'):
        assert np.all(plans[key][~complex_]==1)
    # Guard sensitivity: count observable OOD. Never consult drift flag.
    info={'ood_scores':ood.tolist(),'threshold':float(guard['threshold']),
          'accepted_contexts':int(ok.sum()),'contexts_total':CTX,
          'eligible_complex_queries':int(allowed.sum()),'complex_queries':int(complex_.sum()),
          'guarded_non16':int(np.sum(guarded!=1)),'protected_non16':int(np.sum(protect!=1))}
    return plans,info

def pooled(per):
    names=next(iter(per.values()))['policies'].keys()
    out={}
    for name in names:
        rows=[p['policies'][name] for p in per.values()]
        d={}
        for r in rows:
            for k,v in r.items():d[k]=d.get(k,0)+v
        for group in ('simple','complex'):
            d[f'{group}_mean_utility']=d[f'{group}_utility']/max(1,d[f'{group}_queries'])
            d[f'{group}_accuracy']=d[f'{group}_correct']/max(1,d[f'{group}_queries'])
        d['mean_utility']=d['utility']/d['queries']
        d['accuracy']=d['correct']/d['queries']
        d['mean_us']=d['elapsed_ns']/d['queries']/1e3
        d['mean_productive_probes']=d['productive_probes']/d['queries']
        out[name]=d
    return out

def contrasts(per):
    rng=np.random.default_rng(2027010217);out={}
    for mode in ('unguarded_depth','protected_depth','guarded_depth','static_depth_heuristic'):
        for control in ('fixed_refine16','protected_depth','guarded_quota_shuffle_mean','protected_quota_shuffle_mean'):
            if mode==control:continue
            ds=[]
            for w in per.values():
                policies=w['policies']
                a=policies[mode]['utility']/policies[mode]['queries']
                if control.endswith('_mean'):
                    pref=control.removesuffix('mean')
                    b=np.mean([p['utility']/p['queries'] for k,p in policies.items() if k.startswith(pref)])
                else:
                    z=policies[control];b=z['utility']/z['queries']
                ds.append(a-b)
            v=np.asarray(ds);boot=v[rng.integers(len(v),size=(10000,len(v)))].mean(axis=1)
            out[f'{mode}_minus_{control}']={'mean_delta':float(v.mean()),'wins':int((v>1e-10).sum()),'ties':int((np.abs(v)<=1e-10).sum()),'worlds':len(v),'bootstrap_world_95ci':np.quantile(boot,[.025,.975]).tolist(),'per_world_delta':v.tolist()}
    return out

def clean(obj):
    if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items() if k not in ('elapsed_ns','mean_us','elapsed_seconds','sha256')}
    if isinstance(obj,list):return [clean(v) for v in obj]
    return obj

def campaign(side,dim,qcount,nfit,nheld,ndrift,seed):
    t=time.perf_counter()
    ss=np.random.SeedSequence(seed).generate_state(nfit+nheld+ndrift)
    sets=[list(map(int,ss[:nfit])),list(map(int,ss[nfit:nfit+nheld])),list(map(int,ss[nfit+nheld:]))]
    fit=[build_panel(s,side,dim,qcount,False,True) for s in sets[0]]
    model=fit_score(fit);guard=ood_fit(fit);lam,grid=fit_lambda(fit,model)
    states={}
    for p in fit:
        for k,v in p['audit_states'].items():states[k]=states.get(k,0)+v
    result={'scope':'synthetic GOA observed-only depth calibration and OOD guard',
      'params':{'side':side,'entities':side*side,'dim':dim,'queries_per_world':qcount,
                'fit_worlds':nfit,'held_worlds':nheld,'drift_worlds':ndrift,'seed':seed},
      'seeds':dict(zip(('fit','held','drift'),sets)),
      'fit':{'weights':model.tolist(),'lambda':lam,'lambda_values':grid,'audit_states':states,
             'guard':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in guard.items()}}}
    # Release fit worlds (large graph) before evaluation.
    del fit
    for label,seeds in zip(('held','drift'),sets[1:]):
        per={}
        for s in seeds:
            p=build_panel(s,side,dim,qcount,label=='drift',False)
            plans,info=choose_all(p,model,guard,lam)
            # All policies frozen before the *first* hidden-truth evaluation.
            per[str(s)]={'diagnostics':info,'policies':{k:summarise(p,v) for k,v in plans.items()}}
        pool=pooled(per);info={}
        for row in per.values():
            for k,v in row['diagnostics'].items():
                if isinstance(v,int):info[k]=info.get(k,0)+v
        quota={}
        for pre in ('guarded','protected'):
            v=[x['mean_utility'] for k,x in pool.items() if k.startswith(f'{pre}_quota_shuffle_')]
            quota[pre]=float(np.mean(v))
        result[label]={'worlds':per,'pooled':pool,'guard_counts':info,
                       'quota_shuffle_mean_utility':quota,'paired_contrasts':contrasts(per)}
    result['elapsed_seconds']=time.perf_counter()-t
    raw=json.dumps(clean(result),sort_keys=True,separators=(',',':'))
    result['sha256']=hashlib.sha256(raw.encode()).hexdigest()
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--side',type=int,default=20);a.add_argument('--dim',type=int,default=64)
    a.add_argument('--queries',type=int,default=384);a.add_argument('--fit-worlds',type=int,default=12)
    a.add_argument('--held-worlds',type=int,default=12);a.add_argument('--drift-worlds',type=int,default=12)
    a.add_argument('--seed',type=int,default=2027010217);a.add_argument('--out',type=Path,default=Path('b02_result.json'))
    z=a.parse_args()
    if z.fit_worlds<2 or min(z.held_worlds,z.drift_worlds,z.queries)<1:raise ValueError("use ≥2 fit worlds and positive panels")
    r=campaign(z.side,z.dim,z.queries,z.fit_worlds,z.held_worlds,z.drift_worlds,z.seed)
    z.out.parent.mkdir(parents=True,exist_ok=True)
    z.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print('FIT audits',r['fit']['audit_states'],'lambda',r['fit']['lambda'],'threshold',r['fit']['guard']['threshold'])
    for label in ('held','drift'):
        print(label,r[label]['guard_counts'])
        for k,v in r[label]['pooled'].items():
            if 'shuffle' in k:continue
            print(k,'utility',round(v['mean_utility'],6),'simple',round(v['simple_mean_utility'],6),
                  'complex',round(v['complex_mean_utility'],6),'accuracy',round(v['accuracy'],6),
                  'falseproof',v['false_proof'],'probes',v['probes'])
        print('quota controls',r[label]['quota_shuffle_mean_utility'])
    print('sha256',r['sha256'],'elapsed',r['elapsed_seconds'])
if __name__=='__main__':main()
