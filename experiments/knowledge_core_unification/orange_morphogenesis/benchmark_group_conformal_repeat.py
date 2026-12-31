"""M179 participant-group false-admission bound for repeated HAPT posture.
The family of correct/contradictory pairs per participant is fixed. Model
selection before independent group calibration; exchangeability assumption.
No claim of conditional accuracy or guarantee against adversarial sources.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_hapt_directed_roles import STATES
from .goal_context_owner import numeric,frame,tuples,scores

def run(seed,events,users):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'fit':u[:9],'select':u[9:13],'cal':u[13:22],'held':u[22:]}
    cache={(p,a):numeric(frame(events[p,a]['before']),256) for p in u for a in STATES};raw={};geom={}
    for p in parts['fit']:
        for a,(s,g) in STATES.items():
            b,z=cache[p,a];raw.setdefault(s,[]).append(b);geom.setdefault(s,[]).append(z)
    rp,gp=tuples(raw),tuples(geom);states=tuple(sorted(raw));ix={s:i for i,s in enumerate(states)}
    sc={}
    for k,(b,z) in cache.items():
        g=scores(z,gp);r=scores(b,rp);sc[k]=np.array([[g[s],r[s]] for s in states])
    lower={s:[] for s in states}
    for p in parts['select']:
        for a,(s,g) in STATES.items():lower[s].append(sc[p,a][ix[s]])
    lb=np.stack([np.min(lower[s],axis=0) for s in states]);spread=np.maximum(np.stack([np.std(lower[s],axis=0) for s in states]),.025)
    def cases(people):
        for p in people:
            for a,(s,g) in STATES.items():
                same=next(a0 for a0,(s0,g0) in STATES.items() if s0==s and a0!=a)
                yield p,sc[p,a],sc[p,same],s
                for other in states:
                    if other!=s:
                        a2=next(a0 for a0,(s0,g0) in STATES.items() if s0==other)
                        yield p,sc[p,a],sc[p,a2],None
    def candidate(v,w,mode):
        a,b=(v-lb)/spread,(w-lb)/spread
        if mode=='min_all':z=np.minimum(a,b).min(axis=1)
        elif mode=='mean_view_min':z=np.mean((a,b),axis=0).min(axis=1)
        elif mode=='mean_min_view':z=.5*(a.min(axis=1)+b.min(axis=1))
        elif mode=='trimmed':z=np.sort(np.concatenate((a,b),axis=1),axis=1)[:,:3].mean(axis=1)
        elif mode=='geometry_pool':z=.5*(v[:,0]+w[:,0]);z=(z-.9)/.05
        elif mode=='geometry_min':z=(np.minimum(v[:,0],w[:,0])-.9)/.05
        else:raise ValueError(mode)
        rank=np.argsort(z)[::-1];best=rank[0];margin=z[best]-z[rank[1]]
        # Confidence is support + conservative relative separation, not a posterior.
        return states[best],float(min(z[best],margin))
    modes=('min_all','mean_view_min','mean_min_view','trimmed','geometry_pool','geometry_min')
    def summarize(people,mode):
        return [(p,*candidate(v,w,mode),target) for p,v,w,target in cases(people)]
    def false_max(records,people):
        return np.array([max((s for p0,pred,s,target in records if p0==p and pred!=target),default=-np.inf) for p in people])
    opts={}
    for mode in modes:
        r=summarize(parts['select'],mode);bad=false_max(r,parts['select']);cut=max(bad)
        opts[mode]=int(sum(pred==target and s>cut for p,pred,s,target in r))
    selected=max(modes,key=lambda m:(opts[m],m=='min_all'))
    results={}
    for mode in modes:
        cal=summarize(parts['cal'],mode);held=summarize(parts['held'],mode);bad=false_max(cal,parts['cal']);out={}
        for alpha in (.1,.2,.3):
            k=dict(good=0,wrong=0,refused=0,conflict_false=0,group_error=0,positive=0,negative=0);errors=set()
            for p,pred,s,target in held:
                k['positive']+=int(target is not None);k['negative']+=int(target is None)
                pv=(1+int(np.sum(bad>=s)))/(len(bad)+1)
                if pv>alpha:k['refused']+=1
                elif pred==target:k['good']+=1
                else:k['wrong']+=1;k['conflict_false']+=int(target is None);errors.add(p)
            k['group_error']=len(errors);out[str(alpha)]=k
        results[mode]=dict(cal_false_max=[None if not np.isfinite(x) else float(x) for x in bad],held=out)
    return dict(seed=seed,participants={k:len(v) for k,v in parts.items()},selection_supported=opts,selected=selected,results=results,selected_held=results[selected]['held'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in range(179101,179221,10):
        z=run(seed,events,users);rows.append(z);print(seed,z['selected'],z['selected_held']['0.1'],flush=True)
    a.out.write_text(json.dumps(dict(scope='participant group false-admission rank calibration; fixed family of repeat positive and contrary negative pairs; marginal under exchangeability only, no conditional guarantee; reused overlapping panels are not independent population trials',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
