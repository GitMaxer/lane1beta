"""M178 source-aware fusion of repeated HAPT state observations.
Repeat windows same participant are correlated, not independent votes.
Calibrate positive same-state and negative contradictory pairs on separate
participants. Avoid choosing a fusion model by held outcomes.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_hapt_directed_roles import STATES
from .goal_context_owner import numeric,frame,tuples,scores,classify
from .numeric_leaf_support import threshold,qualify

def run(seed,events,users):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'fit':u[:6],'cal':u[6:10],'held':u[23:]}
    cache={(p,a):numeric(frame(events[p,a]['before']),256) for p in list(parts['fit'])+list(parts['cal'])+list(parts['held']) for a in STATES}
    raw={};geom={}
    for p in parts['fit']:
        for a,(s,g) in STATES.items():
            b,z=cache[p,a];raw.setdefault(s,[]).append(b);geom.setdefault(s,[]).append(z)
    rp,gp=tuples(raw),tuples(geom);states=tuple(sorted(raw));ix={s:i for i,s in enumerate(states)}
    sc={}
    for k,(b,z) in cache.items():
        g=scores(z,gp);r=scores(b,rp);sc[k]=np.array([[g[s],r[s]] for s in states])
    vals=[];lower={s:[] for s in states}
    for p in parts['cal']:
        for a,(s,g) in STATES.items():
            v=sc[p,a];rank=np.argsort(v[:,0])[::-1];vals.append((float(v[rank[0],0]-v[rank[1],0]),float(v[rank[0],0]),int(states[rank[0]]==s)));lower[s].append(v[ix[s]])
    sg=threshold(vals);lb=np.stack([np.min(lower[s],axis=0) for s in states])
    # Normalize geometry/raw support per view with independent CAL scale.
    # No probability multiplication; repeat raw and geometry are correlated.
    spread=np.maximum(np.stack([np.std(lower[s],axis=0) for s in states]),.025)
    def single(v):
        rank=np.argsort(v[:,0])[::-1];s=states[rank[0]];pl={states[i] for i,row in enumerate(v) if np.all(row>=lb[i])}
        return s if pl=={s} and qualify(sg,float(v[rank[0],0]-v[rank[1],0]),float(v[rank[0],0])) else None
    def pairs(people):
        for p in people:
            for a,(s,g) in STATES.items():
                same=next(a0 for a0,(s0,g0) in STATES.items() if s0==s and a0!=a)
                yield p,sc[p,a],sc[p,same],s
                for other in states:
                    if other!=s:
                        a2=next(a0 for a0,(s0,g0) in STATES.items() if s0==other)
                        yield p,sc[p,a],sc[p,a2],None
    def evidence(v,w,mode):
        a,b=(v-lb)/spread,(w-lb)/spread
        # A pair may trade one weak view for another only under CAL proof.
        if mode=='min_all':z=np.minimum(a,b).min(axis=1)
        elif mode=='mean_view_min':z=np.mean((a,b),axis=0).min(axis=1)
        elif mode=='mean_min_view':z=.5*(a.min(axis=1)+b.min(axis=1))
        elif mode=='trimmed':z=np.sort(np.concatenate((a,b),axis=1),axis=1)[:,:3].mean(axis=1)
        elif mode=='geometry_pool':z=.5*(v[:,0]+w[:,0])
        else:raise ValueError(mode)
        rank=np.argsort(z)[::-1];return states[rank[0]],float(z[rank[0]]-z[rank[1]]),float(z[rank[0]])
    modes=('min_all','mean_view_min','mean_min_view','trimmed','geometry_pool')
    gates={}
    calibration=list(pairs(parts['cal']))
    for mode in modes:
        vals=[]
        for p,v,w,target in calibration:
            a,m,s=evidence(v,w,mode);vals.append((m,s,int(a==target)))
        gates[mode]=threshold(vals)
    def route(v,w,mode):
        a=single(v);b=single(w)
        if mode=='single':return a
        if mode=='strict_repeat':return a if a is not None and a==b else None
        if mode=='intersection':
            z={states[i] for i,row in enumerate(v) if np.all(row>=lb[i])}&{states[i] for i,row in enumerate(w) if np.all(row>=lb[i])}
            return next(iter(z)) if len(z)==1 else None
        if mode=='no_conflict_intersection':
            z={states[i] for i,row in enumerate(v) if np.all(row>=lb[i])}&{states[i] for i,row in enumerate(w) if np.all(row>=lb[i])}
            s=next(iter(z)) if len(z)==1 else None
            return s if s is not None and (a in (None,s) and b in (None,s)) else None
        x,m,s=evidence(v,w,mode)
        return x if qualify(gates[mode],m,s) and (a in (None,x) and b in (None,x)) else None
    opts=('single','strict_repeat','intersection','no_conflict_intersection')+modes
    def evaluate(cases,mode):
        k=dict(good=0,wrong=0,refused=0,positive=0,negative=0,conflict_false=0,group_error=0);bad=set()
        for p,v,w,target in cases:
            z=route(v,w,mode);k['positive']+=int(target is not None);k['negative']+=int(target is None)
            if z is None:k['refused']+=1
            elif z==target:k['good']+=1
            else:
                k['wrong']+=1;k['conflict_false']+=int(target is None);bad.add(p)
        k['group_error']=len(bad);return k
    cal={m:evaluate(calibration,m) for m in opts};held=list(pairs(parts['held']));res={m:evaluate(held,m) for m in opts}
    # Select only a CAL zero-error model, not based on held performance.
    selected=max((m for m in opts[1:] if cal[m]['wrong']==0),key=lambda m:(cal[m]['good'],m=='strict_repeat'),default=None)
    return dict(seed=seed,participants={k:len(v) for k,v in parts.items()},gates=gates,cal=cal,held=res,selected=selected,selected_held=None if selected is None else res[selected])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (171101,171111,171121,171131,171141,171151,178101,178111,178121,178131,178141,178151):
        z=run(seed,events,users);rows.append(z);print(seed,z['selected'],z['selected_held'],flush=True)
    a.out.write_text(json.dumps(dict(scope='correlated same participant repeated state observations, CAL contrasting wrong-posture pairs, no independent likelihood multiplication',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,research=['https://proceedings.mlr.press/v100/biyik20a.html','https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Hyperdimensional_Uncertainty_Quantification_for_Multimodal_Uncertainty_Fusion_in_Autonomous_Vehicles_CVPR_2025_paper.pdf','https://www.sciencedirect.com/science/article/pii/S0888613X16300718'],panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
