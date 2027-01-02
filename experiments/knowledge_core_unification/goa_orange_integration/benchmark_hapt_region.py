"""Held participant and held ordered transition pair; physically observed HAPT.

Compare oriented parallelepiped membership with equally parameterized learned
Euclidean ellipsoids (same full covariance, centre, threshold). No language,
HKB retrieval, causal law discovery or native generation is tested here.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .region import Region, SourcePin
from ..orange_spatial_atlas.benchmark_hapt_atlas import load, PHRASES

PAIRS={7:(5,4),8:(4,5),9:(4,6),10:(6,4),11:(5,6),12:(6,5)}
POSTURES=(4,5,6)


def physical(e):
    arr=np.stack([e['before'][:,:3].mean(0),e['after'][:,:3].mean(0)])
    return arr/np.maximum(np.linalg.norm(arr,axis=1,keepdims=True),1e-12)


def fit(x,y):
    rows=[]
    for posture in POSTURES:
        pts=x[y==posture]
        center=pts.mean(0)
        cov=np.cov(pts.T)+0.01*np.eye(x.shape[1])
        eig,vec=np.linalg.eigh(cov)
        whitener=(vec/np.sqrt(eig)).T
        rows.append((center,whitener))
    return rows


def scores(x,model,method):
    arr=[]
    for center,whitener in model:
        z=(x-center)@whitener.T
        arr.append(np.max(np.abs(z),axis=-1) if method=='box' else np.linalg.norm(z,axis=-1))
    return np.stack(arr,axis=-1)


def predict(x,model,method):
    s=scores(x,model,method)
    idx=s.argmin(-1)
    return np.array(POSTURES)[idx],np.take_along_axis(s,idx[...,None],axis=-1)[...,0],s


def threshold(x,y,model,method):
    pred,dist,_=predict(x,model,method)
    correct=(pred==y).all(1)
    maxdist=dist.max(1)
    # Deterministic maximum coverage with zero CAL mistakes; disjoint people.
    candidates=np.r_[-1.,np.unique(maxdist)]
    options=[(int((maxdist<=t).sum()),float(t)) for t in candidates if not ((maxdist<=t)&~correct).any()]
    return max(options)[1]


def run(path):
    events,users=load(path)
    rows=[]
    for seed in (6197,7237,8657,9973):
        rng=np.random.default_rng(seed); perm=rng.permutation(users)
        ids=(set(perm[:12]),set(perm[12:19]),set(perm[19:]))
        for hold in PAIRS:
            data=[]
            for i,group in enumerate(ids):
                d=[(physical(events[u,a]),PAIRS[a],a) for u in sorted(group) for a in PAIRS if i==2 or a!=hold]
                data.append((np.stack([v[0] for v in d]),np.array([v[1] for v in d]),np.array([v[2] for v in d])))
            (f,fy,_),(c,cy,_),(h,hy,ha)=data
            model=fit(f.reshape(-1,3),fy.ravel()); masks={'unseen_pair':ha==hold,'seen_pairs':ha!=hold}
            # Both methods have identical fitted centre/whitener arrays, one threshold.
            for method in ('box','ellipsoid'):
                t=threshold(c,cy,model,method)
                pred,dist,s=predict(h,model,method)
                accepted=dist.max(1)<=t
                correct=(pred==hy).all(1)
                # Explicit Region membership check on non-boundaries for the box;
                # selected posture may still be a wrong hypothesis externally.
                if method=='box' and t>0:
                    for i,(center,whitener) in enumerate(model):
                        offset=whitener@center
                        r=Region('sensor-physical',whitener,offset-t,offset+t,(SourcePin('HAPT-FIT',f'{seed}:{hold}'),))
                        state=r.membership(h.reshape(-1,3)).reshape(len(h),2)
                        away=np.abs(s[...,i]-t)>1e-8
                        assert np.array_equal(state[away]==1,(s[...,i]<t)[away])
                start=perf_counter()
                for _ in range(100): predict(h,model,method)
                ms=(perf_counter()-start)*10
                for name,mask in masks.items():
                    rows.append(dict(seed=seed,held_transition=hold,method=method,panel=name,n=int(mask.sum()),top1_correct=int((correct&mask).sum()),accepted=int((accepted&mask).sum()),correct_accepted=int((correct&accepted&mask).sum()),errors=int((~correct&accepted&mask).sum()),fit_people=len(ids[0]),cal_people=len(ids[1]),held_people=len(ids[2]),threshold=t,model_array_bytes=sum(a.nbytes for pair in model for a in pair)+8,latency_ms_per_panel=ms,additional_hkb_reads=0))
    summary={}
    for method in ('box','ellipsoid'):
        for panel in ('unseen_pair','seen_pairs'):
            rr=[v for v in rows if v['method']==method and v['panel']==panel]
            summary[f'{method}/{panel}']={k:sum(r[k] for r in rr) for k in ('n','top1_correct','accepted','correct_accepted','errors')}
            summary[f'{method}/{panel}']['median_latency_ms_per_panel']=median(r['latency_ms_per_panel'] for r in rr)
    return dict(source='https://doi.org/10.24432/C54G7M',archive_sha=sha256(path.read_bytes()).hexdigest(),participants=len(users),caveat='Human annotated physical postures, not semantic or autonomous discovery. Subjects reused across split seeds; aggregate counts are not independent samples. Equal common 3D whiteners and centers, one threshold; no HKB I/O. Correct refusal on unseen labels not measured.',summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(a.hapt),indent=2))
