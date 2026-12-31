"""M50 state representation selection by participant-disjoint FIT-only
crossvalidation, then fixed independent CAL zero-cross-accept threshold.
Actual raw pre-window accelerometer+gyro; no action label at test input.
Detached state geometry, not an integrated reader or finite-sample guarantee.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES,BEFORE,vector

def feature(x,mode,width=256):
    x=np.asarray(x,float);a=x[:,:3];w=x[:,3:];g=np.mean(a,axis=0);gn=np.linalg.norm(g);u=g/max(gn,1e-9)
    if mode=='raw':return np.asarray(vector(x,x,width,'boundary_state'))
    if mode=='relative':return np.asarray(vector(x,x,width,'relative_motion'))
    if mode=='gravity':return u
    if mode=='gravity_dynamic':
        # Axis direction, variation magnitude and angular motion; fixed
        # physical scales prior to any FIT/CAL/HELD. Not a derived class ID.
        return np.r_[u,.5*(gn-1),np.std(a,axis=0),.5*np.mean(w,axis=0),.5*np.std(w,axis=0)]
    raise ValueError(mode)

def score(x,pos,neg,k):
    p=np.sort(np.linalg.norm(pos-x,axis=1));n=np.sort(np.linalg.norm(neg-x,axis=1))
    p=float(np.mean(p[:k]));n=float(np.mean(n[:k]));return (n-p)/max(n+p,1e-12)

def run(seed,events,users):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));gf,gc,held=u[:8],u[8:16],u[24:];classes=sorted(set(BEFORE.values()));result={}
    # 3 postures, each two transitions per participant (distinct action).
    cache={(int(s),a,m):feature(events[s,a]['before'],m) for s in u for a in PHRASES for m in ('raw','relative','gravity','gravity_dynamic')}
    def observations(part,m):return [(int(s),a,BEFORE[a],cache[int(s),a,m]) for s in part for a in PHRASES]
    def arrays(rows,c):return np.stack([r[3] for r in rows if r[2]==c]),np.stack([r[3] for r in rows if r[2]!=c])
    for method in ('raw','relative','gravity','gravity_dynamic','selected'):
        models={};details={}
        for c in classes:
            choices=[(m,k) for m in ('raw','relative','gravity','gravity_dynamic') for k in (1,3)] if method=='selected' else [(method,1)]
            quality=[]
            for m,k in choices:
                vals=[]
                for s in gf:
                    train=observations([v for v in gf if v!=s],m);p,n=arrays(train,c)
                    for _,a,label,x in observations([s],m):vals.append((label==c,score(x,p,n,k)))
                # FIT only: per-posture rank AUC, not CAL or HELD.
                pos=[z for t,z in vals if t];neg=[z for t,z in vals if not t]
                auc=float(np.mean(np.asarray(pos)[:,None]>np.asarray(neg)[None,:])+.5*np.mean(np.asarray(pos)[:,None]==np.asarray(neg)[None,:]))
                quality.append((auc,m,k))
            auc,m,k=max(quality,key=lambda z:z[0]);p,n=arrays(observations(gf,m),c);cal=observations(gc,m)
            cp=[score(x,p,n,k) for _,_,label,x in cal if label==c];cn=[score(x,p,n,k) for _,_,label,x in cal if label!=c];threshold=float(max(0.,np.nextafter(max(cn),np.inf)))
            models[c]=(m,k,p,n,threshold);details[str(c)]=dict(feature=m,k=k,fit_auc=auc,cal_pos=sum(v>=threshold for v in cp),cal_pos_total=len(cp),cal_neg_accept=sum(v>=threshold for v in cn),threshold=threshold)
        def qualifies(c,s,a):
            m,k,p,n,threshold=models[c];return score(cache[int(s),a,m],p,n,k)>=threshold
        good=cross=total=0;single=ambiguous=none=0
        for s in held:
            for a in PHRASES:
                actual=BEFORE[a];admitted={c for c in classes if qualifies(c,s,a)};good+=int(actual in admitted);cross+=len(admitted-{actual});total+=len(classes)-1;single+=int(admitted=={actual});ambiguous+=int(len(admitted)>1);none+=int(not admitted)
        result[method]=dict(correct_accept=good,held=len(held)*len(PHRASES),wrong_accept=cross,cross_total=total,single_correct=single,ambiguous=ambiguous,none=none,models=details)
    return dict(seed=seed,subjects={'fit':list(map(int,gf)),'cal':list(map(int,gc)),'held':list(map(int,held))},methods=result)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--hapt',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users=load(a.hapt);rows=[]
    for seed in (48101,48111,48121,50101,50111,50121,50131,50141,50151,50161,50171,50181):
        r=run(seed,events,users);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='raw HAPT measured state only, FIT subject-LOO feature selection, separate CAL and held, not integrated',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
