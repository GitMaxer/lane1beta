"""A07: actual inertial source trajectories, participant-disjoint fitting.

The target is raw measured trajectory similarity, not names or category
identities; 5 input coordinates are predefined lossy summaries. Annotation
only selects prior pinned transition examples and is not fitted.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .geometry import make_geometry
from .weighted_spectrum import calibrate
from .retentive_weights import calibrate_retentive
from .learned_spectrum import fit,spectrum,pair_score,Metric
from hashlib import sha256
import zipfile
# Identical pinned event extraction from Orange M42, detached from native imports.
HAPT_SHA='4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09'
PHRASES={7:'sit down from standing',8:'stand up from sitting',9:'lie down from sitting',10:'sit up from lying',11:'lie down from standing',12:'stand up from lying'}
BEFORE={7:5,8:4,9:4,10:6,11:5,12:6}
OOD=('walk forward','walk upstairs','walk downstairs','jump','turn around','run fast')


def load(path):
    if sha256(path.read_bytes()).hexdigest()!=HAPT_SHA:raise ValueError('HAPT archive pin mismatch')
    events={};cache={}
    with zipfile.ZipFile(path) as z:
        a=np.loadtxt(z.open('RawData/labels.txt'),dtype=int)
        for ix,row in enumerate(a):
            exp,user,activity,start,end=map(int,row)
            if activity not in PHRASES or (user,activity) in events or ix==0:continue
            prev=a[ix-1]
            if prev[0]!=exp or prev[2]!=BEFORE[activity] or prev[4]!=start-1 or prev[4]-prev[3]+1<64:continue
            if exp not in cache:
                acc=np.loadtxt(z.open(f'RawData/acc_exp{exp:02d}_user{user:02d}.txt'));gyro=np.loadtxt(z.open(f'RawData/gyro_exp{exp:02d}_user{user:02d}.txt'))
                if acc.shape!=gyro.shape or acc.shape[1]!=3:raise ValueError('sensor pair shape')
                cache[exp]=np.concatenate((acc,gyro),axis=1)
            sig=cache[exp]
            if start<=64 or end+64>len(sig) or end<=start:continue
            before=sig[start-1-64:start-1];motion=sig[start-1:end];after=sig[end:end+64]
            if not all(np.isfinite(v).all() for v in (before,motion,after)):raise ValueError('nonfinite sensor')
            events[user,activity]=dict(source=f'exp{exp:02d}:user{user:02d}:samples{start}-{end}',before=before.copy(),motion=motion.copy(),after=after.copy())
    users=sorted({u for u,k in events if all((u,j) in events for j in PHRASES)});return events,users



def descriptor(e):
    before,motion,after=(e[k]for k in ("before","motion","after"))
    a=before[:,:3].mean(0);b=after[:,:3].mean(0)
    a/=max(np.linalg.norm(a),1e-12);b/=max(np.linalg.norm(b),1e-12)
    d=b-a
    if np.linalg.norm(d[:2])<1e-8:raise ValueError("unobserved cyclic direction")
    x=np.array([a[2],b[2],np.tanh(np.log(len(motion)/50)),np.tanh(np.sqrt(np.mean(motion[:,3:]**2))),np.arctan2(d[1],d[0])])
    # Full waveform: three 32-frame stages with same 6-channel scale as
    # prior HAPT raw projection. Do not retain/stage raw participant files.
    def resample(v):
        t=np.linspace(0,1,len(v));q=np.linspace(0,1,32)
        return np.stack([np.interp(q,t,v[:,i])/(1 if i<3 else 2) for i in range(6)],axis=1).ravel()
    return x,np.concatenate([resample(v)for v in (before,motion,after)])/np.sqrt(96)

def pairs(ids,user,rng,limit=768):
    i,j=np.triu_indices(len(ids),1);a,b=ids[i],ids[j];good=user[a]!=user[b];a,b=a[good],b[good]
    ix=rng.choice(len(a),min(limit,len(a)),replace=False);return a[ix],b[ix]

def rawdist(a,b):return np.sum((a-b)**2,axis=-1)
def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))

def run(path):
    events,users=load(path);records=[(u,a,*descriptor(events[u,a]))for u in users for a in PHRASES]
    user=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);x=np.stack([r[2]for r in records]);raw=np.stack([r[3]for r in records])
    rows=[]
    for seed in range(7701,7713):
        rng=np.random.default_rng(seed);u=rng.permutation(users);ids=[np.flatnonzero(np.isin(user,z))for z in (u[:12],u[12:19],u[19:])]
        f,c,h=[pairs(z,user,rng)for z in ids]
        scale=float(np.median(rawdist(raw[f[0]],raw[f[1]])));assert scale>0
        def obs(p):return np.exp(-rawdist(raw[p[0]],raw[p[1]])/scale)
        fy,cy,hy=map(obs,(f,c,h))
        # Raw 5D analytic metric is a strong control. Under misspecification,
        # PSD-law refusal is retained rather than hidden.
        try:
            m=fit(x[f[0]],x[f[1]],fy);accepted=rmse(m.similarity(x[c[0]],x[c[1]]),cy)<.25
        except ValueError:
            m=None;accepted=False
        if m is not None:
            rows.append(dict(seed=seed,layout="raw_fitted",mode="diagnostic",held=rmse(m.similarity(x[h[0]],x[h[1]]),hy),cal=rmse(m.similarity(x[c[0]],x[c[1]]),cy),law_accepted=accepted))
        # Fixed source feature distance baseline, scale learned FIT only.
        def xdist(a,b):
            d=a-b;d[:,4]=(d[:,4]+np.pi)%(2*np.pi)-np.pi
            return np.sum((d/np.array([1.,1.,1.,.5,np.pi]))**2,axis=1)
        s=float(np.median(xdist(x[f[0]],x[f[1]])))
        def flat(p):return np.exp(-xdist(x[p[0]],x[p[1]])/max(s,1e-12))
        rows.append(dict(seed=seed,layout="raw5",mode="fixed",held=rmse(flat(h),hy),cal=rmse(flat(c),cy),law_accepted=accepted))
        for layout in ("local","bridge","dense"):
            g=make_geometry(seed+10000,layout)
            for mode in ("uniform","weighted","guarded"):
                if mode=="uniform":
                    score=lambda p:pair_score(g,x[p[0]],x[p[1]])
                    mass=float((~g.support([.1,0,0,0,0])).mean());selected="uniform"
                elif mode=="weighted":
                    w,i=calibrate(g,x[f[0]],x[f[1]],fy,x[c[0]],x[c[1]],cy)
                    score=lambda p:w.kernel(x[p[0]],x[p[1]])
                    mass=w.protected_mass([.1,0,0,0,0]);selected=i[0][0]
                else:
                    # Only A01 band layout uses pure anchors first (5).
                    w,i=calibrate_retentive(g,x[f[0]],x[f[1]],fy,x[c[0]],x[c[1]],cy,packed=True,repaired=True)
                    score=lambda p:w.kernel(x[p[0]],x[p[1]])
                    mass=w.protected_mass([.1,0,0,0,0]);selected=i[0]["choice"]
                rows.append(dict(seed=seed,layout=layout,mode=mode,held=rmse(score(h),hy),cal=rmse(score(c),cy),protected_mass=mass,selected=selected,law_accepted=accepted))
    summary={}
    for l,m in sorted({(r["layout"],r["mode"])for r in rows}):
        z=[r for r in rows if r["layout"]==l and r["mode"]==m]
        summary[f"{l}/{m}"]=dict(count=len(z),held=float(np.mean([r["held"]for r in z])),cal=float(np.mean([r["cal"]for r in z])))
        if "protected_mass" in z[0]:summary[f"{l}/{m}"]["protected_mass"]=float(np.mean([r["protected_mass"]for r in z]))
    return dict(scope="actual HAPT raw sensors, same participants reused across split seeds; measured target, lossy 5D summary, detached",
        source="https://doi.org/10.24432/C54G7M",license="CC BY 4.0",archive_sha=HAPT_SHA,participants=len(users),events=len(records),rows=rows,summary=summary)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True);a=p.parse_args()
    d=run(a.hapt);Path(__file__).with_name("A07_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d["summary"],indent=2))
