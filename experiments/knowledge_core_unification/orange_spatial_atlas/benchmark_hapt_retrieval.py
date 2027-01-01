"""A08: physical nearest-neighbour retrieval, no held admission tuning."""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_atlas import load,descriptor,PHRASES,HAPT_SHA,pairs,rawdist
from .geometry import make_geometry
from .weighted_spectrum import calibrate
from .retentive_weights import calibrate_retentive
from .learned_spectrum import fit

def panel(ids,user,x,raw,score):
    i,j=np.meshgrid(ids,ids,indexing="ij")
    dist=rawdist(raw[i],raw[j]);same=user[i]==user[j]
    dist[same]=np.inf;oracle=dist.argmin(1)
    s=score(x[i.ravel()],x[j.ravel()]).reshape(i.shape);s[same]=-np.inf
    order=np.argsort(-s,axis=1,kind="stable");best=order[:,0];gap=s[np.arange(len(i)),best]-s[np.arange(len(i)),order[:,1]]
    ok=best==oracle;top=np.any(order[:,:5]==oracle[:,None],axis=1)
    regret=dist[np.arange(len(i)),best]-dist[np.arange(len(i)),oracle]
    return ok,top,gap,regret

def gate(cal):
    ok,_,gap,_=cal
    # Fixed grid, at least 8 CAL candidates and >=60% correct. This is
    # empirical selectivity not a confidence guarantee; decline if no fit.
    opts=[]
    for t in (0.,.002,.005,.01,.02,.05,.1,.2):
        take=gap>=t;n=take.sum()
        if n>=8 and ok[take].mean()>=.6:opts.append((n,t))
    return max(opts,key=lambda z:(z[0],z[1]))[1] if opts else None

def run(path):
    events,users=load(path);records=[(u,a,*descriptor(events[u,a]))for u in users for a in PHRASES]
    user=np.array([r[0]for r in records]);x=np.stack([r[2]for r in records]);raw=np.stack([r[3]for r in records]);rows=[]
    for seed in range(7801,7813):
        rng=np.random.default_rng(seed);u=rng.permutation(users)
        ids=[np.flatnonzero(np.isin(user,z))for z in (u[:12],u[12:19],u[19:])]
        f,c=[pairs(z,user,rng)for z in ids[:2]]
        scale=float(np.median(rawdist(raw[f[0]],raw[f[1]])))
        def obs(p):return np.exp(-rawdist(raw[p[0]],raw[p[1]])/scale)
        fy,cy=map(obs,(f,c))
        def xdist(a,b):
            d=a-b;d[:,4]=(d[:,4]+np.pi)%(2*np.pi)-np.pi
            return np.sum((d/np.array([1.,1.,1.,.5,np.pi]))**2,axis=1)
        s=float(np.median(xdist(x[f[0]],x[f[1]])))
        models={"raw5":lambda a,b:np.exp(-xdist(a,b)/max(s,1e-12))}
        try:
            m=fit(x[f[0]],x[f[1]],fy)
            if np.sqrt(np.mean((m.similarity(x[c[0]],x[c[1]])-cy)**2))<.25:models["raw_fitted"]=m.similarity
        except ValueError:pass
        for layout in ("local","bridge","dense"):
            g=make_geometry(seed+10000,layout)
            models[layout+"/uniform"]=lambda a,b,g=g:g.similarity(g.encode(a),g.encode(b))
            w,_=calibrate(g,x[f[0]],x[f[1]],fy,x[c[0]],x[c[1]],cy)
            models[layout+"/weighted"]=w.kernel
            z,_=calibrate_retentive(g,x[f[0]],x[f[1]],fy,x[c[0]],x[c[1]],cy,packed=True,repaired=True)
            models[layout+"/guarded"]=z.kernel
        for name,score in models.items():
            cal=panel(ids[1],user,x,raw,score);held=panel(ids[2],user,x,raw,score);t=gate(cal)
            ok,top,gap,regret=held;take=gap>=t if t is not None else np.zeros(len(ok),bool)
            rows.append(dict(seed=seed,name=name,count=len(ok),top1=int(ok.sum()),top5=int(top.sum()),mean_regret=float(regret.mean()),
                gate=t,issued=int(take.sum()),correct=int(ok[take].sum()),wrong=int((~ok[take]).sum())))
    summary={}
    for name in sorted({r["name"]for r in rows}):
        z=[r for r in rows if r["name"]==name];n=sum(r["count"]for r in z);issued=sum(r["issued"]for r in z)
        summary[name]=dict(count=n,top1=sum(r["top1"]for r in z)/n,top5=sum(r["top5"]for r in z)/n,
            regret=float(np.mean([r["mean_regret"]for r in z])),issued=issued,correct=sum(r["correct"]for r in z),wrong=sum(r["wrong"]for r in z),cal_admitted=sum(r["gate"]is not None for r in z))
    return dict(scope="HAPT physical retrieval; repeated participant splits, candidate ranking not source authorization",archive_sha=HAPT_SHA,rows=rows,summary=summary)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True);a=p.parse_args()
    d=run(a.hapt);Path(__file__).with_name("A08_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d["summary"],indent=2))
