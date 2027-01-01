"""A14 observed gyroscope path transport; not future prediction.
Physical body-frame rotation vs equal-dose reversed/summed/shuffled path.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial.transform import Rotation
from .benchmark_hapt_atlas import load,PHRASES,HAPT_SHA
from .benchmark_hapt_rotors import unit
from .local_rotors import act,to_matrix,from_matrix

DT=.02

def compose(steps):
    # Local chronological product q_i ... q_1. scipy Rotation composition
    # serves an independent matrix/Euler-compatible expression of SO(3).
    q=Rotation.identity()
    for r in Rotation.from_rotvec(steps):q=r*q
    return q

def score(x,y):
    return float(np.linalg.norm(x-y))

def run(path):
    events,users=load(path);records=[]
    for u in users:
        for a in PHRASES:
            r=events[u,a];b=r["before"];m=r["motion"];z=r["after"]
            initial=unit(b[:,:3].mean(0));target=unit(z[:,:3].mean(0))
            # Integrate motion only; consistent endpoint means from static
            # windows. No measured after signal used in the operator.
            records.append((u,a,initial,target,m[:,3:].copy(),b[:,3:].mean(0)))
    # Fit select sign/bias only. Per-event controls share same total angular
    # displacement samples, same input and same dose.
    outcomes={}
    for i,(u,a,x,y,g,bias) in enumerate(records):
        for sign in (-1,1):
            for debias in (False,True):
                d=(g-bias if debias else g)*DT*sign
                R=compose(d);q=from_matrix(R.as_matrix());p=act(q,x)
                rev=compose(d[::-1]).apply(x);summed=Rotation.from_rotvec(d.sum(0)).apply(x)
                shuffle=np.random.default_rng(9000+i).permutation(len(d));shuf=compose(d[shuffle]).apply(x)
                matrix=R.apply(x)
                angles=R.as_euler("zyx");euler=Rotation.from_euler("zyx",angles).apply(x)
                outcomes[i,sign,debias]=dict(order=score(p,y),reverse=score(rev,y),summed=score(summed,y),shuffled=score(shuf,y),
                    identity=score(x,y),parity=float(np.max(abs(p-matrix))),euler_parity=float(np.max(abs(p-euler))),
                    norm_error=float(abs(np.linalg.norm(p)-1)),angle_dose=float(np.linalg.norm(d,axis=1).sum()),ticks=len(d))
    users_arr=np.array([r[0]for r in records]);rows=[]
    for seed in range(8301,8313):
        rng=np.random.default_rng(seed);u=rng.permutation(users);fit=np.flatnonzero(np.isin(users_arr,u[:12]));held=np.flatnonzero(np.isin(users_arr,u[19:]))
        choice=min(((s,b)for s in (-1,1)for b in (False,True)),key=lambda c:np.mean([outcomes[i,*c]["order"]for i in fit]))
        z=[outcomes[i,*choice]for i in held]
        rows.append(dict(seed=seed,sign=choice[0],debias=choice[1],events=len(z),**{k:float(np.mean([r[k]for r in z]))for k in ("order","reverse","summed","shuffled","identity","parity","euler_parity","norm_error")},
            wins_vs_sum=sum(r["order"]<r["summed"]for r in z),wins_vs_reverse=sum(r["order"]<r["reverse"]for r in z),wins_vs_shuffled=sum(r["order"]<r["shuffled"]for r in z)))
    # Physical prior sign=-1 and bias from before, one assessment per
    # distinct event; no selection on those endpoint errors.
    unique=[outcomes[i,-1,True]for i in range(len(records))]
    return dict(scope="actual 50Hz observed gyroscope chronology during transitions; measured endpoints, not forecast or semantic law",
        archive_sha=HAPT_SHA,unique_events=len(records),participants=len(users),rows=rows,
        physical_prior=dict(**{k:float(np.mean([r[k]for r in unique]))for k in ("order","reverse","summed","shuffled","identity","parity","euler_parity","norm_error")},
            ticks=sum(r["ticks"]for r in unique),wins_vs_sum=sum(r["order"]<r["summed"]for r in unique),
            wins_vs_reverse=sum(r["order"]<r["reverse"]for r in unique),wins_vs_shuffled=sum(r["order"]<r["shuffled"]for r in unique)),
        held_summary={k:float(np.mean([r[k]for r in rows]))for k in ("order","reverse","summed","shuffled","identity")})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True);a=p.parse_args()
    d=run(a.hapt);Path(__file__).with_name("A14_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:d[k]for k in ("physical_prior","held_summary")},indent=2))
