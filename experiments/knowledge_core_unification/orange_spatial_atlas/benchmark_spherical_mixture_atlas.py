"""A96 numerical superposition of actual observed WISDM directions.
Unknown-cardinality peak cleanup on a fixed continuous sphere grid.
No true count or source targets are given to the reconstruction.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls,linear_sum_assignment
from scipy.spatial.transform import Rotation
from .benchmark_wisdm_gravity_transport import load,PIN
from .spherical_atlas import SphericalBand,fibonacci
from .spherical_rotor_generators import apply_band

LIMIT=12
def spherical(width,rate):
    L={64:7,256:15,512:21}[width];l=np.arange(L+1);w=(2*l+1)*np.exp(-l*(l+1)/(rate*rate));w/=w.sum()
    return SphericalBand(0,L,tuple(map(float,w)),28 if width==512 else 0)
def model(kind,width,rate,seed):
    if kind=='sphere':
        b=spherical(width,rate);return b.encode,b
    W=np.random.default_rng(seed).normal(size=(3,width//2))*rate
    def enc(x):
        p=x@W;return np.stack((np.cos(p),np.sin(p)),axis=-1).reshape(len(x),width)/np.sqrt(width//2)
    return enc,None
def mixtures(rec,ids,seed):
    rng=np.random.default_rng(seed);by={}
    for i in ids:by.setdefault(rec[i][0],[]).append(i)
    users=sorted(by);out=[]
    for load in (2,4,8):
        for j in range(24):
            u=rng.choice(users,load,replace=False);ix=[int(rng.choice(by[a]))for a in u]
            pts=np.stack([rec[i][4][0]for i in ix]);amp=np.array([rec[i][4][2]/9.81 for i in ix])
            dot=pts@pts.T;dot[np.diag_indices(load)]=-1
            near=float(np.degrees(np.arccos(np.clip(dot.max(),-1,1))))
            out.append((pts,amp,near,ix))
    return out
def trace(G,grid,q,minthr,peel):
    selected=[];out=[];res=q.copy();dots0=G@q
    for _ in range(LIMIT):
        score=G@res if peel else dots0.copy()
        if selected:
            # fixed 5° candidate exclusion only; no target locations.
            score[np.max(grid@grid[selected].T,axis=1)>np.cos(np.radians(5.))]=-np.inf
        a=int(score.argmax());v=float(score[a])
        if v<minthr:break
        selected.append(a);out.append((a,v))
        if peel:
            A=G[selected].T;w,_=nnls(A,q,maxiter=LIMIT*12);res=q-A@w
    return out
def evaluate(target,t,grid,thr):
    ix=[]
    for a,v in t:
        if v<thr:break
        ix.append(a)
    if not ix:return (0,0,len(target),0)
    d=np.degrees(np.arccos(np.clip(target@grid[ix].T,-1,1)));i,j=linear_sum_assignment(d)
    tp=int(np.sum(d[i,j]<=8.))
    return tp,len(ix)-tp,len(target)-tp,int(tp==len(ix)==len(target))
def stats(rows,grid,t):
    count=np.array([evaluate(x,trace_,grid,t)for x,trace_,near in rows])
    tp,fp,fn,exact=map(int,count.sum(0));return dict(tp=tp,fp=fp,fn=fn,exact=exact,n=len(rows),f1=2*tp/max(2*tp+fp+fn,1))
def rows_for(enc,G,grid,mixtures_,peel,noise,seed):
    rng=np.random.default_rng(seed);out=[]
    for x,w,near,ix in mixtures_:
        q=w@enc(x);n=rng.normal(size=len(q));q=q+n*(noise*np.linalg.norm(q)/np.linalg.norm(n))
        out.append((x,trace(G,grid,q,.2,peel),near))
    return out
def run(seed,rec):
    rng=np.random.default_rng(seed);u=np.array([r[0]for r in rec]);p=rng.permutation(np.array(sorted(set(u))))
    cal=np.flatnonzero(np.isin(u,p[:25]));held=np.flatnonzero(np.isin(u,p[25:]));C=mixtures(rec,cal,seed+1);H=mixtures(rec,held,seed+2)
    grid=fibonacci(4096);out=[]
    for width in (64,256,512):
        for kind in ('sphere','fpe'):
            opts=[]
            for rate in ((3.,6.,12.)if kind=='sphere'else(2.,4.,8.)):
                enc,b=model(kind,width,rate,seed+9);G=enc(grid)
                for peel in (False,True):
                    calrows=[rows_for(enc,G,grid,C,peel,n,seed+10)for n in (0.,.25)]
                    for t in (.25,.4,.55,.7,.85,1.):
                        vals=[stats(q,grid,t)for q in calrows];utility=np.mean([v['f1']for v in vals])
                        opts.append((utility,rate,peel,t))
            utility,rate,peel,t=max(opts,key=lambda x:(x[0],x[3],-x[1]));enc,b=model(kind,width,rate,seed+9);G=enc(grid)
            results=[]
            for n in (0.,.25,.5):
                rr=rows_for(enc,G,grid,H,peel,n,seed+11)
                r=stats(rr,grid,t);r['noise']=n;r['near_lt_12']=stats([q for q in rr if q[2]<12],grid,t)if any(q[2]<12 for q in rr)else None
                r['far_ge_12']=stats([q for q in rr if q[2]>=12],grid,t)if any(q[2]>=12 for q in rr)else None
                results.append(r)
            rot_errors=[]
            if b is not None:
                for x,w,near,ix in H[:12]:
                    R=Rotation.identity()
                    for r in Rotation.from_rotvec(-rec[ix[0]][5]):R=r*R
                    q=w@enc(x);z,_=apply_band(b,q,R.as_rotvec())
                    expected=w@enc(R.apply(x));rot_errors.append(float(np.max(abs(z-expected))))
            row=dict(width=width,mode=kind,rate=rate,peel=peel,threshold=t,cal_f1=float(utility),held=results,
                rotation_checks=len(rot_errors),rotation_max_error=max(rot_errors)if rot_errors else None)
            out.append(row);print(seed,row,flush=True)
    return dict(seed=seed,cal=len(C),held=len(H),results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    rec,miss=load(a.root);out=[]
    for seed in (14601,14602,14603):
        out.append(run(seed,rec));Path(__file__).with_name('A96_RESULTS.json').write_text(json.dumps(dict(scope='Numerical mixture of actual WISDM observed gravity directions (distinct source participants), unknown-k sphere grid cleanup, matched C width, calibrated threshold+bandwidth, direct linear spherical rotor superposition, not actual simultaneous sensor scene or source truth',archive=PIN,source='https://doi.org/10.24432/C5HK59',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
