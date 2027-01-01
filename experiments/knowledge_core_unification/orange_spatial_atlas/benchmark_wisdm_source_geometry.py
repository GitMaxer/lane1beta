"""A67 independent measured WISDM source geometry and transfer to other device.

No activity labels in geometry calibration. The target is a dissimilarity
of observed sensor waveforms and endpoint gravity proxies, not semantic
identity or true orientation. Source extension is actual local angular
increments / ordered pair bivector summaries, not decoded from C64.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_wisdm_gravity_transport import load,PIN
from .benchmark_hapt_atlas import rawdist,pairs
from .geometry import Axis,Geometry,make_geometry
from .retentive_weights import calibrate_retentive
from .weighted_spectrum import fit_band,WeightedGeometry

def observed(row):
    u,dev,a,xm,ym,d,dt=row;x,y=xm[0],ym[0]
    t=np.r_[0.,np.cumsum(dt)];omega=d/dt[:,None];dur=t[-1]
    xy=d.sum(0)[:2]
    # Explicit undefined azimuth refused rather than invented.
    if np.linalg.norm(xy)<1e-8:return None
    v=np.array([np.clip(x[2],-1,1),np.clip(y[2],-1,1),np.tanh(np.log(dur/6.4)),np.tanh(np.sqrt(np.mean(omega**2))),np.arctan2(xy[1],xy[0])])
    q=np.linspace(0,dur,32);res=np.stack([np.interp(q,t[:-1],omega[:,i])for i in range(3)],axis=1)
    raw=np.r_[x,y,np.tanh(res/2).ravel()/np.sqrt(32),v[2]]
    ext=[]
    for part in np.array_split(d,4):
        # Observed signed noncommutative second-order term; no claim that
        # this truncated Lie algebra summary reconstructs the whole path.
        prefix=np.cumsum(part,axis=0)-part
        B=np.cross(prefix,part).sum(0)
        ext.extend(part.sum(0));ext.extend(B)
    return v,np.asarray(ext),raw

def extension(seed,dim=448):
    r=np.random.default_rng(seed);axes=tuple(Axis(f'local_segment_{i//6}_{i%6}',-1.,1.)for i in range(24));rows=[]
    for _ in range(dim//64):
        for j in range(4):
            for k in range(8):
                v=np.zeros(24)
                if k<6:v[6*j+k]=np.pi/2
                else:v[6*j:6*j+6]=r.normal(0,1.3,6)
                rows.append(v)
    return Geometry(axes,np.stack(rows),base_planes=32)
def tune_rbf(A,F,C,fy,cy):
    d=rawdist(A[F[0]],A[F[1]]);s=max(float(np.median(d)),1e-12);h=rawdist(A[C[0]],A[C[1]])
    opts=[(float(np.mean((np.exp(-h/(s*k))-cy)**2)),s*k)for k in (.125,.25,.5,1.,2.,4.,8.,16.)]
    return min(opts)[1]
def eval_mode(name,Z,hids,hp,user,raw,scale,*,cosine,rbf=None):
    if cosine:
        s=Z/np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-12)
        k=np.sum(s[hp[0]]*s[hp[1]],axis=1);K=s[hids]@s[hids].T
    else:
        k=np.exp(-rawdist(Z[hp[0]],Z[hp[1]])/rbf)
        D=np.sum((Z[hids,None,:]-Z[hids][None,:,:])**2,axis=2);K=np.exp(-D/rbf)
    want=np.exp(-rawdist(raw[hp[0]],raw[hp[1]])/scale)
    a=raw[hids];d=np.sum((a[:,None,:]-a[None,:,:])**2,axis=2);same=user[hids,None]==user[hids][None,:];d[same]=np.inf;target=d.argmin(1);K[same]=-np.inf
    q=K.argmax(1);return dict(name=name,rmse=float(np.sqrt(np.mean((k-want)**2))),nearest_correct=int((q==target).sum()),queries=len(hids),point_bytes=4*Z.shape[1])
def run(root):
    data,_=load(root);rows=[];users=[];devs=[];X=[];E=[];Raw=[]
    for r in data:
        d=observed(r)
        if d is None:continue
        users.append(r[0]);devs.append(r[1]);x,e,raw=d;X.append(x);E.append(e);Raw.append(raw)
    user=np.array(users);device=np.array(devs);X=np.stack(X);E=np.stack(E);raw=np.stack(Raw)
    for seed in range(12401,12404):
        rng=np.random.default_rng(seed);p=rng.permutation(sorted(set(user)));fitids,calids,heldids=[np.flatnonzero(np.isin(user,z))for z in (p[:20],p[20:35],p[35:])]
        for dev in ('phone','watch'):
            fi=fitids[device[fitids]==dev];ci=calids[device[calids]==dev]
            F,C=[pairs(z,user,rng,limit=2048)for z in (fi,ci)]
            scale=float(np.median(rawdist(raw[F[0]],raw[F[1]])));fy=np.exp(-rawdist(raw[F[0]],raw[F[1]])/scale);cy=np.exp(-rawdist(raw[C[0]],raw[C[1]])/scale)
            # Calibrated source metric, no activity labels used.
            local=make_geometry(seed+10000,'local');dense=make_geometry(seed+10000,'dense')
            w,_=calibrate_retentive(local,X[F[0]],X[F[1]],fy,X[C[0]],X[C[1]],cy,packed=True,repaired=True)
            wd,_=calibrate_retentive(dense,X[F[0]],X[F[1]],fy,X[C[0]],X[C[1]],cy,packed=True,repaired=True)
            C64=w.encode(X);C_dense=wd.encode(X)
            flat=np.c_[X[:,:4],np.cos(X[:,4]),np.sin(X[:,4])]
            # Source-measured local segment features normalized using FIT
            # only. Scaling does not use CAL/HELD physical targets.
            escale=np.maximum(np.median(abs(E[fi]),axis=0),.02);extra=np.tanh(E/escale)
            ex=extension(seed+10001);weights=[]
            for q in range(0,len(ex.omega),32):
                om=ex.omega[q:q+32];A=np.cos((extra[F[0]]-extra[F[1]])@om.T);B=np.cos((extra[C[0]]-extra[C[1]])@om.T)
                opts=[(float(np.mean((B@np.full(32,1/32)-cy)**2)),np.full(32,1/32))]
                for l in (.001,.01,.1):
                    w0=fit_band(A,fy,l,anchor_count=0);opts.append((float(np.mean((B@w0-cy)**2)),w0))
                weights.append(min(opts,key=lambda a:a[0])[1])
            ext=WeightedGeometry(ex,np.concatenate(weights)).encode(extra)
            wide=make_geometry(seed+10000,'local',dimension=512).encode(X)
            ext256=np.c_[C64,ext[:,:192]];ext512=np.c_[C64,ext];assert np.array_equal(ext512[:,:64],C64)
            assert np.array_equal(ext512[:,:256],ext256)
            mu=raw[fi].mean(0);_,_,vv=np.linalg.svd(raw[fi]-mu,full_matrices=False);P=(raw-mu)@vv[:16].T
            flat_ext=np.c_[flat,extra]
            modes=[('flat5',flat,False),('flat_extra',flat_ext,False),('raw_pca16',P,False),
                   ('uniform_local64',local.encode(X),True),('weighted_local64',C64,True),('weighted_dense64',C_dense,True),
                   ('width_only256',np.c_[C64,wide[:,64:256]],True),('width_only512',np.c_[C64,wide[:,64:]],True),
                   ('observed_extension256',ext256,True),('observed_extension512',ext512,True)]
            for eval_dev in ('phone','watch'):
                hi=heldids[device[heldids]==eval_dev];H=pairs(hi,user,rng,limit=2048)
                for name,Z,cosine in modes:
                    rbf=None if cosine else tune_rbf(Z,F,C,fy,cy)
                    s=eval_mode(name,Z,hi,H,user,raw,scale,cosine=cosine,rbf=rbf)
                    rows.append(dict(seed=seed,fit_device=dev,held_device=eval_dev,fit=len(fi),cal=len(ci),**s))
                print(seed,dev,eval_dev,{r['name']:round(r['rmse'],4)for r in rows[-len(modes):]},flush=True)
    return dict(scope='WISDM observed paired physical path similarities, FIT/CAL phone/watch transfer holdout; observed local gyro increment+ordered bivector extension; no semantic or native claim',archive=PIN,records=len(X),refused=len(data)-len(X),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    j=run(a.root);Path(__file__).with_name('A67_RESULTS.json').write_text(json.dumps(j,indent=2,sort_keys=True)+'\n')
