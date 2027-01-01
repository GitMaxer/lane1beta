"""A53 source-grounded FPE noise and bounded manifold projection.
HAPT true observed 5D summaries; noise artificial and paired. Extra bands
encode the SAME coordinates as redundancy, not added source knowledge.
CAL residual gates geometric consistency only, not source identity.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_hapt_atlas import load,descriptor,PHRASES,HAPT_SHA
from .geometry import make_geometry
from .manifold_cleanup import ManifoldCleanup
from .benchmark_blue_hmt_roles import unit

def err(a,b):
    d=np.asarray(a)-np.asarray(b);d[...,4]=(d[...,4]+np.pi)%(2*np.pi)-np.pi
    return np.sqrt(np.mean((d/np.array([2.,2.,2.,1.,np.pi]))**2,axis=-1))
def metrics(code,truth,x,xt):
    rel=np.linalg.norm(code-truth,axis=1)/np.linalg.norm(truth,axis=1)
    return dict(relative_C=float(np.mean(rel)),coordinate_rmse=float(np.mean(err(x,xt))),p95_coordinate=float(np.quantile(err(x,xt),.95)))
def run(path):
    events,users=load(path);records=[(u,a,*descriptor(events[u,a]))for u in users for a in PHRASES]
    user=np.array([r[0]for r in records]);X=np.stack([r[2]for r in records]);rows=[]
    for seed in (11301,11302,11303):
        rng=np.random.default_rng(seed);u=rng.permutation(users);fi,ci,hi=[np.flatnonzero(np.isin(user,z))for z in (u[:12],u[12:19],u[19:])]
        for width in (64,256,512):
            g=make_geometry(seed+10000,'local',dimension=width);m=ManifoldCleanup(g);allC=g.encode(X)
            fit=allC[fi];cal=allC[ci];truth=allC[hi];xt=X[hi]
            # Independent source training for a strong flat inverse:
            # 5 continuous coordinates including orientation sin/cos.
            target=np.c_[X[:,:4],np.cos(X[:,4]),np.sin(X[:,4])]
            F=np.c_[fit,np.ones(len(fit))];C0=np.c_[cal,np.ones(len(cal))]
            opts=[]
            for l in (.001,.01,.1,1.):
                w=F.T@np.linalg.solve(F@F.T+l*np.eye(len(F)),target[fi])
                opts.append((float(np.mean((C0@w-target[ci])**2)),l,w))
            _,lam,w=min(opts,key=lambda x:x[0])
            def to_point(Y):
                p=np.c_[Y[:,:4],np.arctan2(Y[:,5],Y[:,4])]
                for k,axis in enumerate(g.axes):
                    if not axis.cyclic:p[:,k]=p[:,k].clip(axis.low,axis.high)
                return p
            for noise in (.15,.45,.9):
                rng2=np.random.default_rng(seed*1000+int(noise*100))
                # Prefix of random direction is consistent before scaling;
                # same relative noise dose across widths, not same absolute.
                def perturb(C):return C+noise*unit(rng2.normal(size=C.shape))*np.linalg.norm(C,axis=1,keepdims=True)
                q=perturb(truth);cq=perturb(cal)
                anchor=np.stack([m.anchor(x)for x in q]);torus=np.stack([m.torus(x)for x in q]);ridge=to_point(np.c_[q,np.ones(len(q))]@w)
                near=X[fi[(unit(q)@unit(fit).T).argmax(1)]]
                zz=[m.project(x,initial=y)for x,y in zip(q,near)];zx=np.stack([r.coordinates for r in zz]);zr=np.stack([r.code for r in zz])
                # Threshold calibrated on held-out participants, empirical
                # residual only; random off-manifold has same plane radii.
                cr=np.array([m.project(x,initial=y).residual for x,y in zip(cq,X[fi[(unit(cq)@unit(fit).T).argmax(1)]])])
                tau=float(np.quantile(cr,.95,method='higher'))
                phases=rng2.uniform(-np.pi,np.pi,size=(len(q),width//2));bad=np.stack((np.cos(phases),np.sin(phases)),axis=-1).reshape(len(q),width)*g.amplitude
                br=np.array([m.project(x).residual for x in bad])
                rr=np.array([r.residual for r in zz])
                scores=dict(raw=metrics(q,truth,anchor,xt),global_norm=metrics(unit(q)*np.linalg.norm(truth,axis=1,keepdims=True),truth,anchor,xt),
                    torus=metrics(torus,truth,anchor,xt),pure_anchor=metrics(g.encode(anchor),truth,anchor,xt),ridge=metrics(g.encode(ridge),truth,ridge,xt),
                    nearest_fit=metrics(g.encode(near),truth,near,xt),manifold=metrics(zr,truth,zx,xt))
                r=dict(seed=seed,width=width,noise=noise,fit=len(fi),cal=len(ci),held=len(hi),lambda_ridge=lam,metrics=scores,
                    gate=dict(cal_tau=tau,held_admitted=int((rr<=tau).sum()),random_off_manifold_admitted=int((br<=tau).sum()),random_count=len(br),converged_starts=sum(v.converged for v in zz),starts=sum(v.starts for v in zz)))
                rows.append(r);print(seed,width,noise,scores['torus'],scores['ridge'],scores['manifold'],r['gate'],flush=True)
                Path(__file__).with_name('A53_RESULTS.json').write_text(json.dumps(dict(scope='HAPT observed continuous source points, synthetic perturbation, analytical manifold projection not learned flow',source='https://doi.org/10.24432/C54G7M',archive=HAPT_SHA,rows=rows,complete=len(rows)==27),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);a=p.parse_args();run(a.hapt)
