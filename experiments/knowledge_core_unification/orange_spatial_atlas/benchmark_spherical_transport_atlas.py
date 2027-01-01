"""A93 intrinsic continuous S2 harmonic code from actual observed gyro
transport, fitted to separate measured gravity proxy. Transfer test uses
WISDM phone/watch participant splits; rotation applied directly in C.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from .benchmark_wisdm_gravity_transport import load,apply,PIN
from .benchmark_hapt_atlas import pairs,rawdist
from .spherical_atlas import SphericalBand,kernel_matrix,rotation_block,rotate_code

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def learn(A,y,C,cy,prior=False):
    n=A.shape[1];floor=1e-8
    bounds=[(.1 if prior and i==0 else floor,1.)for i in range(n)]
    opts=[]
    for reg in (0.,1e-4,1e-3,.01):
        def obj(w):
            d=A@w-y;return float(np.mean(d*d)+reg*np.sum(w*w))
        def grad(w):return 2*A.T@(A@w-y)/len(y)+2*reg*w
        init=np.full(n,1/n)
        if prior and init[0]<.1:init[0]=.1;init[1:]=.9/(n-1)
        res=minimize(obj,init,jac=grad,method='SLSQP',bounds=bounds,constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(n))],options=dict(maxiter=100,ftol=1e-12))
        if not res.success:continue
        w=np.maximum(res.x,0);w/=w.sum();opts.append((rmse(C@w,cy),reg,w))
    if not opts:raise ValueError('no valid simplex fit')
    return min(opts,key=lambda x:(x[0],x[1]))
def rotations(d):
    q=Rotation.identity()
    for r in Rotation.from_rotvec(-d):q=r*q
    return q
def run(seed,rec):
    rng=np.random.default_rng(seed);u=np.array([r[0]for r in rec]);dev=np.array([r[1]for r in rec]);Y=np.stack([r[4][0]for r in rec])
    P=np.stack([apply(r[5],r[3][0],-1,True)for r in rec]);users=np.array(sorted(set(u)));p=rng.permutation(users)
    fitu,calu,heldu=p[:25],p[25:37],p[37:];out=[]
    for src,dst in (('phone','watch'),('watch','phone')):
        fit=np.flatnonzero(np.isin(u,fitu)&(dev==src));cal=np.flatnonzero(np.isin(u,calu)&(dev==src))
        h1=np.flatnonzero(np.isin(u,heldu)&(dev==src));h2=np.flatnonzero(np.isin(u,heldu)&(dev==dst))
        f,c,h,g=[pairs(z,u,rng,limit=1536)for z in (fit,cal,h1,h2)];ps=(f,c,h,g)
        scale=float(np.median(rawdist(Y[f[0]],Y[f[1]])));target=lambda z:np.exp(-rawdist(Y[z[0]],Y[z[1]])/scale);fy,cy,hy,gy=map(target,ps)
        ds=[np.sum(P[z[0]]*P[z[1]],axis=1)for z in ps];D=[kernel_matrix(d,0,21)for d in ds]
        direct=[np.exp(-2*(1-d)/scale)for d in ds]
        opts=[(rmse(np.exp(-r*(1-ds[1])),cy),r)for r in (.125,.25,.5,1.,2.,4.,8.,16.)];cv,rate=min(opts)
        raw=dict(cal=cv,in_device=rmse(np.exp(-rate*(1-ds[2])),hy),cross_device=rmse(np.exp(-rate*(1-ds[3])),gy),rate=rate)
        base_cv,reg,w=learn(D[0][:,:8],fy,D[1][:,:8],cy)
        bands=[SphericalBand(0,7,tuple(map(float,w)))];coeff=[1.];K=[d[:,:8]@w for d in D]
        results=[dict(width=64,cal=base_cv,reg=reg,in_device=rmse(K[2],hy),cross_device=rmse(K[3],gy),weights=w.tolist())]
        for lo,hi,pad in ((8,15,0),(16,21,28)):
            mat=[np.c_[k,d[:,lo:hi+1]]for k,d in zip(K,D)]
            cv,reg,w=learn(mat[0],fy,mat[1],cy,prior=True);K=[z@w for z in mat]
            alpha=float(1-w[0]);nw=w[1:]/w[1:].sum();bands.append(SphericalBand(lo,hi,tuple(map(float,nw)),pad))
            coeff=[v*float(w[0])for v in coeff]+[alpha]
            results.append(dict(width=256 if hi==15 else 512,cal=cv,reg=reg,in_device=rmse(K[2],hy),cross_device=rmse(K[3],gy),new_weight=alpha,weights=nw.tolist(),mix=coeff[:]))
        C=[b.encode(P)for b in bands];C1=np.concatenate(C[:2],1);C2=np.concatenate(C,1)
        assert C[0].tobytes()==C1[:,:64].tobytes() and C1.tobytes()==C2[:,:256].tobytes() and C2.shape[1]==512
        # Explicit weighted dot equals Legendre metric; full band norms
        # each one, joint sqrt3 so no hidden renormalization.
        actual=sum(a*np.sum(z[h[0]]*z[h[1]],axis=1)for a,z in zip(coeff,C))
        assert np.max(abs(actual-K[2]))<1e-10
        # Actual observed gyro subsequences induce bounded rotation
        # blocks. No direction reconstruction is used to apply C.
        errs=[];comp=[];orth=[];order=[]
        for i in rng.choice(h2,6,replace=False):
            row=rec[i];d=row[5];A=rotations(d[:len(d)//2]);B=rotations(d[len(d)//2:]);start=row[3][0][None,:]
            v=bands[0].encode(start);z=rotate_code(bands[0],rotate_code(bands[0],v,A),B)
            q=bands[0].encode((B*A).apply(start));errs.append(float(np.max(abs(z-q))))
            # Degree 7 actual group matrix composition and orthogonality.
            a=rotation_block(A,7);b=rotation_block(B,7);r=rotation_block(B*A,7)
            comp.append(float(np.max(abs(a@b-r))));orth.append(float(np.max(abs(a.T@a-np.eye(len(a))))));order.append(float(np.linalg.norm(a@b-b@a)))
        # Frame co-rotation leaves pairwise spherical metric exact.
        R=Rotation.from_rotvec([.4,-.2,.7]);rot=[b.encode(R.apply(P))for b in bands]
        rot_score=sum(a*np.sum(z[h[0]]*z[h[1]],axis=1)for a,z in zip(coeff,rot));frame_err=float(np.max(abs(actual-rot_score)))
        row=dict(seed=seed,fit_device=src,pairs=[len(z[0])for z in ps],physical_direct=dict(cal=rmse(direct[1],cy),in_device=rmse(direct[2],hy),cross_device=rmse(direct[3],gy)),physical_cal_rbf=raw,results=results,prefix_count=len(rec),rotation_checks=len(errs),rotation_max_error=max(errs),composition_max_error=max(comp),orthogonality_max_error=max(orth),mean_noncommutativity=float(np.mean(order)),frame_kernel_max_error=frame_err,whole_norm512=float(np.mean(np.linalg.norm(C2,axis=1))))
        out.append(row);print(row,flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    rec,miss=load(a.root);out=[]
    for seed in (14301,14302,14303):
        out.extend(run(seed,rec));Path(__file__).with_name('A93_RESULTS.json').write_text(json.dumps(dict(scope='Actual WISDM gyro-derived physical S2 proxy, learned spherical spectral C64/256/512 (512 includes 28 pad), exact direct rotation blocks, participant-disjoint device transfer, held endpoint similarity, no full pose/semantic/native claim',archive=PIN,source='https://doi.org/10.24432/C5HK59',reference='https://arxiv.org/abs/1801.10130',records=len(rec),rows=out,complete=len(out)==6),indent=2,sort_keys=True)+'\n')
