"""A95 bounded spatial product geometry S2 × duration/intensity.
Actual WISDM measured directions and scalar path properties, same C64
payload. Independent-factor sum vs conjunction product and hybrid.
Numerical factor replacement/rotation, not physical counterfactual.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .benchmark_wisdm_gravity_transport import load,apply,PIN
from .benchmark_hapt_atlas import pairs,rawdist
from .spherical_atlas import SphericalBand,kernel_matrix,rotate_code
from .benchmark_spherical_transport_atlas import learn
def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def dots(x,p):return np.sum(x[p[0]]*x[p[1]],axis=1)
def tensor(A,B):return (A[:,:,None]*B[:,None,:]).reshape(len(A),-1)
def orient(P,ps,fy,cy,lmax):
    f,c,*_=ps
    A=kernel_matrix(np.sum(P[f[0]]*P[f[1]],1),0,lmax);C=kernel_matrix(np.sum(P[c[0]]*P[c[1]],1),0,lmax)
    _,_,w=learn(A,fy,C,cy);band=SphericalBand(0,lmax,tuple(map(float,w)))
    return band,band.encode(P)
def scalar(X,ps,fy,cy,width,seed):
    rng=np.random.default_rng(seed);f,c,*_=ps;n=width//2;dc=width%2
    W=rng.normal(size=(2,n));W[:,0]=[1.,0.];W[:,1]=[0.,1.];opts=[]
    for rate in (.25,.5,1.,2.,4.):
        phi=rate*X@W
        def k(p):
            z=np.cos(phi[p[0]]-phi[p[1]])
            return np.c_[np.ones(len(z)),z]if dc else z
        cv,reg,w=learn(k(f),fy,k(c),cy);opts.append((cv,rate,w))
    cv,rate,w=min(opts,key=lambda x:(x[0],x[1]));phi=rate*X@W
    z=np.stack((np.cos(phi),np.sin(phi)),axis=-1)*np.sqrt(w[dc:])[None,:,None];z=z.reshape(len(X),2*n)
    if dc:z=np.c_[np.full(len(X),np.sqrt(w[0])),z]
    return z,dict(cal=cv,rate=rate)
def run(seed,rec):
    rng=np.random.default_rng(seed);u=np.array([r[0]for r in rec]);dev=np.array([r[1]for r in rec]);Y=np.stack([r[4][0]for r in rec])
    P=np.stack([apply(r[5],r[3][0],-1,True)for r in rec])
    raw=np.array([[np.log(r[6].sum()),np.log(np.linalg.norm(r[5],axis=1).sum())]for r in rec])
    users=np.array(sorted(set(u)));p=rng.permutation(users);fitu,calu,heldu=p[:25],p[25:37],p[37:];out=[]
    for src,dst in (('phone','watch'),('watch','phone')):
        fit=np.flatnonzero(np.isin(u,fitu)&(dev==src));cal=np.flatnonzero(np.isin(u,calu)&(dev==src))
        h1=np.flatnonzero(np.isin(u,heldu)&(dev==src));h2=np.flatnonzero(np.isin(u,heldu)&(dev==dst))
        ps=[pairs(z,u,rng,limit=1536)for z in (fit,cal,h1,h2)];f,c,h,g=ps
        X=np.tanh(.5*(raw-raw[fit].mean(0))/np.maximum(raw[fit].std(0),1e-8))
        sg=float(np.median(rawdist(Y[f[0]],Y[f[1]])));ss=float(np.median(rawdist(X[f[0]],X[f[1]])))
        tg=lambda z:np.exp(-rawdist(Y[z[0]],Y[z[1]])/sg)
        ts=lambda z:np.exp(-rawdist(X[z[0]],X[z[1]])/ss)
        truth=[tg(z)*ts(z)for z in ps];fy,cy,hy,gy=truth
        O={l:orient(P,ps,tg(f),tg(c),l)for l in (1,2,3)}
        S={d:scalar(X,ps,ts(f),ts(c),d,seed+7+d)[0]for d in (4,7,8,16,24,48)}
        # Explicit product is a strong analytical reference with the
        # exact source scalar distance and predicted orientation.
        analytic=[np.exp(-rawdist(P[z[0]],P[z[1]])/sg)*ts(z)for z in ps]
        modes=[dict(mode='physical_product',cal=rmse(analytic[1],cy),in_device=rmse(analytic[2],hy),cross_device=rmse(analytic[3],gy))]
        tests=[]
        # Same dimensional width, distinct factorization.
        for l,d in ((3,4),(1,16),(2,7)):
            b,A=O[l];B=S[d];Z=tensor(A,B);pad=64-Z.shape[1];Z=np.pad(Z,((0,0),(0,pad)))
            for z in ps:assert np.max(abs(dots(Z,z)-dots(A,z)*dots(B,z)))<1e-12
            tests.append((f'product_{(l+1)**2}x{d}',Z,[(b,A,B,1.)],0,0))
        b,A=O[3];B=S[48];U=[A,B]
        M=[np.stack([dots(z,p)for z in U],1)for p in ps];cv,reg,w=learn(M[0],fy,M[1],cy)
        sumw=w.copy();Z=np.concatenate([np.sqrt(q)*v for q,v in zip(w,U)],1)
        tests.append(('sum16_48',Z,[(b,A,None,w[0])],16,48))
        b4,A4=O[1];S16=S[16];S8=S[8];U=[A,S16,tensor(A4,S8)]
        M=[np.stack([dots(z,p)for z in U],1)for p in ps];cv,reg,w=learn(M[0],fy,M[1],cy)
        hybridw=w.copy();Z=np.concatenate([np.sqrt(q)*v for q,v in zip(w,U)],1)
        tests.append(('hybrid16_16_32',Z,[(b,A,None,w[0]),(b4,A4,S8,w[2])],16,16))
        R=Rotation.from_rotvec([.4,-.3,.2]);rot_error=[]
        for name,Z,ops,protect_scalar,protect_orientation in tests:
            assert Z.shape[1]==64
            # Verify analytic direct rotation of orientation factor in
            # the code (no recovery of direction from the code).
            errs=[]
            for b,A,S_,w in ops:
                direct=b.encode(R.apply(P[:24]))
                if S_ is None:z=rotate_code(b,A[:24],R);errs.append(float(np.max(abs(z-direct))))
                else:
                    z=tensor(A[:24],S_[:24]).reshape(24,A.shape[1],S_.shape[1]).transpose(0,2,1)
                    z=rotate_code(b,z,R).transpose(0,2,1).reshape(24,-1)
                    errs.append(float(np.max(abs(z-tensor(direct,S_[:24])))))
            # Recompose after swapping one actual measured factor with
            # another source row; this is a numerical hybrid, not a
            # physically observed state. Check retained direct blocks.
            if name=='sum16_48':
                new_scalar=np.c_[np.sqrt(sumw[0])*A[:24],np.sqrt(sumw[1])*B[24:48]]
                new_orient=np.c_[np.sqrt(sumw[0])*A[24:48],np.sqrt(sumw[1])*B[:24]]
                assert new_scalar[:,:16].tobytes()==Z[:24,:16].tobytes()
                assert new_orient[:,16:].tobytes()==Z[:24,16:].tobytes()
            if name=='hybrid16_16_32':
                new_scalar=np.c_[np.sqrt(hybridw[0])*O[3][1][:24],np.sqrt(hybridw[1])*S16[24:48],np.sqrt(hybridw[2])*tensor(A4[:24],S8[24:48])]
                new_orient=np.c_[np.sqrt(hybridw[0])*O[3][1][24:48],np.sqrt(hybridw[1])*S16[:24],np.sqrt(hybridw[2])*tensor(A4[24:48],S8[:24])]
                assert new_scalar[:,:16].tobytes()==Z[:24,:16].tobytes()
                assert new_orient[:,16:32].tobytes()==Z[:24,16:32].tobytes()
            modes.append(dict(mode=name,cal=rmse(dots(Z,c),cy),in_device=rmse(dots(Z,h),hy),cross_device=rmse(dots(Z,g),gy),
                norm_error=float(np.max(abs(np.linalg.norm(Z,axis=1)-1))),rotation_error=max(errs),protected_orientation_on_scalar_change=protect_scalar,protected_scalar_on_orientation_change=protect_orientation))
        row=dict(seed=seed,fit_device=src,pairs=[len(z[0])for z in ps],methods=modes);out.append(row);print(row,flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    rec,miss=load(a.root);out=[]
    for seed in (14501,14502,14503):
        out.extend(run(seed,rec));Path(__file__).with_name('A95_RESULTS.json').write_text(json.dumps(dict(scope='Actual WISDM S2 physical endpoint direction plus measured continuous duration/angular dose; explicit product kernel, matched64 direct sum/tensor/hybrid, participant/device transfer, numeric rotations, no new semantic or native authority',archive=PIN,source='https://doi.org/10.24432/C5HK59',rows=out,complete=len(out)==6),indent=2,sort_keys=True)+'\n')
