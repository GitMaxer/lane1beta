import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
"""Cross-zone interaction priors: actual non-additive term vs additive score.
Synthetic inputs and outcomes; fit/cal/held independent. No HKB authority."""
import argparse,json,time
from pathlib import Path
import numpy as np

def ridge(X,y,lam=.05):
    # primal ridge, with sample scaling chosen per model identically
    return np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@y)

def design(x,y):return np.c_[x,y]

def sketch(x,y,hx,hy,sx,sy,width):
    a=np.zeros((len(x),width));b=np.zeros_like(a)
    for i,(h,s) in enumerate(zip(hx,sx)):a[:,h]+=s*x[:,i]
    for i,(h,s) in enumerate(zip(hy,sy)):b[:,h]+=s*y[:,i]
    return np.fft.irfft(np.fft.rfft(a,axis=1)*np.fft.rfft(b,axis=1),n=width,axis=1)

def random_features(x,y,W,phase):
    return np.cos(np.c_[x,y]@W+phase)*np.sqrt(2/W.shape[1])

def generator(rng,n,d,kind,w,B):
    x=rng.normal(size=(n,d)); y=rng.normal(size=(n,d))
    val=np.c_[x,y]@w
    if kind!='additive':val=val+np.sum((x@B)*y,axis=1)
    return x,y,val+rng.normal(scale=.05,size=n)

def rank_panel(rng,d,nq,ncand,kind,w,B):
    x=np.repeat(rng.normal(size=(nq,d)),ncand,axis=0);y=rng.normal(size=(nq*ncand,d))
    val=np.c_[x,y]@w
    if kind!='additive':val+=np.sum((x@B)*y,axis=1)
    return x,y,val

def metrics(yhat,truth,nq,ncand):
    p=yhat.reshape(nq,ncand);t=truth.reshape(nq,ncand)
    idx=p.argmax(axis=1); opt=t.argmax(axis=1)
    return dict(mse=float(np.mean((yhat-truth)**2)),top1=int((idx==opt).sum()),nq=nq,regret=float(np.mean(t.max(axis=1)-t[np.arange(nq),idx])))


"""Matrix-free-in-d² bilinear fit via randomized moments and alternating ridge.
Synthetic operator ranking only; factorized fit creates n*(2d+dr), not n*d²."""
import argparse,json,time
from pathlib import Path
import numpy as np


def orth(A):
    return np.linalg.qr(A,mode='reduced')[0]

def moment_init(x,y,res,r,rng):
    # randomized range of X^T diag(res) Y, never build d*d.
    O=orth(rng.normal(size=(y.shape[1],min(y.shape[1],2*r+2))))
    Q=orth(x.T@(res[:,None]*(y@O)))
    small=(x@Q).T@(res[:,None]*y)
    _,_,V=np.linalg.svd(small,full_matrices=False)
    return V[:r].T

def fit_als(x,y,t,r,cycles,seed,init):
    d=x.shape[1];rng=np.random.default_rng(seed)
    W=design(x,y)
    base=ridge(W,t)
    if init=='moments':V=moment_init(x,y,t-W@base,r,rng)
    elif init=='random':V=orth(rng.normal(size=(d,r)))
    else:raise ValueError(init)
    history=[]
    for _ in range(cycles):
        F=np.c_[W,(x[:,:,None]*(y@V)[:,None,:]).reshape(len(x),-1)]
        b=ridge(F,t)
        U=b[2*d:].reshape(d,r);U=orth(U)
        F=np.c_[W,(y[:,:,None]*(x@U)[:,None,:]).reshape(len(x),-1)]
        b=ridge(F,t)
        V=b[2*d:].reshape(d,r)
        V,R=np.linalg.qr(V,mode='reduced')
        U=U@R.T
        w=b[:2*d]
        err=np.mean((W@w+np.sum((x@U)*(y@V),axis=1)-t)**2)
        history.append(float(err))
    return w,U,V,history

def predict(p,x,y):
    w,U,V,_=p
    return design(x,y)@w+np.sum((x@U)*(y@V),axis=1)

def panel(seed,d,kind,nfit,nq,ncand,cycles,full):
    rng=np.random.default_rng(seed)
    w=rng.normal(size=2*d);w*=.3/np.linalg.norm(w)
    U=orth(rng.normal(size=(d,2)));V=orth(rng.normal(size=(d,2)))
    if kind=='lowrank':B=(U*np.array([.8,.6]))@V.T
    elif kind=='additive':B=np.zeros((d,d))
    elif kind=='dense':B=orth(rng.normal(size=(d,d)))/np.sqrt(d)
    else:raise ValueError(kind)
    x,y,f=generator(rng,nfit,d,kind,w,B)
    xx,yy,z=rank_panel(rng,d,nq,ncand,kind,w,B)
    # freeze no tuning: exact number of solve cycles; timings include preparation and fit.
    result={}
    t=time.perf_counter();beta=ridge(design(x,y),f)
    result['linear']=dict(fit_ms=(time.perf_counter()-t)*1e3,workspace_ncols=2*d,history=[],**metrics(design(xx,yy)@beta,z,nq,ncand))
    width=4*d;hx=rng.integers(width,size=d);hy=rng.integers(width,size=d);sx=rng.choice([-1,1],size=d);sy=rng.choice([-1,1],size=d)
    t=time.perf_counter();beta=ridge(np.c_[design(x,y),sketch(x,y,hx,hy,sx,sy,width)],f)
    result['sketch']=dict(fit_ms=(time.perf_counter()-t)*1e3,workspace_ncols=6*d,history=[],**metrics(np.c_[design(xx,yy),sketch(xx,yy,hx,hy,sx,sy,width)]@beta,z,nq,ncand))
    for init in ['random','moments']:
        for c in [1,cycles]:
            t=time.perf_counter()
            p=fit_als(x,y,f,2,c,seed+125,init)
            fit=(time.perf_counter()-t)*1e3
            result[init+str(c)]=dict(fit_ms=fit,workspace_ncols=4*d,history=p[3],**metrics(predict(p,xx,yy),z,nq,ncand))
    if full:
        t=time.perf_counter()
        F=np.c_[design(x,y),np.einsum('ni,nj->nij',x,y).reshape(len(x),-1)]
        b=ridge(F,f)
        Lu,_,Rv=np.linalg.svd(b[2*d:].reshape(d,d),full_matrices=False)
        L=Lu[:,:2];R=Rv[:2].T
        beta=ridge(np.c_[design(x,y),(x@L)*(y@R)],f)
        qt=(time.perf_counter()-t)*1e3
        result['full_then_rank2']=dict(fit_ms=qt,workspace_ncols=d*d+2*d,history=[],**metrics(np.c_[design(xx,yy),(xx@L)*(yy@R)]@beta,z,nq,ncand))
        result['full']=dict(fit_ms=qt,workspace_ncols=d*d+2*d,history=[],**metrics(np.c_[design(xx,yy),np.einsum('ni,nj->nij',xx,yy).reshape(len(xx),-1)]@b,z,nq,ncand))
    return dict(seed=seed,d=d,kind=kind,nfit=nfit,cycles=cycles,result=result)

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[1201,1207,1213,1217]);p.add_argument('--dims',type=int,nargs='+',default=[16,32,64]);p.add_argument('--kinds',nargs='+',default=['additive','lowrank','dense']);p.add_argument('--nfit',type=int,default=2048);p.add_argument('--nq',type=int,default=64);p.add_argument('--ncand',type=int,default=16);p.add_argument('--cycles',type=int,default=6);p.add_argument('--full-max',type=int,default=32);p.add_argument('--output',default='result.json');a=p.parse_args()
 res=[panel(s,d,k,a.nfit,a.nq,a.ncand,a.cycles,d<=a.full_max) for s in a.seeds for d in a.dims for k in a.kinds]
 Path(a.output).write_text(json.dumps(res,indent=2))
 for k in a.kinds:
  for d in a.dims:
   v=[r for r in res if r['kind']==k and r['d']==d]
   print(k,d,{m:tuple(round(sum(r['result'][m][key] for r in v)/(len(v) if key=='mse' else 1),4) for key in ['nq','top1','mse','fit_ms']) for m in v[0]['result']})
if __name__=='__main__':
    import sys, hashlib
    print("SOURCE_SHA256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    sys.argv=[sys.argv[0],"--seeds",*map(str,range(2110,2116)),"--dims","64","128","--nfit","2048","--full-max","0","--output","/kaggle/working/result.json"]
    main()
