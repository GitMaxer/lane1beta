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

def panel(seed,d,kind,nfit,ncal,nq,ncand):
    rng=np.random.default_rng(seed)
    w=rng.normal(size=2*d);w*=.3/np.linalg.norm(w)
    U,_=np.linalg.qr(rng.normal(size=(d,d))); V,_=np.linalg.qr(rng.normal(size=(d,d)))
    s=np.zeros(d)
    if kind=='lowrank':s[:2]=[.8,.6]
    elif kind=='dense':s[:]=1/np.sqrt(d)
    B=(U*s)@V.T
    x,y,f=generator(rng,nfit,d,kind,w,B)
    cx,cy,c=generator(rng,ncal,d,kind,w,B)
    xx,yy,z=rank_panel(rng,d,nq,ncand,kind,w,B)
    # shift orientation of one chart; same marginal input distributions, no signal to selector
    Bshift=B@np.roll(np.eye(d),1,axis=0)
    zshift=np.c_[xx,yy]@w + np.sum((xx@Bshift)*yy,axis=1)
    width=4*d
    hx=rng.integers(width,size=d);hy=rng.integers(width,size=d);sx=rng.choice([-1,1],size=d);sy=rng.choice([-1,1],size=d)
    W=rng.normal(scale=1/np.sqrt(2*d),size=(2*d,width));phase=rng.uniform(0,2*np.pi,size=width)
    fs={
      'linear':lambda a,b: design(a,b),
      'sketch':lambda a,b: np.c_[design(a,b),sketch(a,b,hx,hy,sx,sy,width)],
      'rff':lambda a,b: np.c_[design(a,b),random_features(a,b,W,phase)],
      'full':lambda a,b: np.c_[design(a,b),np.einsum('ni,nj->nij',a,b).reshape(len(a),-1)]
    }
    cal={}; out={}; stored={}; fit_ms={}; pred={}
    for name,F in fs.items():
        t=time.perf_counter();beta=ridge(F(x,y),f);fit_ms[name]=(time.perf_counter()-t)*1e3
        cal[name]=float(np.mean((F(cx,cy)@beta-c)**2))
        pred[name]=F(xx,yy)@beta
        # Random parameters stored explicitly (not generated on each query), separate count
        stored[name]=dict(float_coeffs=len(beta),float_feature_params=(W.size+len(phase)) if name=='rff' else 0,int_feature_params=4*d if name=='sketch' else 0)
        if name=='full':full=beta
    # Fit unconstrained full bilinear once, retain only rank-r factors; fixed FIT singular directions.
    M=full[2*d:].reshape(d,d); lu,ls,lv=np.linalg.svd(M,full_matrices=False)
    for r in [1,2,4]:
        name=f'lowrank{r}'
        L=lu[:,:r];R=lv[:r].T
        F=lambda a,b:np.c_[design(a,b),(a@L)*(b@R)]
        t=time.perf_counter(); beta=ridge(F(x,y),f);fit_ms[name]=fit_ms['full']+(time.perf_counter()-t)*1e3
        cal[name]=float(np.mean((F(cx,cy)@beta-c)**2))
        pred[name]=F(xx,yy)@beta
        stored[name]=dict(float_coeffs=len(beta),float_feature_params=2*d*r,int_feature_params=0)
    # budget approximately 6d learned coefficients+geometry storage, exclude RFF dense W or full map
    admissible=['linear','sketch','lowrank1','lowrank2']
    best=min(admissible,key=cal.get)
    for name,p in pred.items():
        out[name]={'held':metrics(p,z,nq,ncand),'shift':metrics(p,zshift,nq,ncand)}
    out['CAL_choice']=out[best]
    return dict(seed=seed,d=d,kind=kind,chosen=best,cal=cal,fit_ms=fit_ms,stored=stored,result=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[701,709,719,727]);p.add_argument('--dims',type=int,nargs='+',default=[8,16,32]);p.add_argument('--nfit',type=int,default=2048);p.add_argument('--ncal',type=int,default=256);p.add_argument('--nq',type=int,default=64);p.add_argument('--ncand',type=int,default=16);p.add_argument('--output',default='result.json');a=p.parse_args()
 res=[panel(s,d,k,a.nfit,a.ncal,a.nq,a.ncand) for s in a.seeds for d in a.dims for k in ['additive','lowrank','dense']]
 Path(a.output).write_text(json.dumps(res,indent=2))
 for k in ['additive','lowrank','dense']:
  vv=[r for r in res if r['kind']==k]
  print(k,'choices',[r['chosen'] for r in vv])
  for m in vv[0]['result']:
   print(m,{split:{key:round(sum(r['result'][m][split][key] for r in vv)/(len(vv) if key in ['mse','regret'] else 1),4) for key in ['mse','top1','nq','regret']} for split in ['held','shift']})
if __name__=='__main__':main()
