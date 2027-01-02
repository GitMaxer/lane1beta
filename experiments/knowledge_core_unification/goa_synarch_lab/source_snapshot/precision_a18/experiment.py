"""Adaptive precision for compact cross-space scores under conservative
round-to-nearest normal finite floating point model. CPU NumPy only."""
import argparse,json,time
from pathlib import Path
import numpy as np

def gamma(n,u):
 if n*u>=1:raise ValueError('invalid rounding model')
 return n*u/(1-n*u)

def projected(x,U,dtype):
 p=x.astype(dtype)@U.astype(dtype)
 # Conservative gamma(2*d+4) covers input casts, product and sum.
 # exact source is supplied FP64. No TF32/reduced accumulation/overflow.
 u=np.finfo(dtype).eps/2;g=gamma(2*x.shape[-1]+4,u)
 e=g*(np.abs(x)@np.abs(U))
 return p,e

def certified(p,q,ep,eq,dtype,pairs=False):
 # shared formula, score summation roundoff + two projection error terms.
 a=np.abs(p.astype(np.float64));b=np.abs(q.astype(np.float64))
 u=np.finfo(dtype).eps/2;g=gamma(2*p.shape[-1]+4,u)
 if pairs:
  score=np.sum(p[:,None,:]*q,axis=-1,dtype=dtype)
  err=np.sum(ep[:,None,:]*(b+eq)+a[:,None,:]*eq+g*a[:,None,:]*b,axis=-1)
 else:
  score=p@q.T
  # Cheap row-uniform bound, no new O(nq*nk*r) FP64 matrix multiplication.
  bb=(b+eq).max(axis=0);ee=eq.max(axis=0);bx=b.max(axis=0)
  e=ep@bb+a@ee+g*(a@bx)
  err=e[:,None]
 return score.astype(np.float64),err*1.000001+1e-30

def select(s,e):
 lo=s-e;hi=s+e
 row=np.arange(len(s));w=lo.argmax(axis=1)
 mask=hi>=lo[row,w,None]
 ok=mask.sum(axis=1)==1
 return w,ok,mask

def read(x,y,U,V,pairs):
 t=time.perf_counter();p,ep=projected(x,U,np.float32);q,eq=projected(y,V,np.float32)
 s,e=certified(p,q,ep,eq,np.float32,pairs)
 w,ok,mask=select(s,e); base_ms=(time.perf_counter()-t)*1e3
 fast=w.copy();base_ok=ok.copy()
 # Only unresolved rows and surviving immutable candidates. No oracle in gate.
 queried=0;fallback_rows=np.flatnonzero(~ok);fallback_points=[]
 counts=mask.sum(axis=1)
 for count in np.unique(counts[fallback_rows]):
  rr=fallback_rows[counts[fallback_rows]==count]
  jj=np.where(mask[rr])[1].reshape(len(rr),count)
  yy=y[rr[:,None],jj]if pairs else y[jj]
  pp,epp=projected(x[rr],U,np.float64);qq,eqq=projected(yy,V,np.float64)
  zz,ee=certified(pp,qq,epp,eqq,np.float64,True)
  v,k,_=select(zz,ee);w[rr]=jj[np.arange(len(rr)),v];ok[rr]=k
  queried+=jj.size;fallback_points.append((rr,jj,zz,ee))
 total_ms=(time.perf_counter()-t)*1e3
 # Strong comparator: full FP64 projections, score, conservative proof gate.
 t=time.perf_counter();p64,ep64=projected(x,U,np.float64);q64,eq64=projected(y,V,np.float64)
 truth,eb=certified(p64,q64,ep64,eq64,np.float64,pairs);w64,ok64,_=select(truth,eb)
 oracle_ms=(time.perf_counter()-t)*1e3
 oracle=truth.argmax(axis=1);unique=(truth==truth.max(axis=1)[:,None]).sum(axis=1)==1
 errors=np.abs(s-truth)
 wrong=np.count_nonzero(ok&((w!=oracle)|~unique))
 violations=np.count_nonzero(errors>e)
 fviol=sum(np.count_nonzero(np.abs(zz-truth[i[:,None],ids])>ee)for i,ids,zz,ee in fallback_points)
 return dict(n=len(x),raw32_wrong=int(np.count_nonzero(unique&(s.argmax(axis=1)!=oracle))),fast_cert=int(base_ok.sum()),fast_wrong=int(np.count_nonzero(base_ok&((fast!=oracle)|~unique))),final_cert=int(ok.sum()),wrong=int(wrong),full64_cert=int(ok64.sum()),full64_wrong=int(np.count_nonzero(ok64&((w64!=oracle)|~unique))),exact_ties=int((~unique).sum()),fallback_rows=int(len(fallback_rows)),fallback_candidates=int(queried),all_candidates=int(s.size),bound_viol=int(violations),fallback_bound_viol=int(fviol),base_ms=base_ms,total_ms=total_ms,oracle_ms=oracle_ms,max_err=float(errors.max()),max_bound=float(e.max()))

def panel(seed,d,r,nq,nk):
 rng=np.random.default_rng(seed);x=rng.normal(size=(nq,d));y=rng.normal(size=(nk,d))
 U=np.linalg.qr(rng.normal(size=(d,r)),mode='reduced')[0]/np.sqrt(r);V=np.linalg.qr(rng.normal(size=(d,r)),mode='reduced')[0]
 base=rng.normal(size=(nq,d));direction=(x@U)@V.T;norm2=np.sum(direction*direction,axis=1)
 gap=np.asarray([0.,1e-8,1e-7,1e-6,1e-5,1e-4])[np.arange(nq)%6]
 y1=base+(gap/norm2)[:,None]*direction
 near=np.stack([base,y1],axis=1)
 return dict(seed=seed,d=d,r=r,nq=nq,nk=nk,natural=read(x,y,U,V,False),near=read(x,near,U,V,True))

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[1811,1817,1823]);p.add_argument('--dims',type=int,nargs='+',default=[64,256,512]);p.add_argument('--output',default='result.json');a=p.parse_args()
 res=[panel(s,d,r,nq,nk)for s in a.seeds for d in a.dims for r in [2,8] for nq,nk in [(32,128),(256,2048)]]
 Path(a.output).write_text(json.dumps(res,indent=2))
 keys=['n','raw32_wrong','fast_cert','fast_wrong','final_cert','wrong','full64_cert','full64_wrong','exact_ties','fallback_rows','fallback_candidates','all_candidates','bound_viol','fallback_bound_viol','base_ms','total_ms','oracle_ms']
 for d in a.dims:
  for nq in [32,256]:
   for k in ['natural','near']:
    v=[x[k]for x in res if x['d']==d and x['nq']==nq]
    print(d,nq,k,{key:round(sum(t[key]for t in v),5)for key in keys})
 for k in ['natural','near']:
  print('TOTAL',k,{key:round(sum(t[k][key]for t in res),5)for key in keys})
if __name__=='__main__':main()
