"""Early refusal & budgeted exact nonlinear contrast. Compared to vectorized
all-unresolved evaluation and cheap hard-first vs unsorted scalar loops.
No outcome labels or oracle inform operator choice."""
import argparse,json,time
from pathlib import Path
import numpy as np
from bounds_a08 import unit,orth

def panel(seed,d,eps,L,delta,local,targets,nq,ncand,cap):
 rng=np.random.default_rng(seed); P,A,B=[orth(rng,d) for _ in range(3)]
 x0=rng.normal(size=d)*.7; f=lambda x:x@A+L*np.sin(x@B)
 k=d//2;X=P[:k];z=rng.normal(size=(nq,d))
 if local:z[:,k:]*=.025
 q=unit(z@P);F0=f(x0);h=2*np.sqrt(eps/L)
 Y=(f(x0+h*X)+eps*unit(rng.normal(size=X.shape))-F0-eps*unit(rng.normal(size=(1,d)))[0])/h
 eta=L*h/2+2*eps/h;M=1+L
 if targets=='cluster':
  base=unit(rng.normal(size=(ncand//4,d)))
  y=unit(np.repeat(base,4,axis=0)+.025*rng.normal(size=(ncand,d)))
 else:y=unit(rng.normal(size=(ncand,d)))
 truth=((f(x0+delta*q)-F0)/delta)@y.T
 a=q@X.T;c=a@Y;r=np.linalg.norm(q-a@X,axis=1);sr=eta*np.sum(abs(a),axis=1)+L*delta/2
 def radius(v):
  lower=np.maximum(0,np.linalg.norm(v@Y.T,axis=-1)-eta*np.sqrt(k))
  if np.any(lower>M+1e-9):raise ValueError('incompatible declared bound')
  return np.sqrt(np.maximum(0,M*M-np.minimum(M,lower)**2))
 t=time.perf_counter();center=c@y.T
 rad=sr[:,None]+r[:,None]*radius(y)[None,:];lo,hi=center-rad,center+rad
 w=lo.argmax(axis=1);ids=np.arange(nq)
 resolved=lo[ids,w,None]>hi;resolved[ids,w]=True
 independent=resolved.all(axis=1);base_ms=(time.perf_counter()-t)*1e3
 missing=(~resolved).sum(axis=1)
 eligible=missing<=cap
 # If there are more unresolved candidate comparisons than cap, no strategy can
 # certify those all using this fixed certificate family. Refusal is budget-only.
 def bound(i,j):
  dif=y[w[i]]-y[j];length=np.linalg.norm(dif,axis=-1)
  if dif.ndim==1:
   if length==0:return 0.,0.
   v=dif/length
  else:v=np.divide(dif,length[:,None],out=np.zeros_like(dif),where=length[:,None]>0)
  rr=sr[i]+r[i]*radius(v)
  mid=np.sum(c[i]*v,axis=-1)
  return length*(mid-rr),length*(mid+rr)
 result={}
 def rec(name,accepted,work,viol,time_ms,orders):
  result[name]=dict(n=nq,cert=int(accepted.sum()),base_cert=int(independent.sum()),wrong=int(np.count_nonzero(accepted&(w!=truth.argmax(axis=1)))),viol=int(viol),pairs=int(work),orders=int(orders),ms=time_ms,budget_refusals=int((~eligible).sum()))
 # Vectorized strongest baseline: same exact pair certificate for all eligible.
 t=time.perf_counter();i,j=np.where((~resolved)&eligible[:,None]);low,up=bound(i,j)
 ok=resolved.copy();ok[i,j]=low>0;gold=ok.all(axis=1)&eligible
 difftruth=truth[i,w[i]]-truth[i,j];viol=np.count_nonzero((difftruth<low-1e-10)|(difftruth>up+1e-10))
 rec('batch',gold,len(i),viol,(time.perf_counter()-t)*1e3+base_ms,0)
 # Scalar early abort. Only a failed lower bound, not a proof of wrong candidate.
 for order in ['id','upper']:
  t=time.perf_counter();accept=independent.copy();work=0;viol=0;orders=0
  for i in np.flatnonzero(eligible&~independent):
   j=np.flatnonzero(~resolved[i])
   if order=='upper':
    j=j[np.argsort(-hi[i,j],kind='stable')];orders+=len(j)
   allgood=True
   for jj in j:
    lb,ub=bound(i,jj);work+=1;v=truth[i,w[i]]-truth[i,jj]
    viol+=int(v<lb-1e-10 or v>ub+1e-10)
    if lb<=0:allgood=False;break
   accept[i]=allgood
  assert np.array_equal(accept,gold)
  rec(order,accept,work,viol,(time.perf_counter()-t)*1e3+base_ms,orders)
 # Wavefront: at most 4 residual comparisons per surviving query per
 # round. Unsorted packed IDs are a strong control for order overhead.
 for order in ['wave4_id','wave4_upper']:
  t=time.perf_counter();live=np.flatnonzero(eligible&~independent);accept=independent.copy();work=viol=0
  if order=='wave4_upper':
   orders=np.argsort(np.where(resolved,-np.inf,hi)*-1,axis=1,kind='stable')
   orderwork=int(nq*ncand)
  else:
   orders=np.zeros((nq,ncand),dtype=int)
   ii,jj=np.where(~resolved)
   offsets=np.cumsum(missing)-missing
   orders[ii,np.arange(len(ii))-offsets[ii]]=jj
   orderwork=len(ii)
  for step in range(0,ncand,4):
   if not len(live):break
   jj=orders[live,step:step+4];ii=np.broadcast_to(live[:,None],jj.shape)
   use=np.broadcast_to(np.arange(step,step+jj.shape[1]),jj.shape)<missing[live,None]
   i=ii[use];j=jj[use]
   lb,ub=bound(i,j);v=truth[i,w[i]]-truth[i,j]
   viol+=np.count_nonzero((v<lb-1e-10)|(v>ub+1e-10));work+=len(i)
   bad=np.unique(i[lb<=0]);survive=live[~np.isin(live,bad)]
   complete=missing[survive]<=step+4;accept[survive[complete]]=True
   live=survive[~complete]
  assert np.array_equal(accept,gold)
  rec(order,accept,work,viol,(time.perf_counter()-t)*1e3+base_ms,orderwork)
 return dict(seed=seed,d=d,eps=eps,L=L,delta=delta,local=local,targets=targets,cap=cap,result=result)

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[1733,1741,1747,1753]);p.add_argument('--dims',type=int,nargs='+',default=[16,64]);p.add_argument('--nq',type=int,default=128);p.add_argument('--ncand',type=int,default=128);p.add_argument('--out',default='result.json');a=p.parse_args()
 res=[panel(s,d,e,L,.02,l,t,a.nq,a.ncand,cap) for s in a.seeds for d in a.dims for e in [1e-4,.001,.01] for L in [.2,1.] for l in [True,False] for t in ['random','cluster'] for cap in [16,a.ncand-1]]
 Path(a.out).write_text(json.dumps(res,indent=2))
 for cap in [16,a.ncand-1]:
  for loc in [True,False]:
   v=[r['result'] for r in res if r['cap']==cap and r['local']==loc]
   print(cap,loc,{m:tuple(round(sum(x[m][key] for x in v),2) for key in ['n','base_cert','cert','wrong','pairs','orders','viol','ms','budget_refusals']) for m in v[0]})
 print('panels',len(res),'query count per policy',sum(r['result']['batch']['n'] for r in res))
if __name__=='__main__':main()
