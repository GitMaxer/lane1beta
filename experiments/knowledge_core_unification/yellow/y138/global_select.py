"""All fixed balanced source subsets, conservative full-vocabulary interval screen."""
import argparse,itertools,json,sys,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y137"),str(ROOT/"y53")]
from current_select import run
from bounded_utility import margins,utility
def optimize(K,S,y,C,E,G,short,old,new,quota=6):
 S=np.asarray(S,np.float64);y=np.asarray(y,dtype=np.int64);C=np.asarray(C,np.float64);E=np.asarray(E,np.float64)
 n,V=S.shape;I=np.arange(n);short=np.array(sorted(set(short)),np.int64);outside=np.setdiff1d(np.arange(V),short,assume_unique=True);ylocal=np.searchsorted(short,y)
 assert len(K)==36 and V==50257 and set(y)<=set(short)
 groups=[[i for i,k in enumerate(G)if k==g]for g in (0,1)];assert list(map(len,groups))==[9,9]
 assert isinstance(quota,int)and 1<=quota<=6
 combos=[list(itertools.combinations(g,quota))for g in groups]
 base=margins(S,y);baseU=utility(base,base,4.)
 O=S[:,outside];best_idx=outside[O.argmax(1)];best=S[I,best_idx];del O
 small={};upper={};lower={}
 for j in (*groups[0],*groups[1]):
  a,b=C[j].T
  small[j]=a[:,None]*E[j,0,short]+b[:,None]*E[j,1,short]
  emin=E[j,:,outside].min(axis=0);emax=E[j,:,outside].max(axis=0)
  upper[j]=np.where(a>=0,a*emax[0],a*emin[0])+np.where(b>=0,b*emax[1],b*emin[1])
  lower[j]=a*E[j,0,best_idx]+b*E[j,1,best_idx]
 def sums(g):
  return [(ids,sum((small[j]for j in ids)),sum((upper[j]for j in ids)),sum((lower[j]for j in ids)))for ids in g]
 A,B=map(sums,combos);bounds=[]
 cap=float(np.abs(S).max()+24*np.abs(C).max()*np.abs(E).max())
 eps=4096*np.finfo(np.float64).eps*max(1.,cap)*max(1,n)*5.
 for (a,sa,ua,la),(b,sb,ub,lb)in itertools.product(A,B):
  ids=a+b;v=S[:,short]+sa+sb;t=v[I,ylocal].copy();v[I,ylocal]=-np.inf;r=v.max(1)
  lo=utility(t-np.maximum(r,best+ua+ub),base,4.)-eps
  hi=utility(t-np.maximum(r,best+la+lb),base,4.)+eps
  assert lo<=hi;bounds.append((ids,lo,hi))
 assert len(bounds)==math.comb(9,quota)**2
 bestlo=max(v[1]for v in bounds);active=[v for v in bounds if v[2]>=bestlo];D={}
 def full(ids):
  a=S.copy()
  for j in ids:
   if j not in D:D[j]=C[j,:,0,None]*E[j,0,None,:]+C[j,:,1,None]*E[j,1,None,:]
   a+=D[j]
  m=margins(a,y);f=np.clip(base,0.,.05)
  return utility(m,base,4.),dict(utility_gain=utility(m,base,4.)-baseU,initial_positive=int((base>0).sum()),final_positive=int((m>0).sum()),floor_losses=int(np.sum((base>0)&(m<f-1e-8))),positive_crossings=int(np.sum((base>0)&(m<=0))))
 scored=[]
 for ids,lo,hi in active:
  val,metrics=full(ids);assert lo<=val<=hi,(lo,val,hi)
  scored.append((val,tuple(sorted(K[j]for j in ids)),ids,metrics))
 v,_,ids,metrics=min(scored,key=lambda q:(-q[0],q[1]));assert v>=bestlo and all(hi<v for q,lo,hi in bounds if hi<bestlo)
 oldids=tuple(K.index(k)for k in old);newids=tuple(K.index(k)for k in new)
 oldv,om=full(oldids);newv,nm=full(newids)
 if quota==6:assert v+eps>=max(oldv,newv)
 return dict(status="EXACT_SCREENED_GLOBAL_BALANCED_SOURCE_SUBSET",quota=quota,subsets=len(bounds),full_evaluated=len(active),screened=len(bounds)-len(active),epsilon=float(eps),max_screened_upper_gain=max((hi-baseU for ids,lo,hi in bounds if hi<bestlo),default=None),optimum=[K[j]for j in ids],optimum_metrics=metrics,original_plan_metrics=om,current_greedy_metrics=nm,abstention_gain=0.,overlap_original=len(set(ids)&set(oldids)),overlap_current_greedy=len(set(ids)&set(newids)),ties_within_epsilon=int(sum(abs(q[0]-v)<=eps for q in scored)),execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("proof",type=Path);p.add_argument("--receipt",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();R=[]
 result=run(a.raw,json.loads(a.proof.read_text()),a.receipt,panel_capture=lambda *z:R.append(optimize(*z)))
 assert len(R)==1;r=R[0];r.update(seed=result["seed"],raw_sha256=result["raw_sha256"])
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print(r)
if __name__=="__main__":main()
