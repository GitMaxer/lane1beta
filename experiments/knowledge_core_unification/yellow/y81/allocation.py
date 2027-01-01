"""Research-only balanced current-acquisition replay allocation.
No held labels; supplied actual historical native projected updates are forecasts.
"""
import numpy as np
def margins(S,y):
 a=S.copy();v=a[np.arange(len(y)),y].copy();a[np.arange(len(y)),y]=-np.inf
 return v-a.max(1)
def candidate_margin(B,y,C,E,tile=2048):
 n,v=B.shape;I=np.arange(n);target=B[I,y]+np.sum(C*E[:,y].T,axis=1);rival=np.full(n,-np.inf)
 for lo in range(0,v,tile):
  hi=min(v,lo+tile);A=B[:,lo:hi]+C@E[:,lo:hi]
  mask=(lo<=y)&(y<hi);A[I[mask],y[mask]-lo]=-np.inf;rival=np.maximum(rival,A.max(1))
 return target-rival
def utility(m,base,new,penalty=4.):
 old=~new;positive=old&(base>0)
 return float(-np.logaddexp(0.,-m[new]).sum()-.25*np.logaddexp(0.,-m[old]).sum()-penalty*np.maximum(np.minimum(base,.05)-m,0.)[positive].sum())
def choose(S,y,source_ids,candidate_ids,context,coeff,error,*,mode,seed=3847,cap=2):
 S=np.asarray(S,np.float64);y=np.asarray(y,dtype=int);C=np.asarray(coeff,np.float64);E=np.asarray(error,np.float64);ctx=np.asarray(context,dtype=int);K=tuple(source_ids);M=tuple(candidate_ids);n,v=S.shape
 if mode not in ("uniform","random","risk","benefit","coverage","risk_safe")or n!=len(K)or len(set(K))!=n or len(M)!=18 or len(set(M))!=18 or not set(M)<=set(K)or C.shape!=(18,n,2)or E.shape!=(18,2,v)or set(ctx)!=set(range(4))or not all(np.isfinite(a).all()for a in (S,C,E))or cap!=2:raise ValueError("fixed actual bounded four-context acquisition panel")
 ix=np.array([K.index(k)for k in M]);cc=ctx[ix];assert list(np.bincount(cc))==[0,0,9,9]
 new=ctx>=2;B=S.copy();base=margins(B,y);old=~new;u0=utility(base,base,new);count=np.zeros(18,int);chosen=[];receipts=[];rng=np.random.default_rng(seed)
 for _ in range(9):
  for c in (2,3):
   pool=[j for j in range(18)if cc[j]==c and count[j]<cap]
   if mode=="uniform":j=next(j for j in pool if count[j]==0)
   elif mode=="random":j=int(rng.choice(pool))
   elif mode=="risk":j=min(pool,key=lambda j:(margins(B,y)[ix[j]],M[j]))
   else:
    values=[]
    for j in pool:
     a=candidate_margin(B,y,C[j],E[j]);loss=int(np.sum((base>0)&old&(a<np.minimum(base,.05)-1e-8)))
     if mode=="coverage":key=(loss,-int(np.sum((a>=.05)&new)),-int(np.sum((a>0)&new)),-utility(a,base,new),M[j])
     elif mode=="risk_safe":key=(loss,float(margins(B,y)[ix[j]]),-utility(a,base,new),M[j])
     else:key=(-utility(a,base,new),M[j])
     values.append((key,j))
    j=min(values)[1]
   before=margins(B,y);B+=C[j]@E[j];after=margins(B,y);count[j]+=1;chosen.append(M[j]);receipts.append(dict(source=M[j],context=c,occurrence=int(count[j]),utility_gain=utility(after,base,new)-utility(before,base,new),current_source_margin=float(after[ix[j]]),old_positive_floor_drops=int(np.sum((base>0)&old&(after<np.minimum(base,.05)-1e-8)))))
 m=margins(B,y);return dict(mode=mode,chosen=chosen,counts=dict(zip(M,map(int,count))),receipts=receipts,before=base.tolist(),after=m.tolist(),utility_gain=utility(m,base,new)-u0,new_positive_before=int(np.sum((base>0)&new)),new_positive_after=int(np.sum((m>0)&new)),old_positive_before=int(np.sum((base>0)&old)),old_positive_after=int(np.sum((m>0)&old)),old_positive_floor_drops=int(np.sum((base>0)&old&(m<np.minimum(base,.05)-1e-8))),execution_permitted=False)
