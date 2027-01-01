"""AGN-2 opt-in fused pair of exact AGN-1 balanced/flat contact proposals.
Common validation, energy gate and one disjoint offset bincount. Mathematical
work per arm unchanged; measured latency only. No native/default modification.
"""
import numpy as np
try:
 from experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.contact_transport import ContactProjector,ContactFrame,BRANCHES,WIDTH,_frozen
except ModuleNotFoundError:
 from blue_contact_native.upstream.contact_transport import ContactProjector,ContactFrame,BRANCHES,WIDTH,_frozen

def project_pair(p,lanes,*,active=None,energy=None,budget=WIDTH,min_energy=.1):
 if not isinstance(p,ContactProjector):raise ValueError('exact AGN projector required')
 values=np.asarray(lanes)
 if values.dtype.kind not in 'fiu' or values.shape!=(BRANCHES,WIDTH) or not np.isfinite(values).all():raise ValueError('finite real [7,64] logical lanes')
 x=np.asarray(values,np.float64)
 if not np.isfinite(x).all() or np.max(np.abs(x))>np.finfo(np.float32).max:raise ValueError('finite [7,64] logical lanes')
 if type(budget) is not int or not 0<=budget<=WIDTH:raise ValueError('contact budget')
 if active is None:active=np.ones(BRANCHES,bool)
 active=np.asarray(active)
 if active.shape!=(BRANCHES,) or not np.all((active==0)|(active==1)):raise ValueError('binary lane mask')
 if energy is None:energy=np.ones(BRANCHES,np.float64)
 e=np.asarray(energy,np.float64)
 if e.shape!=(BRANCHES,) or not np.isfinite(e).all() or np.any((e<0)|(e>1)):raise ValueError('normalized branch energy values')
 if not np.isfinite(min_energy) or not 0<=min_energy<=1:raise ValueError('energy threshold')
 allowed=active.astype(bool)&(e>=min_energy)&(e>0);raw=x[allowed];src=float(np.sum(raw*raw))
 if not np.isfinite(src):raise ValueError('unrepresentable input norm')
 outs=np.zeros((2,BRANCHES,WIDTH),np.float64);work=[0,0]
 if len(raw):
  pooled=raw.mean(axis=0);work[1]+=WIDTH*len(raw)
  v=np.stack([np.where(allowed[:,None],x,0.),np.where(allowed[:,None],pooled[None,:],0.)]);vf=v.reshape(2,-1);ids0=p._physical_bins.ravel();weights=p._weights.ravel()
  # One offset-bincount: each arm has disjoint bins, live traversal preserves
  # the exact per-bin accumulation order used by its independent reference.
  live=np.flatnonzero(vf);arm=live//(BRANCHES*WIDTH);idx=live%(BRANCHES*WIDTH);ids=ids0[idx].astype(np.int64)+WIDTH*arm
  z=np.bincount(ids,weights=vf.ravel()[live]*weights[idx],minlength=2*WIDTH).reshape(2,WIDTH)
  outs=p.mask[None,:,:]*z[:,None,:]*e[None,:,None];owned=int(np.count_nonzero(p.mask[allowed]));counts=np.bincount(arm,minlength=2)
  for i in range(2):work[i]+=int(counts[i])+owned
 frames=[]
 for i,mode in enumerate(('balanced','flat')):
  out=outs[i];pre=float(np.sum(out*out));flat=out.sum(axis=0);candidates=np.flatnonzero(flat)
  if len(candidates)>budget:
   maximum=np.argmax(np.abs(out),axis=1);maxima=maximum[out[np.arange(BRANCHES),maximum]!=0]
   def order(ids):return ids[np.lexsort((ids,-np.abs(flat[ids])))]
   keep=np.zeros(WIDTH,bool);first=order(maxima)[:budget];keep[first]=True
   if len(first)<budget:keep[order(candidates[~keep[candidates]])[:budget-len(first)]]=True
   out[:,~keep]=0.;flat=out.sum(axis=0)
  if np.max(np.abs(out))>np.finfo(np.float32).max:raise ValueError('physical output exceeds FP32 range')
  out=_frozen(out);flat=_frozen(out.sum(axis=0));counts=tuple(map(int,np.count_nonzero(out,axis=1)));v64=out.astype(np.float64)
  frames.append(ContactFrame(flat,out,tuple(map(bool,allowed)),tuple(map(float,e)),mode,sum(counts),counts,work[i],src,pre,float(np.sum(v64*v64))))
 return tuple(frames)

def same_frame(x,y):
 return all(np.array_equal(getattr(x,k),getattr(y,k)) and getattr(x,k).tobytes()==getattr(y,k).tobytes() for k in ('values','branch_values')) and all(getattr(x,k)==getattr(y,k) for k in ('active','energy','mode','contact_count','per_branch_count','multiply_adds','source_squared_norm','pre_budget_squared_norm','delivered_squared_norm'))
