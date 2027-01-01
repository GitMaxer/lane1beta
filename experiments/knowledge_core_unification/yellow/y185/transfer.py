"""Research-only conservative source target transfer, no authority or live hook."""
import numpy as np
from experiments.knowledge_core_unification.yellow.y176.qualified_read.codec import upper_norm
def certify(W,wn,source,wrapper,source_score,target,limit=512):
 if not (W.ndim==2 and source.shape==wrapper.shape==(W.shape[0],)and source_score.shape==wn.shape==(W.shape[1],) and 0<=target<W.shape[1] and np.isfinite(source).all()and np.isfinite(wrapper).all()and np.isfinite(source_score).all()and 0<=limit<=2048):
  raise ValueError("bounded finite source transfer")
 w=int(source_score.argmax())
 if w!=target:return dict(source_correct=False,global_cert=False,individual_cert=False,tight_cert=False,source_margin=None,global_bound=None,individual_slack=None,tight_slack=None,refined=0,remaining=None,distance=float(np.linalg.norm(wrapper.astype(np.float64)-source.astype(np.float64))))
 a=source.astype(np.float64);b=wrapper.astype(np.float64);dist=upper_norm(a-b)
 eps=np.finfo(np.float32).eps;gamma=len(a)*eps/(1.-len(a)*eps)
 rounddot=gamma*(upper_norm(a)+upper_norm(b))
 sums=wn[w]+wn;gap=float(source_score[w])-source_score.astype(np.float64);gap[w]=np.inf
 glob=float((dist+rounddot)*(wn[w]+wn.max())+1e-8);ind=(dist+rounddot)*sums+1e-8
 weak=np.flatnonzero(gap<=ind);B=ind.copy()
 if len(weak)<=limit:
  for lo in range(0,len(weak),32):
   kk=weak[lo:lo+32];diff=W[:,w:w+1].astype(np.float64)-W[:,kk].astype(np.float64)
   norm=upper_norm(diff,axis=0)+4*np.finfo(np.float64).eps*sums[kk]
   B[kk]=np.minimum(B[kk],dist*norm+rounddot*sums[kk]+1e-8)
 return dict(source_correct=True,global_cert=bool(gap.min()>glob),individual_cert=not len(weak),tight_cert=bool(np.all(gap>B)),source_margin=float(gap.min()),global_bound=glob,individual_slack=float(np.min(gap-ind)),tight_slack=float(np.min(gap-B)),refined=len(weak)if len(weak)<=limit else 0,remaining=int((gap<=B).sum()),distance=float(dist),bound=B)
