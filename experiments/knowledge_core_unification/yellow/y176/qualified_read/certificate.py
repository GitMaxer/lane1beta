"""Research-only conservative rival-specific CPU FP32 certificate."""
import numpy as np
from .codec import upper_norm
def _bounds(base,decoded,error,z,scores,W,wn,*,limit,include_bound):
 req=lambda x:None if x else (_ for _ in ()).throw(ValueError("finite bounded CPU certificate"))
 req(base.shape==decoded.shape==z.shape==(W.shape[0],)and scores.shape==(W.shape[1],)and wn.shape==scores.shape and np.isfinite(scores).all()and np.isfinite(wn).all() and (wn>=0).all()and np.isfinite(error)and error>=0 and 0<=limit<=128)
 w=int(scores.argmax());gap=float(scores[w])-scores.astype(np.float64);gap[w]=np.inf
 eps=np.finfo(np.float32).eps;gamma=len(base)*eps/(1.-len(base)*eps)
 b0=upper_norm(base.astype(np.float64));dq=upper_norm(decoded.astype(np.float64));nz=upper_norm(z.astype(np.float64))
 radius=float((error+eps*(2*b0+2*dq+error))*(1.+2048*np.finfo(np.float64).eps))
 dot=gamma*(2*nz+radius);ss=wn[w]+wn
 global_bound=float((radius+dot)*(wn[w]+wn.max())+1e-8);individual=(radius+dot)*ss+1e-8
 weak=np.flatnonzero(gap<=individual)
 individual_min_slack=float(np.min(gap-individual))
 # The full-bound diagnostic preserves its historical array output;
 # the summary-only lease can reuse the buffer after retaining slack.
 out=individual.copy() if include_bound else individual
 if len(weak)<=limit and len(weak):
  # Difference computed from original represented FP32 columns
  # in FP64; inflate for subtraction/accumulation rounding.
  for lo in range(0,len(weak),32):
   kk=weak[lo:lo+32];diff=W[:,w:w+1].astype(np.float64)-W[:,kk].astype(np.float64)
   ub=upper_norm(diff,axis=0)+4*np.finfo(np.float64).eps*ss[kk]
   out[kk]=np.minimum(out[kk],radius*ub+dot*ss[kk]+1e-8)
 # Winner excluded from self comparison.
 result=dict(winner=w,global_cert=bool(gap.min()>global_bound),individual_cert=not len(weak),tight_cert=bool(np.all(gap>out)),global_margin=float(gap.min()),global_bound=global_bound,individual_min_slack=individual_min_slack,tight_min_slack=float(np.min(gap-out)),refined_rivals=len(weak)if len(weak)<=limit else 0,remaining_rivals=int((gap<=out).sum()))
 if include_bound:result["bound"]=out
 return result

def bounds(base,decoded,error,z,scores,W,wn,*,limit=128):
 return _bounds(base,decoded,error,z,scores,W,wn,limit=limit,include_bound=True)

def summary_bounds(base,decoded,error,z,scores,W,wn,*,limit=128):
 return _bounds(base,decoded,error,z,scores,W,wn,limit=limit,include_bound=False)
