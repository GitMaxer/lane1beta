"""Research-only current full-vocab postwake forecast; not a learning authority."""
import numpy as np
def margins(S,y):
 a=S.copy();v=a[np.arange(len(y)),y].copy();a[np.arange(len(y)),y]=-np.inf
 return v-a.max(1)
def evaluate(W,features,targets,history,debt,*,penalty=4.,threshold=1e-6):
 """Actual current source probes from caller; historical scored local error
 and projected feature make *forecast*, not actual native future gradients.
 No held cases, execution permissions, or mutation.
 """
 keys=sorted(features);debt=tuple(debt);W=np.asarray(W)
 if W.dtype!=np.float32 or W.ndim!=2 or len(keys)!=18 or set(keys)!=set(targets)or len(debt)!=4 or len(set(debt))!=4 or not set(debt)<=set(keys)or not all(k.startswith("train-")for k in keys):raise ValueError("fixed complete actual source/debt inventory")
 X=np.stack([np.asarray(features[k],np.float64)for k in keys]);y=np.array([targets[k]for k in keys],np.int64)
 if X.shape!=(18,W.shape[0])or not np.isfinite(X).all()or not np.isfinite(W).all()or not np.all((0<=y)&(y<W.shape[1])):raise ValueError("finite actual current probe and projector")
 S=np.empty((18,W.shape[1]),np.float64)
 for lo in range(0,W.shape[1],4096):S[:,lo:lo+4096]=X@W[:,lo:lo+4096].astype(np.float64)
 current=margins(S,y);floor=np.clip(current,0.,.05);positive=current>0
 M=S.copy()
 for k in debt:
  positions=history[k]
  if len(positions)!=2:raise ValueError("actual complete original local positions")
  for z,e,g in positions:
   z=np.asarray(z,np.float64);e=np.asarray(e,np.float64)
   if z.shape!=(W.shape[0],)or e.shape!=(W.shape[1],)or not np.isfinite(z).all()or not np.isfinite(e).all()or not np.isfinite(g)or g<=0:raise ValueError("actual original local error receipt")
   M+=g*np.outer(X@z,e)
 after=margins(M,y);base=-np.logaddexp(0.,-current).sum()
 utility=float(-np.logaddexp(0.,-after).sum()-penalty*np.maximum(floor-after,0.)[positive].sum()-base)
 loss=int(np.sum((after<floor-1e-8)&positive));cross=int(np.sum((after<=0)&positive))
 status="PROPOSE_CURRENT_VALIDATION"if utility>threshold and loss==0 else "ABSTAIN_NONPOSITIVE"if utility<=threshold else "ABSTAIN_PREDICTED_FLOOR"
 return dict(status=status,utility=utility,prior_positive=int(positive.sum()),predicted_floor_losses=loss,predicted_crossings=cross,keys=keys,debt=list(debt),before=current.tolist(),after=after.tolist(),floor=floor.tolist(),threshold=threshold,execution_permitted=False)
