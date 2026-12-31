"""Optional disposable native writer qualification: never mutates supplied W.

No live owner hook, no execution permission. Source/current-owner authorization
must already be independently checked by the caller; this is arithmetic and
exact-current-score validation only. Stage result is not a commit token.
"""
import hashlib,inspect
import numpy as np
import torch
from interval_credit import direction_set,require,TOL
from ziwago.cortex.spiking_language import _update_projector
from ziwago.organism.trainer_handoff import runtime_source_sha256,data_sha256
RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
WRITER='c808faff504e2fde6a7dbb30c2d0214d456245e8c389410fd3c94b8822745a1f'
WEIGHT_CAP=26_000_000

def score(W,X):
 # Preserve original native per-read GEMV order, not batch-GEMM substitution.
 return np.stack([(torch.from_numpy(x)@W).detach().numpy().copy()for x in X])

def stage_native(W,X,expected_scores,labels,anchor,x,e,gain,history,mode='slab_null_compensated'):
 require(runtime_source_sha256()==RUNTIME and hashlib.sha256(inspect.getsource(_update_projector).encode()).hexdigest()==WRITER,'exact native runtime/writer')
 require(mode in ('slab_closest','slab_null_compensated'),'explicit qualified detached policy')
 require(type(W)is torch.Tensor and W.device.type=='cpu' and W.dtype==torch.float32 and W.ndim==2 and W.is_contiguous() and not W.requires_grad and W.numel()<=WEIGHT_CAP and W.shape==(len(x),len(e)),'bounded disposable native W')
 # Bound finite checks in tiles before allocating the candidate clone.
 for a in W.split(64,dim=0):require(bool(torch.isfinite(a).all()) and float(a.abs().max())<=32.,'finite bounded native W values')
 dirs,receipt=direction_set(X,expected_scores,labels,anchor,x,e,gain,history);version=W._version;before=data_sha256(W)
 actual=score(W,X);require(np.array_equal(actual,expected_scores),'stale or inexact current native read scores')
 y=dirs[mode];candidate=W.clone()
 with torch.no_grad():raw,applied=_update_projector(candidate,torch.from_numpy(y),torch.from_numpy(e),gain,optimizer='sgd',weight_decay=0.)
 post=score(candidate,X);margins=[]
 for row,t in zip(post[receipt['positive']],labels[receipt['positive']]):
  v=row.astype(np.float64);margins.append(float(v[t]-max(v[:t].max(initial=-np.inf),v[t+1:].max(initial=-np.inf))))
 slack=np.asarray(margins)-receipt['floors'][receipt['positive']];require(W._version==version and data_sha256(W)==before,'supplied W changed during detached stage')
 if not np.isfinite(post).all() or bool((slack< -TOL).any()):
  return None,dict(status='ROUNDED_MARGIN_REFUSAL',source_authority=False,execution_permitted=False,min_slack=float(slack.min()) if len(slack) else None)
 return candidate,dict(status='DETACHED_ROUNDED_REFERENCE_ONLY',source_authority=False,execution_permitted=False,raw_norm=raw,applied_norm=applied,min_slack=float(slack.min()) if len(slack) else None,before=before,after=data_sha256(candidate))
