"""Experimental protected factorized native temporal projection (read-only).

Fit solely on actual TRAIN input rows from a pinned disposable receiver.
Preserve old frozen input span and evaluate the actual factor path, keeping
the original dense matrix for rollback. Packed bytes are arithmetic only:
there is no live matrix deletion or end-to-end memory/speed claim.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

_SCOPE=ContextVar('cam_temporal_compression',default=None)


@dataclass(frozen=True)
class TemporalFactors:
    method:str
    rank:int
    protected_rank:int
    left:torch.Tensor
    right:torch.Tensor
    origin_sha256:str
    source_sha256:str
    anchor_sha256:str
    dense_elements:int
    frozen_drift:float
    def __post_init__(self):
        if (self.method not in ('predictive','weight_svd','random') or type(self.rank) is not int or self.rank<1
            or type(self.protected_rank) is not int or self.protected_rank<0
            or not isinstance(self.left,torch.Tensor) or not isinstance(self.right,torch.Tensor)
            or self.left.ndim!=2 or self.right.ndim!=2 or self.left.shape[1]!=self.rank+self.protected_rank
            or self.right.shape[0]!=self.left.shape[1] or self.left.device.type!='cpu' or self.right.device!=self.left.device
            or self.left.dtype not in (torch.float32,torch.float64) or self.right.dtype!=self.left.dtype
            or not bool(torch.isfinite(self.left).all() and torch.isfinite(self.right).all())
            or type(self.dense_elements) is not int or self.dense_elements!=self.left.shape[0]*self.right.shape[1]
            or self.packed_elements>=self.dense_elements or self.dense_elements>1_000_000
            or any(not isinstance(x,str) or len(x)!=64 for x in (self.origin_sha256,self.source_sha256,self.anchor_sha256))
            or type(self.frozen_drift) not in (int,float) or not math.isfinite(self.frozen_drift) or not 0<=self.frozen_drift<=1e-5):
            raise ValueError('Invalid smaller finite native factor plan')
    @property
    def packed_elements(self):return self.left.numel()+self.right.numel()


def fit_factors(W,Q,X,rank,*,method,source_sha256,anchor_sha256,seed=17):
    from ziwago.organism.trainer_handoff import data_sha256
    if (method not in ('predictive','weight_svd','random') or W.ndim!=2 or W.dtype not in (torch.float32,torch.float64)
        or W.device.type!='cpu' or W.numel()>1_000_000 or Q.ndim!=2 or Q.shape[0]!=W.shape[0] or Q.dtype!=torch.float64
        or X.ndim!=2 or X.shape[1]!=W.shape[0] or not 1<=len(X)<=4096 or X.dtype!=torch.float64 or type(rank) is not int
        or not 1<=rank<=min(W.shape[1],W.shape[0]-Q.shape[1])
        or not all(bool(torch.isfinite(v).all()) for v in (W,Q,X))
        or any(not isinstance(s,str) or len(s)!=64 for s in (source_sha256,anchor_sha256))
        or Q.shape[1] and not torch.allclose(Q.T@Q,torch.eye(Q.shape[1],dtype=Q.dtype),atol=1e-9,rtol=0)):
        raise ValueError('Bounded exact protected temporal factor input required')
    w=W.double();old=Q.T@w;residual=w-Q@old
    if method=='predictive':
        # Best rank-r output subspace for the observed residual responses,
        # not a fit to reserve labels or an external decoder.
        _,_,vh=torch.linalg.svd(X@residual,full_matrices=True);V=vh[:rank].T
    elif method=='weight_svd':
        _,_,vh=torch.linalg.svd(residual,full_matrices=False);V=vh[:rank].T
    else:
        rng=torch.Generator(device='cpu').manual_seed(seed)
        V,_=torch.linalg.qr(torch.randn((w.shape[1],rank),dtype=torch.float64,generator=rng),mode='reduced')
    left=torch.cat((Q,residual@V),dim=1).to(W).detach().contiguous()
    right=torch.cat((old,V.T),dim=0).to(W).detach().contiguous()
    err=float((Q.T@(left.double()@right.double()-w)).norm())
    if not math.isfinite(err) or err>1e-5:raise ValueError('Rounded factors exceed old frozen mapping drift')
    return TemporalFactors(method,rank,Q.shape[1],left,right,data_sha256(W),source_sha256,anchor_sha256,W.numel(),err)


def factor_output(plan,X):
    if (type(plan) is not TemporalFactors or X.shape[-1]!=plan.left.shape[0] or X.dtype!=plan.left.dtype
        or X.device!=plan.left.device or not bool(torch.isfinite(X).all())):raise ValueError('Invalid native factor application')
    return (X@plan.left)@plan.right


def distortion(plan,W,X):
    from ziwago.organism.trainer_handoff import data_sha256
    if data_sha256(W)!=plan.origin_sha256:raise ValueError('Changed native temporal matrix')
    Y=X.to(W)@W;Yhat=factor_output(plan,X.to(W));delta=Yhat.double()-Y.double()
    return dict(rows=len(X),normalized_error=float(delta.norm())/max(1e-12,float(Y.double().norm())),
        max_abs=float(delta.abs().max()),dense_elements=plan.dense_elements,packed_elements=plan.packed_elements,
        packed_fraction=plan.packed_elements/plan.dense_elements,protected_mapping_drift=plan.frozen_drift)


@contextmanager
def temporal_compression_trial(core,plan,*,anchor_sha256,source_sha256,disposable=False):
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    loop=core.spiking_language_loop
    if (type(plan) is not TemporalFactors or disposable is not True or _SCOPE.get() is not None
        or int(getattr(core,'_evaluation_depth',0))<=0 or core.life.training_active
        or getattr(loop,'architecture_id',None)!=getattr(loop,'ARCHITECTURE',None)
        or getattr(loop,'learning_enabled',True) or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256
        or plan.source_sha256!=source_sha256 or plan.anchor_sha256!=anchor_sha256
        or data_sha256(loop.temporal_encoder)!=plan.origin_sha256):
        raise ValueError('Exact disposable read-only temporal factor scope required')
    W=loop.temporal_encoder
    if (plan.protected_rank<1 or plan.left.shape[0]!=W.shape[0] or plan.right.shape[1]!=W.shape[1]
        or plan.left.dtype!=W.dtype or plan.left.device!=W.device):raise ValueError('Native factor geometry mismatch')
    Q=plan.left[:,:plan.protected_rank].double()
    drift=float((Q.T@(plan.left.double()@plan.right.double()-W.double())).norm())
    if not torch.allclose(Q.T@Q,torch.eye(Q.shape[1],dtype=Q.dtype),atol=1e-6,rtol=0) or not math.isfinite(drift) or drift>1e-5:
        raise ValueError('Native rounded factor protection not verified')
    # Clone both matrices to prevent caller-side mutation while the scope is active.
    private=TemporalFactors(plan.method,plan.rank,plan.protected_rank,plan.left.clone(),plan.right.clone(),plan.origin_sha256,
        plan.source_sha256,plan.anchor_sha256,plan.dense_elements,plan.frozen_drift)
    rows=[];token=_SCOPE.set((core,loop,private,rows))
    try:yield rows
    finally:
        _SCOPE.reset(token)
        if data_sha256(loop.temporal_encoder)!=plan.origin_sha256:raise RuntimeError('Native dense temporal matrix changed')


def temporal_projection_if_scoped(loop,X,kind):
    s=_SCOPE.get()
    if s is None or s[1] is not loop:return None
    from ziwago.organism.trainer_handoff import data_sha256
    core,_,plan,rows=s
    if (int(getattr(core,'_evaluation_depth',0))<=0 or core.life.training_active or loop.learning_enabled
        or data_sha256(loop.temporal_encoder)!=plan.origin_sha256 or kind not in ('bins','population')):
        raise RuntimeError('Native factor projection outside exact read-only path')
    Y=factor_output(plan,X)
    # Diagnostic dense comparison only; factor result is the actual returned
    # native projection. Never substitute the comparison into the forward.
    ref=X@loop.temporal_encoder;err=Y.double()-ref.double()
    rows.append(dict(kind=kind,shape=list(X.shape),input_sha256=data_sha256(X),output_sha256=data_sha256(Y),
        dense_output_sha256=data_sha256(ref),source_sha256=plan.origin_sha256,absolute_error=float(err.norm()),
        dense_norm=float(ref.double().norm()),max_abs=float(err.abs().max()),dense_comparison_only=True))
    return Y
