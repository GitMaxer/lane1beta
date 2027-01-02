"""GEO04: trainable compact orientation from paired effect evidence.

A shared orthonormal frame U is learned from FIT consequences, then context
weights act on each projected coordinate plus an isotropic orthogonal residual.
No fixed semantic slot is required.  The metric retains all D coordinates:
  d²(x,y|c) = Σ_j (cW)_j ((x-y) U)_j² + (cW)_res ||(x-y)(I-UUᵀ)||².
Only W may be revised locally while retaining prior context readings exactly.
Changing U changes the geometry everywhere, requires new qualification and can
interfere with prior contexts; never silently replace it.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import hashlib
import json
import numpy as np
from .geometry import EffectBatch, _readonly, _finite, _contexts, _ids, _fit_positive, _no_collapse


def _basis(value,width=None):
    value=_finite(value,"orientation basis")
    if value.ndim!=2 or not 1<=value.shape[1]<value.shape[0] or (width is not None and value.shape[0]!=width):
        raise ValueError("basis must be D×r, 1≤r<D")
    if not np.allclose(value.T@value,np.eye(value.shape[1]),atol=2e-10,rtol=0):
        raise ValueError("orientation basis must be orthonormal")
    return value


def _canonical_sign(u):
    u=u.copy()
    signs=np.sign(u[np.argmax(np.abs(u),axis=0),np.arange(u.shape[1])]); signs[signs==0]=1
    return u*signs


def _offdiag_energy(mats):
    off=mats.copy(); ix=np.arange(mats.shape[1]); off[:,ix,ix]=0
    return float(np.sum(off*off))


def _joint_orientation(u,mats,sweeps=12):
    """Approximate joint diagonalization of small symmetric context forms.

    Pairwise Givens rotations maximize diagonal energy across all forms. A
    deterministic sign/order convention keeps the compact frame reproducible.
    No claim that arbitrary noncommuting forms have a common exact eigenbasis.
    """
    small=np.stack([u.T@m@u for m in mats]); before=_offdiag_energy(small)
    r=u.shape[1]; u=u.copy()
    for _ in range(sweeps):
        prev=_offdiag_energy(small)
        for i in range(r-1):
            for j in range(i+1,r):
                a=(small[:,i,i]-small[:,j,j])/2; b=small[:,i,j]
                q=np.array([[a@a,a@b],[a@b,b@b]])
                eig,vec=np.linalg.eigh(q)
                if eig[-1]-eig[0]<=1e-14*max(1.,eig[-1]): continue
                v=vec[:,-1]
                if v[0]<0 or (v[0]==0 and v[1]<0): v=-v
                theta=.5*np.arctan2(v[1],v[0])
                cs,ss=np.cos(theta),np.sin(theta)
                rot=np.array([[cs,-ss],[ss,cs]])
                small[:,:, [i,j]]=small[:,:, [i,j]]@rot
                small[:,[i,j],:]=np.einsum('ij,kjl->kil',rot.T,small[:,[i,j],:])
                u[:,[i,j]]=u[:,[i,j]]@rot
        now=_offdiag_energy(small)
        if now>prev+1e-10*max(1.,prev): raise RuntimeError("joint orientation increased off-diagonal energy")
        if prev-now<=1e-10*max(1.,before): break
    after=_offdiag_energy(small)
    score=np.sum(np.diagonal(small,axis1=1,axis2=2)**2,axis=0)
    return _canonical_sign(u[:,np.argsort(-score,kind='stable')]),before,after


def _batch_digest(batch:EffectBatch):
    """Identity pin of exact FIT bytes; caller still authenticates source receipts."""
    h=hashlib.sha256()
    h.update(json.dumps([batch.source_version,batch.evidence_ids,batch.source_groups],separators=(',',':'),ensure_ascii=False).encode())
    for a in (batch.left,batch.right,batch.context,batch.effect_squared):
        h.update(json.dumps(list(a.shape),separators=(',',':')).encode());h.update(np.asarray(a,dtype='<f8',order='C').tobytes())
    return h.hexdigest()


@dataclass(frozen=True,eq=False)
class BasisFit:
    basis: np.ndarray
    method: str
    source_version: str
    evidence_ids: tuple[str,...]
    evidence_digest: str
    joint_energy_before: float|None=None
    joint_energy_after: float|None=None

    def __post_init__(self):
        object.__setattr__(self,"basis",_readonly(_basis(self.basis)))
        object.__setattr__(self,"evidence_ids",_ids(self.evidence_ids))
        if not isinstance(self.source_version,str) or not self.source_version.strip(): raise ValueError("source version required")
        if self.method not in ('random','pca','effect','effect_no_joint','effect_shuffled'):
            raise ValueError("unknown basis method")
        if not isinstance(self.evidence_digest,str) or len(self.evidence_digest)!=64 or any(c not in '0123456789abcdef' for c in self.evidence_digest):
            raise ValueError("basis FIT digest required")
        if self.joint_energy_before is not None:
            if self.joint_energy_after is None or not 0<=self.joint_energy_after<=self.joint_energy_before+1e-9*max(1.,self.joint_energy_before): raise ValueError("invalid joint orientation receipt")


def fit_basis(batch: EffectBatch, rank: int, method: str, *, seed: int=0, relative_ridge: float=.05) -> BasisFit:
    """Learn one basis from FIT only; source IDs must be separately authenticated.

    Random and PCA controls consume identical charts and have identical compact
    parameter budget. PCA uses input covariance only; effect_shuffled is a
    basis-only ablation (the downstream weights still see true FIT targets).
    The effect method estimates
    context quadratic-form contrasts by dual kernel ridge on squared outcomes,
    then takes a shared leading eigenspace and joint-diagonalizes it. The dense
    forms/kernel are fitting workspace, never retained as a global HKB metric.
    """
    d=batch.left-batch.right; width=d.shape[1]
    if isinstance(rank,bool) or not isinstance(rank,int) or not 1<=rank<width: raise ValueError("rank must satisfy 1≤r<D")
    if not math.isfinite(relative_ridge) or relative_ridge<=0: raise ValueError("positive relative ridge required")
    w=np.sqrt(batch.group_weights()); weighted=d*w[:,None]
    before=after=None
    if method=='random':
        u=np.linalg.qr(np.random.default_rng(seed).normal(size=(width,rank)),mode='reduced')[0]
    elif method=='pca':
        eig,vec=np.linalg.eigh(weighted.T@weighted)
        if eig[-rank]<=1e-12*max(eig[-1],1e-30): raise ValueError("rank-deficient PCA witnesses")
        u=vec[:,-rank:][:,::-1]
    elif method in ('effect','effect_no_joint','effect_shuffled'):
        # Remove best context-dependent isotropic length signal first; true
        # orthogonal sensitivity is the task-dependent residual quadratic form.
        norm2=np.sum(d*d,axis=-1)
        iso=batch.context*norm2[:,None]
        if np.linalg.matrix_rank(iso*w[:,None])<iso.shape[1]: raise ValueError("unidentified context outcome signal")
        for a in range(batch.context.shape[1]):
            if len({g for g,v in zip(batch.source_groups,batch.context[:,a]) if v>0})<2: raise ValueError("insufficient context source groups")
        # Basis-only negative control: deliberately permute effects here while
        # the later weight fit uses the exact unpermuted FIT evidence. Its
        # method label prevents confusing the sham with qualified supervision.
        target=(np.random.default_rng(seed+91891).permutation(batch.effect_squared)
                if method=='effect_shuffled' else batch.effect_squared)
        iso_weights=_fit_positive(iso*w[:,None],target*w,np.ones(iso.shape[1]),1e-4,1e-5)
        residual=target-iso@iso_weights
        # Pure FIT anchor rows make the dual kernel exactly block-diagonal.
        # Exploit that algebra rather than allocating and solving zero blocks.
        if np.array_equal(batch.context,np.eye(batch.context.shape[1])[np.argmax(batch.context,axis=1)]):
            alpha=np.zeros(len(d)); anchor=np.argmax(batch.context,axis=1)
            common_ridge=max(float(np.mean(norm2*norm2*w*w))*relative_ridge,1e-12)
            for k in range(batch.context.shape[1]):
                take=np.flatnonzero(anchor==k); x=d[take]; v=w[take]
                kernel=(x@x.T)**2; kernel*=v[:,None]; kernel*=v[None,:]
                kernel.flat[::len(kernel)+1]+=common_ridge
                alpha[take]=np.linalg.solve(kernel,residual[take]*v)*v
        else:
            kernel=(d@d.T)**2*(batch.context@batch.context.T)
            kernel*=w[:,None]; kernel*=w[None,:]
            ridge=max(float(np.mean(np.diag(kernel)))*relative_ridge,1e-12)
            kernel.flat[::len(kernel)+1]+=ridge
            alpha=np.linalg.solve(kernel,residual*w)*w
        mats=np.stack([d.T@((alpha*batch.context[:,k])[:,None]*d) for k in range(batch.context.shape[1])])
        # Shared span of context contrasts; trace removal avoids replicating a
        # global isotropic scale. Keep both common and differential directions.
        mats=(mats+mats.transpose(0,2,1))/2
        mats=mats-np.trace(mats,axis1=1,axis2=2)[:,None,None]*np.eye(width)[None,:,:]/width
        s=np.sum(mats@mats,axis=0); eig,vec=np.linalg.eigh(s)
        if eig[-rank]<=1e-12*max(eig[-1],1e-30): raise ValueError("unidentified effect orientation rank")
        u=vec[:,-rank:][:,::-1]
        if method in ('effect','effect_shuffled'): u,before,after=_joint_orientation(u,mats)
        else: before=after=_offdiag_energy(np.stack([u.T@m@u for m in mats]))
    else: raise ValueError('unknown basis method')
    return BasisFit(_canonical_sign(u),method,batch.source_version,batch.evidence_ids,_batch_digest(batch),before,after)


def _features(left,right,basis):
    left,right=_finite(left,"left orientation coordinate"),_finite(right,"right orientation coordinate")
    if left.ndim<1 or right.ndim<1 or left.shape[-1]!=basis.shape[0] or right.shape[-1]!=basis.shape[0]:
        raise ValueError("coordinate width mismatch")
    delta=left-right; projected=delta@basis
    # Compute residual explicitly instead of subtracting nearly equal norms.
    residual=delta-projected@basis.T
    features=np.concatenate((projected*projected,np.sum(residual*residual,axis=-1,keepdims=True)),axis=-1)
    _no_collapse(np.sum(features,axis=-1),left,right)
    return _finite(features,"orientation features")


@dataclass(frozen=True,eq=False)
class OrientedMetric:
    frame: BasisFit
    weights: np.ndarray
    evidence_ids: tuple[str,...]
    floor: float=1e-5

    def __post_init__(self):
        w=_finite(self.weights,"orientation weights")
        if w.ndim!=2 or not len(w) or w.shape[1]!=self.frame.basis.shape[1]+1 or not math.isfinite(self.floor) or self.floor<=0 or np.any(w<self.floor):
            raise ValueError("orientation weights must cover projected axes and residual with positive floor")
        object.__setattr__(self,"weights",_readonly(w));object.__setattr__(self,"evidence_ids",_ids(self.evidence_ids))

    @property
    def numeric_nbytes(self): return self.frame.basis.nbytes+self.weights.nbytes+8

    @classmethod
    def fit(cls,frame: BasisFit,batch: EffectBatch,*,ridge: float=.001,floor: float=1e-5):
        if frame.source_version!=batch.source_version or frame.evidence_digest!=_batch_digest(batch):
            raise ValueError("orientation FIT evidence differs from frame evidence")
        f=_features(batch.left,batch.right,frame.basis)
        design=(batch.context[:,:,None]*f[:,None,:]).reshape(len(f),-1)
        w=np.sqrt(batch.group_weights()); design=design*w[:,None]
        if np.linalg.matrix_rank(design)<design.shape[1]: raise ValueError("unidentified projected weights")
        for a in range(batch.context.shape[1]):
            if len({g for g,v in zip(batch.source_groups,batch.context[:,a]) if v>0})<2: raise ValueError("insufficient context source groups")
        # Same positive ridge objective across all equal-capacity bases.
        wgt=_fit_positive(design,batch.effect_squared*w,np.ones(design.shape[1]),ridge,floor)
        return cls(frame,wgt.reshape(batch.context.shape[1],-1),batch.evidence_ids,floor)

    def squared_distance(self,left,right,context,*,source_version:str):
        if source_version!=self.frame.source_version: raise ValueError("stale orientation source version")
        f=_features(left,right,self.frame.basis); w=_contexts(context,len(self.weights))@self.weights
        out=_finite(np.sum(f*w,axis=-1),"oriented distance")
        if np.any((out==0)&np.any(f>0,axis=-1)): raise ValueError("weighted distinct coordinates collapsed")
        return out

    def revise_anchor(self,anchor:int,batch:EffectBatch,*,ridge:float=.001):
        if batch.source_version!=self.frame.source_version: raise ValueError("stale orientation source version")
        if not 0<=anchor<len(self.weights) or batch.context.shape[1]!=len(self.weights): raise ValueError("unknown anchor")
        if set(batch.evidence_ids).intersection(self.evidence_ids): raise ValueError("duplicate evidence")
        if not np.array_equal(batch.context,np.broadcast_to(np.eye(len(self.weights))[anchor],batch.context.shape)):
            raise ValueError("revision requires pure target context")
        f=_features(batch.left,batch.right,self.frame.basis); w=np.sqrt(batch.group_weights()); design=f*w[:,None]
        if len(set(batch.source_groups))<2 or np.linalg.matrix_rank(design)<design.shape[1]: raise ValueError("unidentified anchor revision")
        weights=self.weights.copy();weights[anchor]=_fit_positive(design,batch.effect_squared*w,weights[anchor],ridge,self.floor)
        return OrientedMetric(self.frame,weights,self.evidence_ids+batch.evidence_ids,self.floor)
