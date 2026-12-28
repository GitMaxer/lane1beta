"""Transactional research-only subspace receipt retraction and compaction."""
from __future__ import annotations
import copy
import torch
from .subspace_projector import SubspaceProjector
from .native_continual import TrainingCapture,feature_coordinates
from ziwago.organism.trainer_handoff import data_sha256

def receipt(cap):
    return data_sha256(vars(cap))

class SubspaceRevision:
    def __init__(self,loop,ridge=.001):
        self.basis=SubspaceProjector(loop.d_features,loop.token_ids,ridge=ridge)
        self.coordinates=feature_coordinates(loop);self.active={};self.used=set()
    def sha256(self):
        b=self.basis
        return data_sha256(dict(coordinates=self.coordinates,ids=b.ids,ridge=b.ridge,tol=b.tol,q=b.q,gram=b.gram,cross=b.cross,counts=b.counts,
                                observations=b.observations,discarded_max=b.discarded_max,discarded_sq=b.discarded_sq,
                                active=self.active,used=tuple(sorted(self.used)),used_prefills=tuple(sorted(b.used))))
    @torch.no_grad()
    def _remove(self,cap):
        b=self.basis
        if self.active.get(cap.case_id)!=receipt(cap):raise ValueError("unbound original active receipt")
        x=cap.features.double();p=x@b.q;r=x-p@b.q.T
        if len(x) and bool((r.norm(dim=1)>1e-8*x.norm(dim=1).clamp_min(1.)).any()):raise ValueError("retracted original not in observed basis")
        b.gram-=p.T@p
        for z,t in zip(p,cap.targets.tolist()):
            if b.counts.get(t,0)<1:raise ValueError("retraction exceeds active support")
            b.cross[t]-=z;b.counts[t]-=1;b.observations-=1
            if b.counts[t]==0:
                if float(b.cross[t].norm())>1e-7*max(1.,float(z.norm())):raise ValueError("unsupported residual cross statistic")
                del b.cross[t];del b.counts[t]
        del self.active[cap.case_id]
    @torch.no_grad()
    def _compress(self):
        b=self.basis
        if not b.observations:raise ValueError("empty active readout")
        g=(b.gram+b.gram.T)*.5;eig,u=torch.linalg.eigh(g)
        threshold=1e-10*max(1.,float(eig.abs().max()))
        if float(eig.min())<-threshold:raise ValueError("retraction broke positive semidefinite statistic")
        keep=eig>threshold;drop=~keep
        if not bool(keep.any()):raise ValueError("no supported basis direction")
        dropped_cross=max((float((u[:,drop].T@v).norm()) for v in b.cross.values()),default=0.)
        scale=max([1.]+[float(v.norm()) for v in b.cross.values()])
        if dropped_cross>1e-8*scale:raise ValueError("unsupported compressed cross component")
        before=len(eig)
        if bool(drop.any()):
            b.q=b.q@u[:,keep];b.gram=torch.diag(eig[keep]);b.cross={t:u[:,keep].T@v for t,v in b.cross.items()}
        else:b.gram=g
        return dict(rank_before=before,rank_after=int(keep.sum()),discarded_abs_eigen_sum=float(eig[drop].abs().sum()),discarded_cross_max=dropped_cross)
    @torch.no_grad()
    def advance(self,loop,captures,*,retract=(),expected_sha256,compact=False):
        if self.sha256()!=expected_sha256 or feature_coordinates(loop)!=self.coordinates:raise ValueError("unbound revision state")
        work=copy.deepcopy(self);captures=tuple(captures);retract=tuple(retract)
        if not captures and not retract:raise ValueError("empty revision")
        for cap in captures+retract:
            if type(cap) is not TrainingCapture or cap.coordinates_sha256!=self.coordinates or cap.vocabulary!=self.basis.ids:raise ValueError("unbound training receipt")
        for cap in retract:work._remove(cap)
        for cap in captures:
            if cap.case_id in work.used or cap.prefill_sha256 in work.basis.used:raise ValueError("used training receipt")
            for x,y in zip(cap.features,cap.targets.tolist()):work.basis.observe(x,y)
            work.basis.used.add(cap.prefill_sha256);work.active[cap.case_id]=receipt(cap);work.used.add(cap.case_id)
        comp=work._compress() if compact else None
        candidate=work.basis.solve().to(loop.w_projector)
        self.basis=work.basis;self.active=work.active;self.used=work.used
        return candidate,comp
