"""Detached source-only physiology-weighted witnessed role/identity coordinate atlas.
No answer labels, no native write, no current source inference or default hook.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,math
import numpy as np
import torch
import torch.nn.functional as F
from pilot_scope import LiteralOccurrence,Registry
ANGLE_CAP=.25
EPS=1e-8
MODES=('raw','physiology','input_only','matched_sham','wrong_identity','wrong_role')

def _unit(x):
    a=np.asarray(x,dtype=np.float64)
    if a.shape!=(64,)or not np.isfinite(a).all()or float(np.linalg.norm(a))<=EPS:raise ValueError('finite source64 required')
    return a/np.linalg.norm(a)
def _physical(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=1 or not 1<=len(a)<=65536 or not np.isfinite(a).all():raise ValueError('finite bounded physical observation')
    return a.copy()
def _immutable(a):return np.frombuffer(np.ascontiguousarray(a,dtype=np.float64).tobytes(),dtype=np.float64).reshape(a.shape)
def _basis(rows,max_rank):
    if not rows:return np.empty((64,0),dtype=np.float64)
    m=np.stack(rows,axis=1);u,s,_=np.linalg.svd(m,full_matrices=False)
    if not len(s)or s[0]<=EPS:return np.empty((64,0),dtype=np.float64)
    n=min(max_rank,int(np.count_nonzero(s>max(EPS,s[0]*1e-6))));return u[:,:n].copy()
def _project(b,x):return b@(b.T@x)if b.shape[1]else np.zeros_like(x)
@dataclass(frozen=True,eq=False)
class Observation:
    receipt:LiteralOccurrence
    q:np.ndarray
    physical:np.ndarray
    split:str='calibration'
    def __post_init__(self):
        if type(self.receipt)is not LiteralOccurrence or self.split!='calibration':raise ValueError('only witnessed calibration observations admitted')
        object.__setattr__(self,'q',_immutable(_unit(self.q)));object.__setattr__(self,'physical',_immutable(_physical(self.physical)))
@dataclass(frozen=True)
class Transport:
    status:str
    vector:torch.Tensor
    key:tuple|None
    angle:float
    reason:str
    source_authority:bool=False # source proof only, never native row/answer authority
    execution_permitted:bool=False
class Atlas:
    """Fixed calibration-only chart of observed literal input roles + physiology.
    Stored key identities are source metadata, not target response IDs. No held
    observation enters fit, no threshold search, no hidden target inference.
    """
    def __init__(self,registry:Registry,observations):
        if type(registry)is not Registry or type(observations)is not tuple or not 4<=len(observations)<=128 or any(type(x)is not Observation or not registry.current(x.receipt)for x in observations):raise ValueError('bounded current witnessed calibration required')
        self.registry=registry;groups={};source_seen=set()
        for x in observations:
            if x.receipt.occurrence_id in source_seen:raise ValueError('duplicate calibration receipt')
            source_seen.add(x.receipt.occurrence_id);groups.setdefault(x.receipt.key,[]).append(x)
        if len(groups)<2 or any(len({x.receipt.source_id for x in xs})<2 or len({x.receipt.raw_sha for x in xs})<2 for xs in groups.values()):raise ValueError('independent source contexts required per observed key')
        if len({len(x.physical)for x in observations})!=1:raise ValueError('physical observation layout mismatch')
        self.keys=tuple(sorted(groups));self.prototypes={k:_immutable(_unit(np.mean([x.q for x in groups[k]],axis=0)))for k in self.keys};self.receipts={k:tuple(x.receipt for x in groups[k])for k in self.keys}
        global_mean=np.mean([self.prototypes[k]for k in self.keys],axis=0)
        b=_basis([self.prototypes[k]-global_mean for k in self.keys],min(8,len(groups)-1));self.between=_immutable(b)
        nuisance=[];sensitivity=[]
        for k in self.keys:
            xs=groups[k]
            for i,a in enumerate(xs):
                for z in xs[i+1:]:
                    d=a.q-z.q;d_norm=np.linalg.norm(d);res=d-_project(b,d)
                    if d_norm<=EPS or np.linalg.norm(res)<=EPS:continue
                    gain=float(np.linalg.norm(a.physical-z.physical)/d_norm)
                    nuisance.append(res);sensitivity.append(gain)
        positive=[g for g in sensitivity if g>EPS]
        if not positive or not nuisance:raise ValueError('no measured within-key physical sensitivity for physiology atlas')
        median=float(np.median(positive));weights=np.clip(np.asarray(sensitivity)/median,.25,4.)
        self.nuisance_physiology=_immutable(_basis([d*math.sqrt(w)for d,w in zip(nuisance,weights)],4));self.nuisance_input=_immutable(_basis(nuisance,4))
        self.calibration=dict(keys=len(self.keys),observations=len(observations),between_rank=b.shape[1],nuisance_pairs=len(nuisance),phys_rank=self.nuisance_physiology.shape[1],input_rank=self.nuisance_input.shape[1],sensitivities=[float(g)for g in sensitivity],weights=[float(w)for w in weights],median=median,between_nuisance_max=float(np.max(np.abs(b.T@self.nuisance_physiology)))if b.size and self.nuisance_physiology.size else 0.)
    def _current(self,receipt,prompt):
        if type(receipt)is not LiteralOccurrence or type(prompt)is not str or receipt.raw!=prompt.encode('utf-8')or not self.registry.current(receipt):return False,'invalid_current_literal'
        if receipt.key not in self.prototypes:return False,'unseen_source_key'
        if not all(self.registry.current(r)for r in self.receipts[receipt.key]):return False,'calibration_source_revoked'
        if any(o.key!=receipt.key and o.scope==receipt.scope and o.source_id==receipt.source_id and o.revision==receipt.revision and o.raw_sha==receipt.raw_sha and o.role==receipt.role and o.source_class==receipt.source_class and self.registry.current(o)for o in self.registry._occ.values()):return False,'ambiguous_current_role_literals'
        return True,'observed_input_key'
    def _tangent(self,q,key,nuisance):
        delta=self.prototypes[key]-q
        d=_project(self.between,delta)+_project(nuisance,delta);t=d-q*float(q@d);n=float(np.linalg.norm(t))
        return (None,0.)if n<=EPS else(t/n,n)
    def transport(self,prompt,receipt,raw_q,mode):
        if mode not in MODES:raise ValueError('known fixed atlas arm')
        if isinstance(raw_q,torch.Tensor):
            if raw_q.device.type!='cpu'or raw_q.dtype!=torch.float32 or tuple(raw_q.shape)!=(64,):raise ValueError('actual native CPU FP32 source query required')
            q=_unit(raw_q.detach().numpy());unit=F.normalize(raw_q.detach(),dim=0).clone()
        else:q=_unit(raw_q);unit=torch.tensor(q,dtype=torch.float32)
        ok,why=self._current(receipt,prompt)
        if not ok:return Transport('NO_SOURCE_AUTHORITY',unit,None,0.,why)
        key=receipt.key
        # All geometry controls use the true chart's predeclared per-source
        # amplitude. Controls never alter receipt or admissible native key.
        t,n=self._tangent(q,key,self.nuisance_physiology)
        angle=min(ANGLE_CAP,math.atan2(n,max(EPS,float(q@self.prototypes[key]))))
        if mode=='raw' or t is None or angle<=EPS:return Transport('SOURCE_CANDIDATE',unit,key,0.,'raw_source_control',True,False)
        if mode=='input_only':t,_=self._tangent(q,key,self.nuisance_input)
        elif mode=='matched_sham':
            z=np.roll(t,17);z-=q*float(q@z);z-=t*float(t@z);n2=float(np.linalg.norm(z));t=None if n2<=EPS else z/n2
        elif mode in ('wrong_identity','wrong_role'):
            options=[k for k in self.keys if k[0]==key[0]and k[2]==key[2]and ((k[1]==key[1]and k[3]!=key[3])if mode=='wrong_identity'else(k[3]==key[3]and k[1]!=key[1]))]
            other=options[0]if options else None
            if other is None or not all(self.registry.current(r)for r in self.receipts[other]):return Transport('UNMATCHED_CONTROL',unit,key,0.,'control_anchor_unavailable')
            t,_=self._tangent(q,other,self.nuisance_physiology)
        if t is None:return Transport('UNMATCHED_CONTROL',unit,key,0.,'control_tangent_unavailable')
        v=q*math.cos(angle)+t*math.sin(angle);v=_unit(v);out=torch.tensor(v,dtype=torch.float32);actual=float((out.double()*torch.from_numpy(q)).sum())
        if abs(actual-math.cos(angle))>2e-6:raise RuntimeError('matched represented source angle failed')
        return Transport('SOURCE_CANDIDATE',out,key,angle,'bounded_witnessed_source_chart_'+mode,True,False)
