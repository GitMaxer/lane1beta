"""Opt-in native event-qualified recovery and prefix-compositional phase frame.

The observed content prefix is an input coordinate, never a target or length
hint. Recovery observes native final-zonal witnesses before changing only the
positive fast ALIF offset, within a predeclared physical window budget.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import math
import struct
import torch
from .sequence_attractor import SequenceFrame

_RECOVERY=ContextVar('hmce6_recovery',default=None)

def prefix_cue(vectors):
    """Ordered composition of the two most recent *observed* native VSA cues.

    Preserve last cue and a lag-bound elementwise product. No token ID,
    semantic list or answer-length lookup enters the resulting coordinate.
    """
    vs=list(vectors)[-2:]
    if not vs:return ()
    if any(not isinstance(v,torch.Tensor) or v.shape!=(64,) or not bool(torch.isfinite(v).all()) for v in vs):
        raise ValueError('finite native 64D prefix receipts required')
    x=torch.nn.functional.normalize(vs[-1].detach().float(),dim=0)
    if len(vs)==2:
        y=torch.nn.functional.normalize(vs[-2].detach().float().to(x),dim=0)
        x=torch.nn.functional.normalize(x+.5*torch.roll(y,shifts=11,dims=0)+.5*x*torch.roll(y,shifts=23,dims=0),dim=0)
    if x.norm()<=1e-12:return ()
    return tuple(float(t) for t in x.cpu())

@dataclass(frozen=True)
class CompositionalFrame(SequenceFrame):
    cue: tuple=()
    def __post_init__(self):
        super().__post_init__()
        if type(self.cue) is not tuple or len(self.cue) not in (0,64) or any(type(x) is not float or not math.isfinite(x) for x in self.cue) or (self.position==0 and self.cue):
            raise ValueError('qualified observed-prefix coordinate')
    @property
    def pin(self):
        return (*super().pin,'hmce6_prefix',sha256(struct.pack('<'+'d'*len(self.cue),*self.cue)).hexdigest())
    def transform(self,vector):
        base=super().transform(vector)
        if not self.grant or not self.cue:return base
        idx=torch.arange(base.shape[-1],device=base.device,dtype=torch.long)
        # Only one quarter of existing axes bind content; the other 3/4
        # retain Wave 5 role and position, including unknown typing paths.
        v=torch.as_tensor(self.cue,device=base.device,dtype=torch.float32)
        k=((idx>>2)*17+((idx>>8)*7))%64
        sign=torch.where(v[k]<0,-1.,1.).to(base)
        return base*torch.where((idx&3)==3,sign,torch.ones_like(sign))

class EventQualifiedRecovery:
    def __init__(self,owner,*,mode,cap=1,grant=True,release_fraction=.5,min_atp=.5):
        if mode not in ('adaptive','yoked') or type(cap) is not int or not 0<=cap<=2 or type(grant) is not bool or not (0<=release_fraction<=.5 and .5<=min_atp<=1.):
            raise ValueError('explicit bounded recovery')
        self.owner=owner;self.mode=mode;self.cap=cap;self.grant=grant
        self.release_fraction=release_fraction;self.min_atp=min_atp;self.audit=[]
    @contextmanager
    def activate(self):
        token=_RECOVERY.set(self)
        try:yield self
        finally:_RECOVERY.reset(token)
    @torch.no_grad()
    def decide(self,attempt,frames,event,observed):
        """Called by existing native full-window path, before its next window."""
        if type(attempt) is not int or not 0<=attempt<=self.cap:raise ValueError('recovery cap')
        atp=[]
        for f in frames:
            ch=getattr(f,'chemistry',None);z=getattr(ch,'zone_state',None)
            if not isinstance(z,torch.Tensor) or z.ndim!=2 or z.shape[1]<1 or not z.numel() or not bool(torch.isfinite(z[:,0]).all()):
                atp=[];break
            atp.extend(float(x) for x in z[:,0])
        eligible=(self.grant and attempt<self.cap and bool(observed) and bool(atp)
                  and min(atp)>=self.min_atp and str(self.owner.chemistry.phase)=='awake')
        go=eligible and (self.mode=='yoked' or not event)
        row=dict(attempt=attempt,witness=bool(event),observed=bool(observed),ticks=len(frames),
                 atp_min=min(atp) if atp else None,atp_max=max(atp) if atp else None,
                 continued=bool(go),mode=self.mode,release=dict(pools=0,positive_offset_count=0,mean_removed_mv=0.,max_removed_mv=0.))
        if go and self.mode=='adaptive':
            removed=[]
            for col in self.owner.moe_cortex.columns:
                pool=col.pyr;theta,base=pool.theta,pool.theta_base
                if theta.shape!=base.shape or not bool(torch.isfinite(theta).all() and torch.isfinite(base).all()):
                    raise ValueError('invalid native fast threshold')
                delta=self.release_fraction*(theta.detach()-base.detach()).clamp_min(0.)
                theta.sub_(delta);removed.append(delta.reshape(-1))
            if removed:
                d=torch.cat(removed);row['release']=dict(pools=len(removed),positive_offset_count=int((d>0).sum()),mean_removed_mv=float(d.mean()),max_removed_mv=float(d.max()))
        self.audit.append(row)
        return bool(go)

def current_recovery(owner):
    p=_RECOVERY.get()
    return p if p is not None and p.owner is owner and p.grant else None

# Frozen-only localization controls; never selected by the primary training arm.
from .sequence_attractor import ContrastBinding

class PhysiologyBinding(ContrastBinding):
    def __init__(self,*args,soma_mode='native',**kwargs):
        super().__init__(*args,**kwargs)
        if soma_mode not in ('native','linear_clamp'):raise ValueError('explicit soma comparator')
        self.soma_mode=soma_mode;self.ignition_audit=[];self.somatic_audit=[]
    def ignition(self,tree,voltage,threshold,ignite):
        if not self.grant or self.index(tree) is None:return
        margin=voltage-threshold
        self.ignition_audit.append(dict(owner=self.index(tree),margin_min=float(margin.min()),margin_max=float(margin.max()),
            positive_count=int(ignite.sum()),cells=ignite.numel()))
    def somatic(self,tree,linear,native):
        if not self.grant or self.index(tree) is None:return native
        actual=linear.clamp(0,8) if self.soma_mode=='linear_clamp' else native
        self.somatic_audit.append(dict(owner=self.index(tree),drive_min=float(linear.min()),drive_max=float(linear.max()),
            native_saturated=int((native>7.9).sum()),actual_saturated=int((actual>7.9).sum()),cells=native.numel(),
            change=float((native-actual).norm())))
        return actual
