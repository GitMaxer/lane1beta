"""Experimental native phase frame, contrast restoration and eligibility bank.

No default activation, token IDs, reference answers, or post-logit edits.
Position is the *observed* prefix position, not expected length/closure.
The symmetric sign frame preserves the raw physiological history and gives
the native projector and its local transpose the same change of basis.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch
from .dendritic_binding import BranchBinding
from .spatiotemporal_credit import LocalCredit

_FRAME=ContextVar("hmce5_sequence_frame",default=None)
STATE="hmce5_eligibility"
SCHEMA="hmce2.sequence-eligibility.v1"

def role_index(profile):
    """Signed proposal only; unknown stays neutral, not a semantic assertion."""
    profile.validate()
    for i in (2,3):
        if profile.known[i] and profile.scores[i]!=0:
            return 3 if profile.scores[i]>0 else 4
    if profile.known[5] and profile.scores[5]!=0:
        return 1 if profile.scores[5]>0 else 2
    return 0

@dataclass(frozen=True)
class SequenceFrame:
    loop: object
    profile: object
    position: int
    grant: bool
    def __post_init__(self):
        self.profile.validate()
        if type(self.position) is not int or self.position<0 or type(self.grant) is not bool:
            raise ValueError("actual nonnegative prefix position and explicit grant")
    @property
    def pin(self):
        # No target ID or target phase. 8 positions, category 0..4.
        return (self.profile.source_pin,self.profile.model_pin,role_index(self.profile),self.position,self.grant)
    @property
    def code(self):
        return 1+5*min(self.position,7)+role_index(self.profile)
    def transform(self, vector):
        if not self.grant:return vector
        if vector.shape[-1]!=self.loop.d_features:
            raise ValueError("frame width")
        # Orthogonal diagonal Walsh operator; sign parity with interleaved
        # feature indexing; fixed across seed and training/evaluation.
        index=torch.arange(vector.shape[-1],device=vector.device,dtype=torch.long)
        i=index>>1
        i=i^(i>>6)
        # Interleaved position-only and signed-type channels preserve a
        # shared coordinate path when a novel source's type abstains.
        code=torch.where((index&1)==0,1+min(self.position,7),self.code)
        k=i & code
        parity=k.clone()
        for shift in (1,2,4,8):parity=parity^(parity>>shift)
        sign=(1-2*(parity&1)).to(vector)
        return vector*sign
    @contextmanager
    def activate(self):
        token=_FRAME.set(self)
        try:yield self
        finally:_FRAME.reset(token)

def current_frame(loop):
    frame=_FRAME.get()
    return frame if frame is not None and frame.loop is loop and frame.grant else None

@torch.no_grad()
def restore_contrast(nonlin,tonic,raw,mode,*,gain=3.):
    """Use actual native branch residual, no extra total branch drive.

    'center' is native complete tonic subtraction, 'balance' redistributes
    existing nonnegative drive by signed residual, with total no greater
    than stock. Zero raw input cannot receive balanced contrast.
    """
    if mode=="off":return nonlin
    if mode=="center":return (nonlin-tonic).clamp_min(0.)
    if mode!="balance" or not math.isfinite(gain) or not 0<=gain<=3.:
        raise ValueError("explicit bounded contrast policy")
    residual=nonlin-tonic
    delta=gain*(residual-residual.mean(-1,keepdim=True))
    proposed=(nonlin+delta).clamp_min(0.)
    proposed=proposed*(nonlin.sum(-1,keepdim=True)/proposed.sum(-1,keepdim=True).clamp_min(1e-12)).clamp(max=1.)
    return torch.where(raw.abs().amax(-1,keepdim=True).unsqueeze(1)>1e-8,proposed,nonlin)

class ContrastBinding(BranchBinding):
    def __init__(self,*args,contrast_mode="off",adaptive=False,**kwargs):
        super().__init__(*args,**kwargs)
        if contrast_mode not in ("off","center","balance") or type(adaptive) is not bool:
            raise ValueError("explicit contrast/threshold controls")
        self.contrast_mode=contrast_mode;self.adaptive=adaptive
        self.duty={};self.contrast_audit=[];self.threshold_audit=[]
    def threshold(self,tree,raw,th):
        if not self.grant or not self.adaptive or self.index(tree) is None:return th
        # Causal prior plateau duty only. Eligible positive real afferent
        # branches get at most 12 mV lower threshold, never forced ignition.
        prior=self.duty.get(self.index(tree))
        duty=raw.new_zeros(7) if prior is None else prior.to(raw)
        strength=(raw.clamp_min(0.)/.05).clamp(max=1.)
        lowering=12.*strength*(1.-duty).clamp(0.,1.)
        self.threshold_audit.append(dict(owner=self.index(tree),max_mv=float(lowering.max()),mean_mv=float(lowering.mean())))
        return th-lowering.unsqueeze(1)
    def contrast(self,tree,nonlin,tonic,raw):
        if not self.grant or self.contrast_mode=="off" or self.index(tree) is None:return nonlin
        result=restore_contrast(nonlin,tonic,raw,self.contrast_mode)
        self.contrast_audit.append(dict(owner=self.index(tree),stock_l1=float(nonlin.sum()),actual_l1=float(result.sum()),
                    change=float((nonlin-result).norm()),
                    sum_violation=bool((result.sum(-1)>nonlin.sum(-1)+1e-5).any())))
        return result
    def observe(self,tree,raw,shift,voltage,on,drive,soma):
        super().observe(tree,raw,shift,voltage,on,drive,soma)
        # detached actual previous plateau duty, per native owner
        self.duty[self.index(tree)]=on.detach().float().reshape(-1,7).mean(0)

def empty_memory(model_pin):
    return {"schema":SCHEMA,"model":model_pin,"anchors":{},"episodes":{}}

def validate_memory(state,width,nowners):
    if (type(state) is not dict or set(state)!={"schema","model","anchors","episodes"}
            or state["schema"]!=SCHEMA or not _pin(state["model"])
            or type(state["anchors"]) is not dict or len(state["anchors"])>128
            or type(state["episodes"]) is not dict or len(state["episodes"])>32):
        raise ValueError("invalid bounded native eligibility state")
    for k,v in state["anchors"].items():
        if type(k) is not str or len(k)>40 or not _tensor(v,(width,)):
            raise ValueError("unqualified native anchor")
    for k,v in state["episodes"].items():
        if (not _pin(k) or type(v) is not dict or set(v)!={"role","query","trace"}
                or type(v["role"]) is not int or not 0<=v["role"]<=4
                or not _tensor(v["query"],(64,)) or type(v["trace"]) is not dict
                or any(type(i) is not int or not 0<=i<nowners or type(x) not in (int,float)
                       or not math.isfinite(x) or not 0<=x<=1 for i,x in v["trace"].items())):
            raise ValueError("invalid source-qualified episodic eligibility")
    return state

def _pin(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)
def _tensor(x,shape):
    return isinstance(x,torch.Tensor) and tuple(x.shape)==shape and bool(torch.isfinite(x).all())

class NativeEligibility:
    """Optional data-only state of the actual native SLL, rollback/checkpoint owned.

    Never stores reference responses/target IDs. Episode cue bound to actual
    observed query amplitude and exact model; novel retrieval demands same
    signed type, VSA cosine >= .85 and unique margin >= .15.
    """
    def __init__(self,loop,owners,profile):
        self.loop,self.owners,self.profile=loop,tuple(owners),profile
        profile.validate()
        if len(owners)!=len(loop.moe_cortex.columns) or any(t is not c.dendrite for t,c in zip(owners,loop.moe_cortex.columns)):
            raise ValueError("wrong physical owner")
    def get(self):
        s=getattr(self.loop,STATE,None)
        if s is None:return empty_memory(self.profile.model_pin)
        validate_memory(s,self.loop.d_features,len(self.owners))
        return s if s["model"]==self.profile.model_pin else empty_memory(self.profile.model_pin)
    def recall(self,binding,query,*,allow=True):
        if (not allow or not binding.grant or not self.profile.known[6]
                or binding.profile!=self.profile or binding.owners!=self.owners
                or not _tensor(query,(64,))):return "withheld"
        s=self.get();row=s["episodes"].get(self.profile.source_pin)
        if row is not None:status="exact"
        else:
            role=role_index(self.profile)
            if role==0 or query.norm()<=1e-12:return "abstain"
            candidates=[]
            for k,v in s["episodes"].items():
                if v["role"]!=role or v["query"].norm()<=1e-12:continue
                similarity=float(torch.nn.functional.cosine_similarity(query,v["query"].to(query),dim=0))
                candidates.append((similarity,k,v))
            candidates.sort(key=lambda x:(-x[0],x[1]))
            if not candidates or candidates[0][0]<.85 or (len(candidates)>1 and candidates[0][0]-candidates[1][0]<.15):
                return "abstain"
            row=candidates[0][2];status="similar"
        binding.trace.update({i:min(.5,v) for i,v in row["trace"].items()})
        return status
    def commit(self,*,frame,phase,read,query=None,trace=None):
        # Called only by experiment after successful consumed native update.
        if (frame.loop is not self.loop or not frame.grant or frame.profile!=self.profile
                or not _tensor(read,(self.loop.d_features,)) or read.norm()<=1e-12):
            return False
        s=self.get();anchors=dict(s["anchors"]);episodes=dict(s["episodes"])
        k=f"{role_index(self.profile)}:{min(frame.position,7)}:{phase}"
        if k not in anchors and len(anchors)>=128:return False
        u=read.detach()/read.detach().norm().clamp_min(1e-12)
        old=anchors.get(k);anchors[k]=(u.clone() if old is None else .75*old.to(u)+.25*u).detach()
        if (frame.position==0 and phase==0 and self.profile.known[6]
                and query is not None and _tensor(query,(64,)) and trace and any(trace.values())
                and (self.profile.source_pin in episodes or len(episodes)<32)):
            episodes[self.profile.source_pin]={"role":role_index(self.profile),"query":query.detach().clone(),"trace":dict(trace)}
        candidate={"schema":SCHEMA,"model":self.profile.model_pin,"anchors":anchors,"episodes":episodes}
        validate_memory(candidate,self.loop.d_features,len(self.owners))
        setattr(self.loop,STATE,candidate)
        return True

class PhaseCredit(LocalCredit):
    """Factorable actual local receivers, per-role/position past feature anchors."""
    def __init__(self,*args,frame,memory,factor="full",**kw):
        super().__init__(*args,**kw)
        if factor not in ("full","mesh_off","basal_off","readout_off","D7_off"):
            raise ValueError("explicit receiver factor")
        self.frame=frame;self.memory=memory;self.factor=factor;self.observed_read=None
    def population(self,out,frames,delta):
        if self.factor=="mesh_off":return delta
        return super().population(out,frames,delta)
    def basal(self,tree,delta,x,mask,evidence):
        if self.factor=="basal_off":return delta
        return super().basal(tree,delta,x,mask,evidence)
    def apical(self,tree,delta,evidence):
        if self.factor=="basal_off":return delta
        return super().apical(tree,delta,evidence)
    def readout(self,read):
        if self.out is None:return read
        self.observed_read=read.detach().clone()
        if self.factor=="readout_off" or not self.enabled:return read
        result=read.detach().clone();before=result.clone();used=[]
        key=f"{role_index(self.profile)}:{min(self.frame.position,7)}:{self.phase}"
        # Only strongly interfering earlier *different* role/position/phase
        # observations; never subtract an arbitrary global phase direction.
        for k,old in sorted(self.memory.get()["anchors"].items()):
            if k==key:continue
            u=old.to(read)/old.to(read).norm().clamp_min(1e-12)
            c=result@u
            if abs(float(c))/max(1e-12,float(result.norm()))>.35:
                result=result-.25*c*u;used.append(k)
        # Limit the total deviation to 25% of current feature norm.
        d=result-before
        result=before+d*(.25*before.norm()/d.norm().clamp_min(1e-20)).clamp(max=1.)
        result=result*(before.norm()/result.norm().clamp_min(1e-20)).clamp(max=1.)
        self._record("readout",before,result,competitors=used,position=self.frame.position,role=role_index(self.profile))
        return result
