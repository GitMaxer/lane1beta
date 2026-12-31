"""Bounded physical somatic transfer, fit only from native D1-D7 responses.

The native DendriticTree.step still owns branch dynamics, plateau, BAC and
apical/chemical threshold state. The experimental hook replaces only its
returned basal conductance before the existing actual neuron/MESH step.
No token/label or memory code enters this function. Diagnostic calibration
is not native long-term learning; never enable on a live organism.
"""
from dataclasses import dataclass
from contextlib import contextmanager
from hashlib import sha256
import numpy as np
import torch

# Fit-panel RMS match only; closed-loop realized displacement is not matched.
MATCH_RTOL=1e-6
MATCH_ATOL=1e-8

def freeze(x):
    a=np.ascontiguousarray(x,dtype='<f8')
    if not np.isfinite(a).all():raise ValueError('finite calibration only')
    return np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape)
@dataclass(frozen=True)
class Transfer:
    branch_ref:np.ndarray  # [N,7]
    stock_ref:np.ndarray   # [N]
    scales:np.ndarray      # [7]
    alpha:np.ndarray       # [N,7]
    contrast_scale:float
    affine_scale:float
    amplitude:float=.35
    def __post_init__(self):
        for k in ('branch_ref','stock_ref','scales','alpha'):object.__setattr__(self,k,freeze(getattr(self,k)))
        if self.branch_ref.shape!=self.alpha.shape or self.alpha.ndim!=2 or self.alpha.shape[1]!=7 or self.stock_ref.shape!=(len(self.alpha),) or self.scales.shape!=(7,):raise ValueError('shape')
        if len(self.alpha)==0 or not np.isfinite(self.alpha.sum(1)).all() or np.any(self.alpha<=0) or np.any((self.scales<.25)|(self.scales>4)) or np.any((self.stock_ref<0)|(self.stock_ref>8)) or not all(np.isfinite(v) and v>0 for v in (self.contrast_scale,self.affine_scale,self.amplitude)) or self.amplitude>.5:raise ValueError('bounded transfer')
    @property
    def pin(self):
        return sha256(b''.join(x.tobytes() for x in (self.branch_ref,self.stock_ref,self.scales,self.alpha,np.array([self.contrast_scale,self.affine_scale,self.amplitude],dtype='<f8')))).hexdigest()

def compile_transfer(branch,stock,alpha,amplitude=.35):
    """Fit-only physical samples; no sense labels and no held rows.
    Match common-mode reference and output RMS on the same fit panel.
    Pre-somatic residual branch scaling is clipped and alpha mass preserved.
    """
    branch=np.asarray(branch,float);stock=np.asarray(stock,float);alpha=np.asarray(alpha,float)
    if branch.ndim!=3 or branch.shape[1:]!=alpha.shape or stock.shape!=branch.shape[:2] or len(stock)<8 or not all(np.isfinite(v).all() for v in (branch,stock,alpha)):raise ValueError('physical fit samples')
    if any((branch.shape[1]==0,np.any(alpha<=0),np.any(stock<0),np.any(stock>8),not np.isfinite(alpha.sum(1)).all(),type(amplitude) not in (int,float),not 0<amplitude<=.5)):
        raise ValueError('nonphysical calibration values')
    ref=branch.mean(0);sr=stock.mean(0)
    std=np.sqrt(np.mean((branch-ref)**2,axis=(0,1)))
    scales=np.clip(np.median(std+1e-6)/(std+1e-6),.25,4.)
    weights=alpha*scales;weights*=alpha.sum(1,keepdims=True)/weights.sum(1,keepdims=True)
    resid=np.sum((branch-ref)*weights,axis=-1)
    raw=stock-sr
    # Match fit output displacement RMS under a bounded tanh, not an
    # unbounded gain: floor denominator for max physical amplification.
    cs=max(float(np.sqrt(np.mean(resid**2))),1e-4)
    head=np.minimum(amplitude,np.minimum(sr,8-sr))
    target=float(np.sqrt(np.mean((head*np.tanh(resid/cs))**2)))
    lo,hi=1e-4,max(float(np.sqrt(np.mean(raw**2)))*100,1.)
    def rms(den):return float(np.sqrt(np.mean((head*np.tanh(raw/den))**2)))
    tolerance=MATCH_ATOL+MATCH_RTOL*abs(target)
    upper,lower=rms(lo),rms(hi)
    if not all(np.isfinite(v) for v in (target,upper,lower)) or target>upper+tolerance or target<lower-tolerance:
        raise ValueError('postgain fit RMS unmatchable under bounded denominator')
    # The same bounded interval and fixed 40 iterations as the donor. If
    # bisection cannot match its stated comparator, do not report parity.
    for _ in range(40):
        mid=(lo+hi)/2
        if rms(mid)>target:lo=mid
        else:hi=mid
    if abs(rms(hi)-target)>tolerance:
        raise ValueError('postgain fit RMS match not established')
    return Transfer(ref,sr,scales,alpha,cs,hi,amplitude)

def apply(t,branch,stock,alpha,mode,ablate=None):
    if mode not in ('contrast','postgain'):raise ValueError('mode')
    if branch.ndim!=3 or branch.shape[1:]!=t.alpha.shape or stock.shape!=branch.shape[:2] or alpha.shape!=t.alpha.shape:raise ValueError('physical dimensions')
    z=lambda a:torch.tensor(a,device=branch.device,dtype=branch.dtype)
    if not (torch.isfinite(branch).all() and torch.isfinite(stock).all() and torch.isfinite(alpha).all()) or bool((stock<0).any()) or bool((stock>8).any()):
        raise ValueError('finite bounded physical inputs')
    if not torch.allclose(alpha,z(t.alpha),rtol=0,atol=1e-7):raise ValueError('stale alpha calibration')
    ref=z(t.stock_ref);head=torch.minimum(torch.full_like(ref,t.amplitude),torch.minimum(ref,8-ref))
    if mode=='postgain':
        if ablate is not None:raise ValueError('unsupported ablation')
        residual=stock-ref;den=t.affine_scale
    else:
        w=alpha*z(t.scales)
        w=w*alpha.sum(-1,keepdim=True)/w.sum(-1,keepdim=True)
        if ablate is not None:
            if type(ablate) is not int or not 0<=ablate<7:raise ValueError('D1..D7')
            # Remove only this branch's signed contrast, preserving tonic.
            w=w.clone();w[:,ablate]=0.
        residual=((branch-z(t.branch_ref))*w).sum(-1);den=t.contrast_scale
    if not torch.isfinite(residual).all():raise ValueError('nonfinite transfer residual')
    result=ref+head*torch.tanh(residual/den)
    if not torch.isfinite(result).all() or bool((result<0).any()) or bool((result>8).any()):raise RuntimeError('invalid native conductance')
    return result

@contextmanager
def physical_hook(core,mode,policies=None,ablate=None):
    """Scope-limited hook on actual native method, no persistent API change.
    Caller MUST restore full runtime/RNG and must have native learning disabled.
    """
    from ziwago.core.dendrite import DendriticTree
    if mode not in ('native','centered','contrast','postgain'):raise ValueError('mode')
    if any((core.learning_enabled,core.life.learning_enabled,core.spiking_language_loop.learning_enabled,core.online_learning_enabled,core.dialogue_writes_enabled)):raise RuntimeError('experimental inference only')
    cols=tuple(c.dendrite for c in core.moe_cortex.columns);ids={id(d):i for i,d in enumerate(cols)}
    if mode in ('contrast','postgain') and (policies is None or len(policies)!=len(cols)):raise ValueError('per-column calibration')
    original=DendriticTree.step;records=[]
    sentinel=object();old=[getattr(d,'center_basal_drive',sentinel) for d in cols]
    if getattr(original,'_hmce7_hook',False):raise RuntimeError('nested native hook')
    def step(d,*args,**kwargs):
        ix=ids.get(id(d))
        if ix is None:return original(d,*args,**kwargs)
        stock=original(d,*args,**kwargs)
        b=d._last_branch_act
        out=apply(policies[ix],b,stock,d.alpha,mode,ablate) if mode in ('contrast','postgain') else stock
        if mode in ('contrast','postgain'):
            d._last_somatic_pred=torch.sigmoid((out-2.)*.8)
        def arr(x):return x.detach().float().cpu().contiguous().numpy().copy()
        records.append(dict(column=ix,branch=arr(b),voltage=arr(d.branch_v),stock=arr(stock),sent=arr(out),plateau=arr(d._last_on),alpha=arr(d.alpha)))
        return out
    step._hmce7_hook=True
    try:
        # Keep the existing opt-in centered law as an independent control.
        for d in cols:
            if mode=='centered':d.center_basal_drive=True
            elif getattr(d,'center_basal_drive',False):raise RuntimeError('baseline unexpectedly centered')
        DendriticTree.step=step
        yield records
    finally:
        DendriticTree.step=original
        for d,o in zip(cols,old):
            if o is sentinel:
                if hasattr(d,'center_basal_drive'):delattr(d,'center_basal_drive')
            else:d.center_basal_drive=o
