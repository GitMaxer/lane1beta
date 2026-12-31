"""One event norm cap on the existing native RMSProp direction."""
import math
import torch

def preview(weights,features,error,gain,rms_state,decay,eps):
    if rms_state is None or not math.isfinite(float(gain)) or gain<0 or not 0<=decay<1 or eps<=0:
        raise ValueError("finite native RMS projector controls")
    x,e=features.to(weights),error.to(weights)
    col_sq=(x.square().sum()/max(1.,float(x.numel())))*e.square()
    nxt=rms_state.detach().clone()
    nxt.mul_(decay).add_(col_sq.to(nxt),alpha=1.-decay)
    e_eff=e/(nxt.to(e).sqrt()+eps)
    a=float(e.norm());b=float(e_eff.norm());xn=float(x.norm())
    if not all(math.isfinite(v) for v in (a,b,xn)):raise ValueError("finite local credit")
    scale=min(1.,a/b) if b>0 else 1.
    return float(gain)*scale,nxt,float(gain)*xn*a,scale
