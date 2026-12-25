"""Opt-in causal prompt geometry research only; no runtime/decoder changes."""
from __future__ import annotations
import hashlib, json, math
import torch

_VERSION = 'lane1-order-trace-v1'

def _config(alpha, taus):
    if type(alpha) not in (int,float) or not math.isfinite(alpha) or not 0 <= alpha <= .5:
        raise ValueError('alpha must be finite in [0,.5]')
    if not isinstance(taus,(tuple,list)) or not 1 <= len(taus) <= 8 or any(type(t) not in (int,float) or not math.isfinite(t) or not .1 <= t <= 1e5 for t in taus):
        raise ValueError('invalid time constants')
    return {'version':_VERSION,'alpha':float(alpha),'taus':[float(t) for t in taus],'rotation':'roll(7*(k+1)), alternating signs by k+coordinate','aggregation':'unit traces, arithmetic mean; preserve legacy norm'}

def order_trace_receipt(source_sha256, *, alpha=0., taus=(4.,16.,64.)):
    if not isinstance(source_sha256,str) or len(source_sha256)!=64 or any(c not in '0123456789abcdef' for c in source_sha256):
        raise ValueError('exact lowercase source SHA256 required')
    spec=_config(alpha,taus)
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return {'source_sha256':source_sha256,'operator_sha256':digest,'spec':spec}

def ordered_prompt_geometry(legacy, token_vectors, *, alpha=0., taus=(4.,16.,64.), valid=None):
    """One [D] pre-transmission native query and [T,D] causal input rows.
    valid=False skips transitions entirely (padding is not a physical event).
    Returned query is same dtype/device/norm, except a zero legacy stays zero.
    No uniqueness/injectivity claim; default returns original tensor exactly.
    """
    cfg=_config(alpha,taus)
    if not (torch.is_tensor(legacy) and torch.is_tensor(token_vectors) and legacy.ndim==1 and legacy.numel()>0 and token_vectors.ndim==2 and token_vectors.shape[1]==legacy.numel() and legacy.dtype in (torch.float32,torch.float64) and token_vectors.dtype==legacy.dtype and token_vectors.device==legacy.device):
        raise ValueError('incompatible geometry')
    if valid is None: valid=torch.ones(len(token_vectors),dtype=torch.bool,device=legacy.device)
    if not torch.is_tensor(valid) or valid.dtype!=torch.bool or valid.shape!=(len(token_vectors),) or valid.device!=legacy.device:
        raise ValueError('invalid mask')
    if not bool(torch.isfinite(legacy).all() and torch.isfinite(token_vectors).all()): raise ValueError('nonfinite vectors')
    if not alpha or not bool(valid.any()): return legacy
    q=legacy.to(torch.float64); rows=token_vectors[valid].to(torch.float64); qnorm=q.norm()
    if not bool(torch.isfinite(qnorm)): raise ValueError('invalid native scale')
    if not bool(qnorm>0): return legacy
    norms=rows.norm(dim=-1,keepdim=True)
    if not bool(torch.isfinite(norms).all()): raise ValueError('invalid token scale')
    rows=rows / torch.where(norms>0,norms,torch.ones_like(norms))
    traces=[]; idx=torch.arange(q.numel(),device=q.device)
    for k,tau in enumerate(cfg['taus']):
        a=math.exp(-1./tau); s=torch.zeros_like(q)
        for row in rows: s=a*s+(1.-a)*row
        n=s.norm(); s=s / torch.where(n>0,n,torch.ones_like(n))
        signs=(1-2*((idx+k)%2)).to(q)
        traces.append(torch.roll(s,7*(k+1))*signs)
    residual=torch.stack(traces).mean(0)
    direction=q/qnorm+float(alpha)*residual
    result=((direction/direction.norm())*qnorm).to(legacy.dtype)
    if not bool(torch.isfinite(result).all()): raise ValueError('nonfinite output')
    return result

def cue_geometry(cues):
    """Read-only summary of actually supplied cue vectors (not changing gains)."""
    if not torch.is_tensor(cues) or cues.ndim!=2 or not cues.shape[0] or not cues.shape[1] or cues.dtype not in (torch.float32,torch.float64) or not bool(torch.isfinite(cues).all()): raise ValueError('invalid cues')
    x=cues.to(torch.float64); norms=x.norm(dim=-1); total=norms.sum()
    if not bool(torch.isfinite(total)): raise ValueError('invalid cue scale')
    normalized=x/torch.where(norms>0,norms,torch.ones_like(norms))[:,None]
    gram=(normalized@normalized.T).clamp(-1,1)
    return {'active_count':int((norms>0).sum()),'norms':norms.detach().cpu().tolist(),'pairwise_cosine':gram.detach().cpu().tolist(),'cancellation_ratio':float((x.sum(0).norm()/total).clamp(0,1)) if bool(total>0) else None}
