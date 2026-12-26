"""External-only EOS rank calibration; no inference-time suppression.

Labels are explicit, alternative-aware prefix semantics from the data, not
inferred from a padding token or from the current model prediction.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

UNKNOWN, CONTINUE, STOP = 0, 1, 2


def classify_eos_prefix(answer_ids, acceptable_ids, i):
    answer, alternatives = tuple(answer_ids), tuple(map(tuple, acceptable_ids))
    if type(i) is not int or not 0 <= i <= len(answer) or answer not in alternatives:
        raise ValueError('invalid canonical/acceptable answer prefix')
    compatible = [a for a in alternatives if len(a) >= i and a[:i] == answer[:i]]
    stop, more = any(len(a) == i for a in compatible), any(len(a) > i for a in compatible)
    return UNKNOWN if stop == more else STOP if stop else CONTINUE


def validate_eos_labels(y, labels, eos, *, device=None):
    if (type(eos) is not int or not torch.is_tensor(labels) or labels.dtype != torch.long
            or labels.shape != y.shape or labels.device != y.device
            or (device is not None and labels.device != device)
            or bool(((labels < UNKNOWN) | (labels > STOP)
                     | ((labels == CONTINUE) & (y == eos))
                     | ((labels == STOP) & (y != eos))).any())):
        raise ValueError('EOS class contradicts target or invalid labels')


def _geometry(x,w,y,cl,event,eos,chunk):
    if (x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[0] or x.device != w.device
            or not x.is_floating_point() or not w.is_floating_point() or w.shape[1] < 2
            or type(eos) is not int or not 0 <= eos < w.shape[1] or type(chunk) is not int or chunk < 1
            or y.dtype != torch.long or y.shape != (len(x),) or y.device != x.device
            or event.dtype != torch.bool or event.shape != y.shape or event.device != x.device
            or bool(((y<0)|(y>=w.shape[1])).any())
            or not bool(torch.isfinite(x).all() and torch.isfinite(w).all())):
        raise ValueError('invalid EOS geometry')
    validate_eos_labels(y,cl,eos,device=x.device)


def eos_rank_margin(x,w,y,cl,event,*,eos_column,continue_weight=.1,stop_weight=.05,margin=.1,chunk=4096):
    _geometry(x,w,y,cl,event,eos_column,chunk)
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0
           for v in (continue_weight,stop_weight,margin)):
        raise ValueError('invalid EOS objective')
    z=x.reshape(-1)[:0].sum()+w.reshape(-1)[:0].sum()
    dtype=torch.float64 if x.dtype==torch.float64 or w.dtype==torch.float64 else torch.float32
    with torch.autocast(device_type=x.device.type,enabled=False):
        xx=x.to(dtype); ww=w.to(dtype); e=eos_column
        c=(cl==CONTINUE)&event; s=(cl==STOP)&event
        if continue_weight and bool(c.any()):
            a=xx[c]; gold=(a*ww.T[y[c]]).sum(-1); bad=(a*ww[:,e]).sum(-1)
            z=z+continue_weight*F.relu(margin-gold+bad).mean()
        if stop_weight and bool(s.any()):
            a=xx[s]
            # Bounded chunk traversal selects the exact competing raw column;
            # differentiable gather thereafter, no sampled denominator.
            with torch.no_grad():
                best=a.new_full((len(a),),-torch.inf)
                col=torch.zeros(len(a),dtype=torch.long,device=a.device)
                for start in range(0,ww.shape[1],chunk):
                    end=min(start+chunk,ww.shape[1]); logits=a@ww[:,start:end]
                    if start<=e<end: logits[:,e-start]=-torch.inf
                    val,ix=logits.max(1); better=val>best
                    col=torch.where(better,ix+start,col);best=torch.maximum(best,val)
            gold=(a*ww[:,e]).sum(-1); bad=(a*ww.T[col]).sum(-1)
            z=z+stop_weight*F.relu(margin-gold+bad).mean()
    return z


@torch.no_grad()
def eos_metrics(x,w,y,cl,event,*,eos_column,chunk=4096,rank_cache_bytes=64*1024*1024):
    _geometry(x,w,y,cl,event,eos_column,chunk)
    if type(rank_cache_bytes) is not int or rank_cache_bytes<0:raise ValueError("Invalid EOS rank cache byte budget")
    e=eos_column; original_cl=cl; x=x[event].float(); y=y[event];cl=cl[event];w=w.float();n=len(x)
    stats={'eventful':n,'eventless':len(event)-n,'unknown':int((cl==UNKNOWN).sum()),
           'unknown_total':int((original_cl==UNKNOWN).sum())}
    if not n:
        for c,name in ((CONTINUE,'continue'),(STOP,'stop')):
            stats[name]={'total':int((original_cl==c).sum()),'n':0,'eos_top1':0,'target_correct':0,
                         'mean_eos_p':None,'mean_eos_rank':None,'mean_eos_margin':None,'mean_target_nll':None}
        return stats
    cached=[] if n*w.shape[1]*x.element_size()<=rank_cache_bytes else None
    with torch.autocast(device_type=x.device.type,enabled=False):
        lse=x.new_full((n,),-torch.inf);best=lse.clone();best_non=lse.clone()
        winner=torch.zeros(n,dtype=torch.long,device=x.device);chosen=x.new_zeros(n);ez=x.new_zeros(n)
        for i in range(0,w.shape[1],chunk):
            j=min(i+chunk,w.shape[1]);z=x@w[:,i:j]
            if not bool(torch.isfinite(z).all()): raise ValueError('nonfinite EOS metric logits')
            if cached is not None:cached.append(z)
            lse=torch.logaddexp(lse,z.logsumexp(-1));mx,ix=z.max(-1)
            winner=torch.where(mx>best,ix+i,winner);best=torch.maximum(mx,best)
            inside=(y>=i)&(y<j);selected=z.gather(1,(y-i).clamp(0,j-i-1)[:,None])[:,0]
            chosen=torch.where(inside,selected,chosen)
            if i<=e<j:
                ez=z[:,e-i].clone()
                if cached is not None:z=z.clone()
                z[:,e-i]=-torch.inf
            best_non=torch.maximum(best_non,z.max(1).values)
        rank=torch.ones_like(y)
        for k,i in enumerate(range(0,w.shape[1],chunk)):
            j=min(i+chunk,w.shape[1]);z=cached[k] if cached is not None else x@w[:,i:j];ids=torch.arange(i,j,device=x.device)
            rank+=((z>ez[:,None])|((z==ez[:,None])&(ids<e))).sum(-1)
        for c,name in ((CONTINUE,'continue'),(STOP,'stop')):
            m=cl==c
            def mean(a):return float(a[m].float().mean()) if bool(m.any()) else None
            stats[name]={'total':int((original_cl==c).sum()),'n':int(m.sum()),
                         'eos_top1':int((m&(winner==e)).sum()),'target_correct':int((m&(winner==y)).sum()),
                         'mean_eos_p':mean((ez-lse).exp()),'mean_eos_rank':mean(rank),
                         'mean_eos_margin':mean(ez-best_non),'mean_target_nll':mean(lse-chosen)}
    return stats


@torch.no_grad()
def native_eos_row(token_ids, logits, eos_token_id, *, eventful):
    """Observe raw production logits only; ties follow native argmax order."""
    out={'available':False,'eos_token_id':eos_token_id,'winner_token_id':None,
         'eos_rank':None,'eos_probability':None,'eos_margin':None}
    if not eventful or eos_token_id not in token_ids:
        return out
    if (len(token_ids)!=len(set(token_ids)) or len(token_ids)<2 or logits.shape!=(len(token_ids),)
            or not torch.is_floating_point(logits) or not bool(torch.isfinite(logits).all())):
        raise ValueError('invalid native raw distribution')
    x=logits.detach().to(torch.float64 if logits.dtype==torch.float64 else torch.float32); col=token_ids.index(eos_token_id); eos=x[col]
    indices=torch.arange(len(x),device=x.device)
    other=x.masked_fill(indices==col,-torch.inf).max()
    # use original logits for winner/rank, preserve native ties at original precision
    rank=1+int(((logits>logits[col])|((logits==logits[col])&(indices<col))).sum())
    out.update(available=True,winner_token_id=int(token_ids[int(logits.argmax())]),
               eos_rank=rank,eos_probability=float((eos-x.logsumexp(0)).exp()),eos_margin=float(eos-other))
    return out
