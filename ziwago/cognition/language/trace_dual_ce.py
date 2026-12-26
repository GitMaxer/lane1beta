"""One vocabulary traversal for raw+temperature full-softmax cross-entropy.

External F1/F0 optimizer only. FP32 log-sum-exp across all real vocabulary
columns (FP64 if either operand uses FP64). No sampled denominator, no
post-native score scaling, no claim of bitwise GEMM reassociation parity.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def _scaled_difference(a,b,scale):
    delta=a-b
    if scale<1.:
        # A finite difference larger than the working dtype can be rescued
        # by a temperature shrink; keep ordinary centered arithmetic otherwise.
        return torch.where(torch.isfinite(delta),delta*scale,a*scale-b*scale)
    return delta*scale


class _DualCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,y,scale,raw_weight,chunk):
        dtype=torch.float64 if x.dtype==torch.float64 or w.dtype==torch.float64 else torch.float32
        if raw_weight<1. and not torch.finfo(dtype).tiny<=scale<=torch.finfo(dtype).max:
            raise ValueError("Temperature outside working precision")
        with torch.autocast(device_type=x.device.type,enabled=False):
            xf=x.to(dtype);maximum=xf.new_full((len(x),),-torch.inf)
            a=maximum.clone();b=a.clone();chosen=xf.new_zeros(len(x))
            finite=torch.ones((),dtype=torch.bool,device=x.device)
            for i in range(0,w.shape[1],chunk):
                j=min(i+chunk,w.shape[1]);z=xf@w[:,i:j].to(dtype)
                finite=finite & torch.isfinite(z).all()
                block_max=z.max(-1).values
                new_max=torch.maximum(maximum,block_max)
                if raw_weight:
                    a=torch.logaddexp(a+(maximum-new_max),((z-block_max[:,None]).logsumexp(1))+(block_max-new_max))
                if raw_weight<1.:
                    scaled=_scaled_difference(z,block_max[:,None],scale)
                    b=torch.logaddexp(b+_scaled_difference(maximum,new_max,scale),
                                      scaled.logsumexp(1)+_scaled_difference(block_max,new_max,scale))
                maximum=new_max
                hit=(y>=i)&(y<j);selected=z.gather(1,(y-i).clamp(0,j-i-1)[:,None])[:,0]
                chosen=torch.where(hit,selected,chosen)
            loss=chosen.new_zeros(len(chosen))
            if raw_weight:loss=loss+raw_weight*(a-(chosen-maximum))
            if raw_weight<1.:loss=loss+(1.-raw_weight)*(b-_scaled_difference(chosen,maximum,scale))
            result=loss.mean()
            if not bool(finite & torch.isfinite(result)):
                raise ValueError("Nonfinite logits or unrepresentable dual CE")
        ctx.save_for_backward(x,w,y,maximum,a,b);ctx.scale=scale;ctx.raw_weight=raw_weight;ctx.chunk=chunk
        return result
    @staticmethod
    def backward(ctx,grad):
        x,w,y,maximum,a,b=ctx.saved_tensors;scale=ctx.scale;r=ctx.raw_weight;dtype=a.dtype
        with torch.autocast(device_type=x.device.type,enabled=False):
            xf=x.to(dtype);gx=torch.zeros_like(xf) if ctx.needs_input_grad[0] else None
            gw=torch.empty_like(w) if ctx.needs_input_grad[1] else None
            norm=grad.to(dtype)/len(x)
            for i in range(0,w.shape[1],ctx.chunk):
                j=min(i+ctx.chunk,w.shape[1]);wc=w[:,i:j].to(dtype);z=xf@wc
                p=torch.zeros_like(z)
                if r:p=p+r*((z-maximum[:,None])-a[:,None]).exp()
                if r<1.:p=p+(1-r)*scale*(_scaled_difference(z,maximum[:,None],scale)-b[:,None]).exp()
                hit=(y>=i)&(y<j);idx=(y-i).clamp(0,j-i-1)
                # Raw-only endpoint must never touch an unused scale.
                coefficient=r if r==1. else r+(1-r)*scale
                p.scatter_add_(1,idx[:,None],(-hit.to(dtype)*coefficient)[:,None])
                p.mul_(norm)
                if gx is not None:gx.add_(p@wc.T)
                if gw is not None:gw[:,i:j]=(xf.T@p).to(w.dtype)
        return None if gx is None else gx.to(x.dtype),gw,None,None,None,None


def dual_temperature_ce(x,w,targets,*,scale,raw_weight,chunk=4096):
    if (x.ndim!=2 or w.ndim!=2 or x.shape[1]!=w.shape[0] or not x.shape[0] or w.shape[1]<2
            or not x.is_floating_point() or not w.is_floating_point() or w.device!=x.device
            or targets.shape!=(len(x),) or targets.dtype!=torch.long or targets.device!=x.device
            or not torch.isfinite(x).all() or not torch.isfinite(w).all()
            or bool(((targets<0)|(targets>=w.shape[1])).any())):
        raise ValueError('Invalid dual CE tensors')
    if (type(scale) not in (int,float) or not math.isfinite(scale) or scale<=0
            or type(raw_weight) not in (int,float) or not math.isfinite(raw_weight) or not 0<=raw_weight<=1
            or type(chunk) is not int or chunk<1):raise ValueError('Invalid temperature/mix/chunk')
    return _DualCE.apply(x,w,targets,float(scale),float(raw_weight),chunk)


def mixed_role_geometry_loss(read,weight,targets,*,valid,eventful,scale,raw_weight,foils,foil_mask,
                             margin=.1,margin_weight=.25,chunk=4096):
    """Mixed raw+scaled full CE and raw hard-negative margin, once per batch.

    The raw role margin is independent of the CE mixing weight:
    `(1-raw_weight)*CE_scaled+raw_weight*CE_raw+margin_weight*margin`.
    This avoids dropping the margin when scale or raw_weight changes.
    """
    from ziwago.cognition.language.trace_role_geometry import _score_inputs, role_geometry_loss
    if type(raw_weight) not in (int,float) or not math.isfinite(raw_weight) or not 0<=raw_weight<=1:
        raise ValueError('Invalid raw CE weight')
    if type(scale) not in (int,float) or not math.isfinite(scale) or scale<=0 or type(chunk) is not int or chunk<1:
        raise ValueError('Invalid temperature/chunk')
    if not raw_weight or scale==1.:
        return role_geometry_loss(read,weight,targets,valid=valid,eventful=eventful,scale=scale,
                  foils=foils,foil_mask=foil_mask,margin=margin,margin_weight=margin_weight,chunk=chunk)
    valid,eventful=_score_inputs(read,weight,targets,valid,eventful)
    if (type(margin) not in (int,float) or not math.isfinite(margin) or margin<0 or type(margin_weight) not in (int,float)
            or not math.isfinite(margin_weight) or margin_weight<0 or foils.shape[:-1]!=targets.shape
            or not foils.shape[-1] or foils.dtype!=torch.long or foils.device!=read.device or foil_mask.shape!=foils.shape
            or foil_mask.dtype!=torch.bool or foil_mask.device!=read.device):raise ValueError('Invalid foil/margin inputs')
    fm=foil_mask&valid[...,None]
    if bool(((foils[fm]<0)|(foils[fm]>=weight.shape[1])).any()) or bool(((foils==targets[...,None])&fm).any()):
        raise ValueError('Foils must be non-target native columns')
    active=valid&eventful
    if not active.any():return read.reshape(-1)[:0].sum()+weight.reshape(-1)[:0].sum()
    x,y=read[active],targets[active];mask=foil_mask[active]
    ce=dual_temperature_ce(x,weight,y,scale=scale,raw_weight=raw_weight,chunk=chunk)
    if margin_weight and mask.any():
        with torch.autocast(device_type=read.device.type,enabled=False):
            dtype=torch.float64 if x.dtype==torch.float64 or weight.dtype==torch.float64 else torch.float32
            wf=weight.to(dtype).T;xf=x.to(dtype)
            f=torch.where(mask,foils[active],torch.zeros_like(foils[active]))
            a=(xf*wf[y]).sum(-1,keepdim=True);b=(xf[:,None,:]*wf[f]).sum(-1)
            ce=ce+margin_weight*F.relu(margin-(a-b))[mask].mean()
    return ce
