"""Equal-dwell vectorized source-clock projection; exact discrete event gate."""
import torch
import torch.nn.functional as F

@torch.no_grad()
def source_clock_batch(activity,sources,ff,spike,ticks,E,T):
    if activity.ndim!=3:raise ValueError('batched real frame')
    b,t,p=activity.shape;z=ff.shape[2];h=E.shape[1]
    if not b or not t or sources.shape!=activity.shape or sources.dtype not in (torch.int32,torch.int64) or ff.shape!=(b,t,z,64) or spike.shape!=(b,t,z,p) or ticks.shape!=(b,t) or ticks.dtype not in (torch.int32,torch.int64) or tuple(E.shape)!=(p,h) or tuple(T.shape)!=(h,128) or not bool((ticks[:,1:]>ticks[:,:-1]).all()):raise ValueError('ordered real packet')
    winners=sources>=0;legal=(sources>=-2)&(sources<z);idx=sources.long().clamp(0,z-1);fired=(spike>0).any(-1).gather(2,idx)
    if not bool(legal.all()&(~winners|fired).all()&(activity>=0).all()&torch.isfinite(activity).all()&torch.isfinite(ff).all()&torch.isfinite(spike).all()&torch.isfinite(E).all()&torch.isfinite(T).all()):raise ValueError('invalid same-tick source')
    ids=torch.arange(z*64,device=E.device).reshape(z,64)%len(E);basis=E[ids];pre=torch.einsum('btzi,zih->btzh',ff.to(E),basis);weighted=activity.to(E)[...,None]*winners[...,None]*E[None,None,:,:];zone=E.new_zeros(b,t,z,h).scatter_add_(2,idx[...,None].expand(b,t,p,h),weighted);bound=(pre*zone).sum(2);code=bound@T[:,:64];elapsed=(ticks-ticks[:,:1]).to(E);instant=(1+elapsed).reciprocal();raw=torch.cat(((code*instant[...,None]).sum(1),(code*(1-instant[...,None])).sum(1)),dim=1);return F.normalize(raw,dim=1)
