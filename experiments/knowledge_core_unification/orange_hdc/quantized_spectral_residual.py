"""Research-only rank2 quantization with stored per-block absolute error envelopes."""
import torch
MODES=('fp32','fp16','int8_row','int8_block','int4_block')
def build(C,mode):
    if C.dtype!=torch.float64 or C.ndim!=2 or len(C)!=4 or not torch.isfinite(C).all() or mode not in MODES:raise ValueError('finite rank4 residual')
    T=C[:2].contiguous();V=T.shape[1];width=256 if mode.endswith('_block') else V
    omitted=C[2:].abs().amax(dim=1);scales=[];errors=[];chunks=[]
    for a in range(0,V,width):
        z=T[:,a:a+width]
        if mode in ('fp32','fp16'):
            q=z.to(torch.float32 if mode=='fp32'else torch.float16);r=q.double();chunks.append(q.contiguous())
        else:
            lim=7 if mode=='int4_block'else 127
            scale=z.abs().amax(dim=1)/lim;scale=torch.where(scale==0,torch.ones_like(scale),scale);qi=(z/scale[:,None]).round().clamp(-lim,lim).to(torch.int8)
            scales.append(scale);r=qi.double()*scale[:,None]
            if mode=='int4_block':
                v=(qi.to(torch.int16)+7).to(torch.uint8)
                if v.shape[1]%2:v=torch.cat((v,torch.zeros((2,1),dtype=torch.uint8)),dim=1)
                chunks.append((v[:,::2]|(v[:,1::2]<<4)).contiguous())
            else:chunks.append(qi.contiguous())
        errors.append((z-r).abs().amax(dim=1))
    err=torch.stack(errors,dim=1);sc=torch.stack(scales,dim=1)if scales else torch.empty(0,dtype=torch.float64)
    size=sum(q.numel()*q.element_size()for q in chunks)+err.numel()*8+sc.numel()*8+omitted.numel()*8
    return dict(mode=mode,width=width,V=V,chunks=chunks,scales=sc,errors=err,omitted=omitted,bytes=size,max_abs=float(C.abs().max()))
def decode(model):
    rows=[]
    for i,q in enumerate(model['chunks']):
        n=min(model['width'],model['V']-i*model['width'])
        if model['mode']=='int4_block':
            lo=q&15;hi=q>>4;v=torch.stack((lo,hi),dim=-1).reshape(2,-1)[:,:n].to(torch.int16)-7
            if (v>7).any():raise ValueError('invalid packed int4')
            r=v.double()*model['scales'][:,i,None]
        elif model['mode'].startswith('int8'):r=q.double()*model['scales'][:,i,None]
        else:r=q.double()
        rows.append(r)
    return torch.cat(rows,dim=1)
def evaluate(base,h,model,decoded=None):
    if base.dtype!=torch.float64 or h.dtype!=torch.float64 or len(h)!=4 or len(base)!=model['V'] or not torch.isfinite(base).all() or not torch.isfinite(h).all():raise ValueError('finite shape')
    C=decode(model)if decoded is None else decoded
    q=base+h[:2]@C
    om=float(h[2:].abs()@model['omitted'])
    qerr=(h[:2].abs()@model['errors']).repeat_interleave(model['width'])[:len(base)]
    eps=64*torch.finfo(torch.float64).eps*(float(base.abs().max())+float(h.abs().sum())*model['max_abs']+1.)
    err=qerr+om+eps;win=int(q.argmax());upper=q+err;upper[win]=-torch.inf;gap=float(q[win]-err[win]-upper.max())
    return q,err,dict(winner=win,certified=gap>0,cert_margin=gap,omitted_bound=om+eps,max_bound=float(err.max()))
