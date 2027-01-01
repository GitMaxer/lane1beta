"""Detached exact-score candidate for zero-outside native initial projector."""
import torch
from native_flat_scope import require
def compact(base):
    require(type(base)is torch.Tensor and base.dtype==torch.float32 and base.device.type=='cpu'and base.shape==(516,50257)and base.is_contiguous(),'fixed native initial geometry')
    require(not bool(base[:128].view(torch.int32).any())and not bool(base[384:].view(torch.int32).any()),'exact positive zero outside transition rows')
    return base[128:384].contiguous().clone()
def validate(read,v):
    require(read.shape==(516,)and read.dtype==torch.float32 and read.device.type=='cpu'and v.shape==(256,50257)and v.dtype==read.dtype and v.device==read.device and v.is_contiguous(),'fixed CPU compact native geometry')
def base_scores(read,v):
    validate(read,v);return read[128:384]@v
def block(read,v,ids):
    w=torch.zeros((516,len(ids)),dtype=v.dtype);w[128:384]=v[:,ids]
    return w
def tiled(read,v,width=512):
    validate(read,v);require(type(width)is int and width in(16,32,64,128,256,512,1024,2048,4096),'fixed aligned tile')
    out=torch.empty(50257,dtype=v.dtype)
    for begin in range(0,50257,width):
        end=min(begin+width,50257);w=torch.zeros((516,end-begin),dtype=v.dtype)
        w[128:384]=v[:,begin:end];out[begin:end]=read@w
    return out
def private_scores(read,v,cols,values,width=16):
    validate(read,v);require(type(width)is int and width in (16,32,64)and cols.dtype==torch.int64 and cols.ndim==1 and cols.device.type=='cpu'and values.shape==(516,len(cols))and values.dtype==v.dtype and values.device==v.device and len(cols)<=4096 and (len(cols)==0 or bool(((cols>=0)&(cols<50257)).all())) and (len(cols)<2 or bool((cols[1:]>cols[:-1]).all())),'ordered bounded absolute native columns')
    out=base_scores(read,v)
    if not len(cols):return out
    last=(50257//width)*width;complete=cols<last;cc=cols[complete];vv=values[:,complete]
    if len(cc):
        blocks=(cc//width).unique(sorted=True);idx=(blocks[:,None]*width+torch.arange(width)[None,:]).flatten();w=block(read,v,idx);p=torch.searchsorted(blocks,cc//width)*width+cc%width;w[:,p]=vv;out[cc]=(read@w)[p]
    if bool((~complete).any()):
        ids=cols[~complete];w=torch.zeros((516,50257-last),dtype=v.dtype);w[128:384]=v[:,last:];w[:,ids-last]=values[:,~complete];out[ids]=(read@w)[ids-last]
    return out
