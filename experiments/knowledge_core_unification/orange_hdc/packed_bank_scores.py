"""Experimental read-only packed aligned FP32 scores, no native credit hook."""
import torch
from native_flat_scope import require

def packed_scores(read,base,cols,values,width=16,base_scores=None):
    require(type(width)is int and width in (16,32,64) and base.device.type=='cpu'and base.dtype==torch.float32 and base.shape==(516,50257)and base.is_contiguous(),'fixed native dense CPU FP32 geometry')
    require(read.shape==(516,)and read.dtype==base.dtype and read.device==base.device and cols.dtype==torch.int64 and cols.ndim==1 and cols.device==base.device and values.shape==(516,len(cols))and values.dtype==base.dtype and values.device==base.device,'fixed compact absolute columns')
    require(len(cols)<=4096 and (len(cols)==0 or bool(((cols>=0)&(cols<base.shape[1])).all()))and (len(cols)<2 or bool((cols[1:]>cols[:-1]).all())),'ordered unique bounded changed columns')
    if base_scores is None:out=read@base
    else:
        require(base_scores.shape==(50257,)and base_scores.dtype==base.dtype and base_scores.device==base.device,'exact existing base score extent')
        out=base_scores.clone()
    if not len(cols):return out
    n=base.shape[1];last=(n//width)*width;complete=cols<last
    cc=cols[complete];vv=values[:,complete]
    if len(cc):
        blocks=(cc//width).unique(sorted=True);idx=(blocks[:,None]*width+torch.arange(width)[None,:]).flatten()
        w=base[:,idx].contiguous();positions=torch.searchsorted(blocks,cc//width)*width+cc%width;w[:,positions]=vv
        out[cc]=(read@w)[positions]
    if bool((~complete).any()):
        ids=cols[~complete];w=base[:,last:].contiguous().clone();w[:,ids-last]=values[:,~complete]
        out[ids]=(read@w)[ids-last]
    return out
