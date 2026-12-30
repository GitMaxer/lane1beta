"""Exact small-integer norm-group initializer candidate; CPU fixed source."""
import numpy as np
import torch
from fast_compact_tdr import FastTDRWindow
from osc_recognition import require
@torch.no_grad()
def lookup_fold(window,encoder,feature_dim=516):
    require(type(window)is FastTDRWindow and type(feature_dim)is int and feature_dim>=384,'bounded exact source fold')
    window._check(encoder);require(encoder.n_modules==8 and encoder.bins_per_module==256 and encoder.n_sdr==2048,'exact native VSA geometry')
    r=window.index._sdr_bits;n=len(r);off=r.offset.astype(np.int64);rows=np.repeat(np.arange(n,dtype=np.int32),np.diff(off));cols=(r.data%256).astype(np.int32)
    counts=np.zeros((n,256),dtype=np.uint8);np.add.at(counts,(rows,cols),1)
    require(np.max(counts)<=8 and np.all(counts.sum(axis=1)>0),'exact bounded integer fold counts')
    sq=(counts.astype(np.int32)**2).sum(1);levels,first,inverse=np.unique(sq,return_index=True,return_inverse=True)
    require(np.all((levels>0)&(levels<2**24)),'exact finite integer norm squared')
    z=torch.from_numpy(counts).to(torch.float32)
    scale=torch.stack([1./z[int(i)].norm()for i in first]);out=torch.zeros((n,feature_dim),dtype=torch.float32)
    out[:,128:384]=z*scale[torch.from_numpy(inverse).long(),None]
    w=out.T.contiguous();window._check(encoder);return w,len(levels)
