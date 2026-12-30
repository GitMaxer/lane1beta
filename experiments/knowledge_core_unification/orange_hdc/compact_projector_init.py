"""Exact fold of current actual 2048-bin SDR code rows into SLL initial columns."""
import numpy as np
import torch
from fast_compact_tdr import FastTDRWindow
from osc_recognition import require

@torch.no_grad()
def folded_columns(window,encoder,feature_dim=516,batched=False):
 require(type(window)is FastTDRWindow and type(feature_dim)is int and feature_dim>=384 and type(batched)is bool,'bounded compact SLL initializer');window._check(encoder);require(encoder.n_modules==8 and encoder.bins_per_module==256 and encoder.n_sdr==2048,'exact native VSA geometry');r=window.index._sdr_bits;n=len(r);off=r.offset.astype(np.int64);rows=np.repeat(np.arange(n,dtype=np.int32),np.diff(off));cols=(r.data%256).astype(np.int32);counts=np.zeros((n,256),dtype=np.uint8);np.add.at(counts,(rows,cols),1);require(np.max(counts)<=8 and np.all(counts.sum(axis=1)>0),'exact fold counts');z=torch.from_numpy(counts).to(torch.float32);out=torch.zeros((n,feature_dim),dtype=torch.float32)
 if batched:
  norm=z.norm(dim=1,keepdim=True);out[:,128:384]=z*(1./norm)
 else:
  for i,q in enumerate(z):out[i,128:384]=q*(1./q.norm())
 w=out.T.contiguous();window._check(encoder);return w
