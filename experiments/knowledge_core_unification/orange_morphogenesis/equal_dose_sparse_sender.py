"""M369 same expected per-column raw conductance norm for unit rich fields.
Native sparse AMPA projection, nonnegative normalized drive, fixed synapse
slots; compare source geometry without arbitrary dose variation. Native
cap remains and actual dose measured.
"""
import math
import torch
from .sparse_basal_source_sender import SparseBasalSourceSender
class EqualDoseSparseSender(SparseBasalSourceSender):
    def drive(self,x):
        d=super().drive(x)
        if x.ndim==1:x=x.unsqueeze(0)
        target=torch.linalg.vector_norm(x,dim=-1,keepdim=True)*self.gain*math.sqrt(self.n/(2*self.width))
        n=torch.linalg.vector_norm(d,dim=-1,keepdim=True);out=(d*target/n.clamp_min(1e-12)).clamp(0.,.5);self.last=out.detach().clone();return out
