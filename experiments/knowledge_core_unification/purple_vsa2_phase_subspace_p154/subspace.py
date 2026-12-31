"""Bounded training-only SVD residual of causal local eligibility history."""
from collections import deque
from ..purple_vsa2_phase_residual_p149.residual import Residual
class Subspace:
    def __init__(self,mode):
        if mode not in ('stock','mean','pooled','opposite'):raise ValueError('mode')
        self.mode=mode;self.mean=Residual('opposite') if mode=='mean' else None;self.history=deque(maxlen=8);self.by_phase={k:deque(maxlen=8) for k in ('content','eos')};self.records=[];self.counts={'content':0,'eos':0}
    def credit(self,x,phase):
        import torch
        if self.mean is not None:
            y=self.mean.credit(x,phase);self.records.append(dict(self.mean.records[-1],rank=1 if self.mean.records[-1]['applied'] else 0));self.counts[phase]+=1;return y
        other='content' if phase=='eos' else 'eos';past=self.by_phase[other] if self.mode=='opposite' else self.history
        norm=float(x.norm());rank=0;ratio=1.;out=x;used=False
        if self.mode!='stock' and len(past)>=2 and norm>0:
            X=torch.stack(list(past));_,sing,V=torch.linalg.svd(X,full_matrices=False)
            rank=min(3,int((sing>sing[0]*1e-3).sum()))
            if rank:
                basis=V[:rank];z=x-basis.T@(basis@x);ratio=float(z.norm())/norm
                if ratio>=.1:
                    out=z/ratio;used=True;assert abs(float(out.norm())-norm)<=max(1e-6,norm*1e-5)
        self.records.append(dict(phase=phase,previous=len(past),ratio=ratio,rank=rank,applied=used,cos=float(torch.dot(x,out)/(x.norm()*out.norm())) if norm and float(out.norm()) else None))
        self.history.append(x.detach().clone());self.by_phase[phase].append(x.detach().clone());self.counts[phase]+=1
        return out
