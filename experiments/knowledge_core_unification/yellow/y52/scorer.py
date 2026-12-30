"""Detached immutable numeric-bank IDF read plans. No source authority."""
import hashlib
from full_bank import bank_digest
import torch
import torch.nn.functional as F
def req(v,m):
    if not v:raise ValueError(m)
class Plan:
    def __init__(self,P,S,A,U):
        req(P.ndim==2 and P.shape[1]==64 and S.shape==(len(P),2048)and A.shape==(len(P),)and U.shape==(2048,)and len(P)>0 and all(t.device.type=="cpu"and t.dtype==torch.float32 and bool(torch.isfinite(t).all())for t in (P,S,A,U))and bool((U>0).all()),"bounded actual immutable CPU bank")
        # No mutable owner, just an independently copied and sealed numeric snapshot.
        self.P,self.S,self.A,self.U=(t.detach().clone().contiguous() for t in (P,S,A,U))
        self.fingerprint=bank_digest(self.P.numpy(),self.S.numpy(),self.A.numpy(),self.U.numpy())
        self.idf=1./torch.sqrt(self.U);self.weighted=self.S*self.idf
        self.norm=self.weighted.norm(p=2,dim=1).clamp(min=1e-8)
        self.salience=1.+.15*torch.tanh(self.A-1.)
        width=int(torch.count_nonzero(self.weighted,dim=1).max())
        self.indices=torch.zeros((len(P),width),dtype=torch.long)
        self.values=torch.zeros((len(P),width),dtype=torch.float32)
        for i,row in enumerate(self.weighted):
            nz=torch.nonzero(row,as_tuple=False).flatten();self.indices[i,:len(nz)]=nz;self.values[i,:len(nz)]=row[nz]
    def validate_closed_batch(self,expected_digest):
        # Called at owner-pinned closed batch boundaries; not a new source
        # lease or permission. Hash exact raw snapshot and independently
        # reconstruct all cache components, including row weights/norm.
        req(expected_digest==self.fingerprint==bank_digest(self.P.numpy(),self.S.numpy(),self.A.numpy(),self.U.numpy()),"stale numeric bank snapshot")
        idf=1./torch.sqrt(self.U);weighted=self.S*idf
        req(torch.equal(idf,self.idf)and torch.equal(weighted,self.weighted)and torch.equal(weighted.norm(p=2,dim=1).clamp(min=1e-8),self.norm)and torch.equal(1.+.15*torch.tanh(self.A-1.),self.salience),"changed derived numeric cache")
        return True
    def score(self,q,sdr,recent=None,mode="dense_cache",eligible=None):
        req(mode in ("dense_cache","sparse32","sparse64")and q.shape==(64,)and sdr.shape==(2048,),"native query geometry")
        ids=torch.arange(len(self.P))if eligible is None else torch.tensor(eligible,dtype=torch.long)
        req(ids.numel()>0 and len(set(ids.tolist()))==len(ids)and bool(((ids>=0)&(ids<len(self.P))).all()),"explicit numeric row inventory only")
        allrows=eligible is None;P=self.P if allrows else self.P.index_select(0,ids)
        qn=F.normalize(q,p=2,dim=0);cos=(P@qn).clamp(min=0.)
        qw=F.normalize(sdr*self.idf+1e-8,p=2,dim=0)
        if mode=="dense_cache":
            W=self.weighted if allrows else self.weighted.index_select(0,ids);dot=W@qw
        else:
            ix=self.indices if allrows else self.indices.index_select(0,ids);v=self.values if allrows else self.values.index_select(0,ids)
            if mode=="sparse32":dot=(v*qw[ix]).sum(dim=1)
            else:dot=(v.double()*qw[ix].double()).sum(dim=1).float()
        norm=self.norm if allrows else self.norm.index_select(0,ids);drive=dot/norm
        raw=drive>.0125;drive=torch.where(cos>.01,drive,torch.zeros_like(drive))
        relevance=cos*(.30+.25*(drive>.0125).float())+.60*drive
        sal=self.salience if allrows else self.salience.index_select(0,ids);scores=relevance*sal
        if recent:
            for rp in recent[-3:]:
                rec=(P@F.normalize(rp,p=2,dim=0))>.92
                scores=torch.where(rec&(drive<.155),scores*.45,scores)
        v,i=torch.topk(scores,k=min(3,len(scores)))
        return dict(scores=scores,raw=raw,drive=drive,top_ids=ids[i],top_scores=v,no_match=bool(v[0]<.12),execution_permitted=False)
