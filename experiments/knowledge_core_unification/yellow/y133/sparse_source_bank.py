"""Actual source-apical delta storage and exact sparse represented score."""
import torch
from ziwago.organism.trainer_handoff import data_sha256

def req(v,m):
 if not v:raise ValueError(m)
class SparseSourceBank:
 def __init__(self,base,vocab):
  req(base.ndim==2 and base.dtype==torch.float32 and len(vocab)<=base.shape[1]and len(set(vocab))==len(vocab)>0 and torch.isfinite(base).all(),"bounded actual base and vocabulary")
  self.base=base.detach().clone();self.vocab=tuple(vocab);self.rows={};self.delta={};self.last=data_sha256(base)
 def append(self,sid,before,after):
  req(type(sid)is int and sid not in self.rows and before.shape==after.shape==self.base.shape and before.dtype==after.dtype==self.base.dtype and data_sha256(before)==self.last,"exact actual source callback matrix chain")
  indices=torch.nonzero((before!=after).any(1),as_tuple=False).flatten()
  req(0<len(indices)<=128,"bounded actual source sparse delta")
  b=before.index_select(0,indices);a=after.index_select(0,indices)
  self.rows[sid]=indices.detach().clone();self.delta[sid]=(a.double()-b.double()).detach().clone();self.last=data_sha256(after)
  return indices,b,a
 def verify(self,actual):
  W=self.base.double()
  for sid in self.rows:W.index_add_(0,self.rows[sid],self.delta[sid])
  req(data_sha256(actual)==self.last and torch.equal(W.to(self.base),actual),"exact telescoping actual global matrix")
  return self.last
 def score(self,sid,code,gain,scale=1.):
  req(sid in self.rows and code.shape==(self.base.shape[0],)and code.dtype==torch.float32 and torch.isfinite(code).all() and gain>0 and scale>=0,"actual scoped sparse source cue")
  rows=torch.nonzero(code,as_tuple=False).flatten();req(0<len(rows)<=64,"bounded actual code rows")
  n=len(self.vocab);sub=self.base[:, :n].index_select(0,rows)
  src=self.rows[sid];delta=self.delta[sid];at=torch.searchsorted(src,rows);safe=at.clamp(max=len(src)-1);keep=(at<len(src))&(src[safe]==rows)
  if keep.any():
   sub[keep]=(sub[keep].double()+float(scale)*delta[safe[keep],:n]).to(sub)
  # Same gathered row order, exact FP32 cast and native dot operator.
  return float(gain)*(code.index_select(0,rows)@sub),rows,int(keep.sum())
 def bytes(self):
  return sum(t.numel()*t.element_size()for t in self.rows.values())+sum(t.numel()*t.element_size()for t in self.delta.values())
