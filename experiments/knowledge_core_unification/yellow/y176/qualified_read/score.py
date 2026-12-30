"""Read-only score reuse: callers must independently hold native evaluation/source authority."""
from dataclasses import dataclass
import hashlib,threading
import numpy as np
import torch
from .codec import Binding,upper_norm,valid_sha
from .bank import Bank,task
from .compact import CompactBank
from .certificate import bounds

def req(v,m):
 if not v:raise ValueError(m)

def raw_sha(W):
 return hashlib.sha256(memoryview(W.detach().numpy())).hexdigest()

def stamp(W):
 return (id(W), W.data_ptr(), W._version, tuple(W.shape), W.dtype, W.device)

@dataclass(frozen=True,slots=True)
class ScoreResult:
 read:torch.Tensor
 scores:torch.Tensor
 certificate:dict
 allowed:bool
 exact:bool
 matmuls:int

class CPUScoreLease:
 """Detached scope. Does not grant native permission or arbitrate external writes."""
 def __init__(self,owner,W,ordered_token_ids,revision,epochs,bank):
  req(owner is not None and type(bank)in (Bank,CompactBank) and valid_sha(revision)and type(epochs)is tuple and 0<len(epochs)<=32 and all(type(e)is int and e>=0 for e in epochs),"invalid scoped score owner")
  req(torch.is_tensor(W)and W.ndim==2 and W.shape[0]==516 and 2<=W.shape[1]<=65536 and W.dtype==torch.float32 and W.device.type=="cpu"and W.is_contiguous()and not W.requires_grad,"bounded contiguous CPU FP32 read-only projector")
  req(len(ordered_token_ids)==W.shape[1]and all(type(t)is int and t==i for i,t in enumerate(ordered_token_ids)),"complete ordered vocabulary only")
  req(raw_sha(W)==revision,"actual projector digest mismatch")
  self._owner=owner;self._W=W;self._stamp=stamp(W);self._revision=revision;self._epochs=epochs;self._bank=bank;self._thread=threading.current_thread();self._task=task();self._closed=False
  wn=np.empty(W.shape[1],np.float64)
  for lo in range(0,W.shape[1],4096):
   q=W.detach().numpy()[:,lo:lo+4096].astype(np.float64);req(np.isfinite(q).all(),"nonfinite projector");wn[lo:lo+4096]=upper_norm(q,axis=0)
  wn.setflags(write=False);self._wn=wn
  req(stamp(W)==self._stamp and raw_sha(W)==revision,"projector changed during score lease creation")
 def _local(self):
  return not self._closed and threading.current_thread()is self._thread and task()is self._task
 def _current(self,owner,W,revision,epochs):
  return self._local()and owner is self._owner and W is self._W and revision==self._revision and epochs==self._epochs and stamp(W)==self._stamp
 @torch.no_grad()
 def score(self,owner,W,revision,epochs,binding,base):
  # Must only be called after independent native source FactPermit
  # and read-only execution checks. Storage identity alone not authority.
  if not self._current(owner,W,revision,epochs)or type(binding)is not Binding:return None
  got=self._bank.lookup(owner,revision,epochs,binding)
  if got is None:return None
  req(torch.is_tensor(base)and base.dtype==torch.float32 and base.device.type=="cpu"and base.shape==(516,)and bool(torch.isfinite(base).all()),"finite native read")
  d,err,exact=got;decoded=torch.from_numpy(d.copy());z=base+decoded
  req(bool(torch.isfinite(z).all()),"finite corrected read")
  s=(z@W).detach();req(bool(torch.isfinite(s).all()),"finite scores")
  cert=bounds(base.detach().numpy(),decoded.numpy(),err,z.detach().numpy(),s.numpy(),W.detach().numpy(),self._wn);cert.pop("bound")
  allowed=bool(cert["tight_cert"]or exact)
  if allowed:read=z;scores=s;n=1
  else:read=base;scores=(base@W).detach();n=2
  req(bool(torch.isfinite(scores).all()),"finite accepted scores")
  if not self._current(owner,W,revision,epochs):return None
  return ScoreResult(read,scores,cert,allowed,exact,n)
 def close(self):
  req(self._local(),"foreign or expired score lease")
  W=self._W
  valid=stamp(W)==self._stamp and raw_sha(W)==self._revision
  self._closed=True;self._W=None;self._wn=None;self._bank=None;self._owner=None
  req(valid,"projector revision changed during lease")
