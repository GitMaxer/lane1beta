"""Detached source-scoped actual CA3 writer arithmetic on disposable isolated tensors.
No live owner, token target/response data or default runtime hook. Source IDs
and byte spans are declared by a trusted fixture, not external authentication.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np
import torch
from pole_witness import PoleLedger,Decision,binding,vector
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
import ziwago.cognition.language.parts.banks as banks_source
import ziwago.cognition.language.parts.readout_math as math_source
PINS={banks_source.__file__:'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294',math_source.__file__:'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f'}
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in PINS.items())
@dataclass(frozen=True)
class SourceSpan:
 scope:str
 occurrence:str
 event:str
 group:str
 raw:bytes
 literal:str
 start:int
 end:int
 def bytes_for(self,proof,scope):
  if scope!=self.scope or type(self.raw)is not bytes or len(self.raw)>65536 or type(self.literal)is not str or type(self.start)is not int or type(self.end)is not int or not 0<=self.start<self.end<=len(self.raw):raise ValueError('invalid source span')
  b=self.raw[self.start:self.end]
  if b.decode('utf-8','strict')!=self.literal or not any(o==self.occurrence and r[0]==self.group and r[3]==self.event for o,r in proof):raise ValueError('unbound source span')
  return list(b) # explicit source-byte IDs, NOT BPE or response IDs
class Bank:
 """Only exact four tensors touched by actual CA3 writer; isolated fixture."""
 def __init__(self):
  self.w_ca3_attractors=torch.empty((0,64),dtype=torch.float32);self.w_ca3_sdr=torch.empty((0,2048),dtype=torch.float32);self.w_ca3_salience=torch.empty(0,dtype=torch.float32);self.sdr_column_usage=torch.zeros(2048,dtype=torch.float32)
 def _compute_cortical_sdr2048(self,ids,normalize=True):return ReadoutMath.compute_cortical_sdr2048(ids,normalize)
 def clone(self,rows=None):
  q=Bank();idx=slice(None)if rows is None else rows
  for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience'):setattr(q,k,getattr(self,k)[idx].clone())
  q.sdr_column_usage=self.sdr_column_usage.clone();return q
 def digest(self):
  h=hashlib.sha256()
  for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage'):
   t=getattr(self,k);h.update(k.encode());h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
  return h.hexdigest()
 def validate(self,ledger):
  n=len(ledger.entries)
  for k,shape in (('w_ca3_attractors',(n,64)),('w_ca3_sdr',(n,2048)),('w_ca3_salience',(n,)),('sdr_column_usage',(2048,))):
   t=getattr(self,k)
   if t.device.type!='cpu'or t.dtype!=torch.float32 or tuple(t.shape)!=shape or not bool(torch.isfinite(t).all()):raise ValueError('invalid detached native bank')
  if any(not np.array_equal(self.w_ca3_attractors[i].numpy(),e.query)for i,e in enumerate(ledger.entries)):raise ValueError('bank/receipt row mismatch')

def apply(bank,ledger,core,scope,cues,role,q,span,*,f_mod=1.,inject_failure=False):
 """Returns a fresh bank+ledger on success, original references on refusal.
 Native method executes only on authorized singleton or empty subset clone;
 exact SDR, salience and usage arithmetic, no unrestricted native cap overwrite.
 """
 old=bank.digest()
 try:
  bank.validate(ledger);q=vector(q)
  if type(span)is not SourceSpan or type(f_mod)not in (int,float)or not np.isfinite(f_mod)or not 0<=f_mod<=10:raise ValueError('invalid data input')
  req,status=binding(core,scope,cues,role)
  if req is None:return bank,ledger,Decision('REFUSE',reason=status)
  stimulus=span.bytes_for(req[1],scope)
  next_ledger,d=ledger.observe(core,scope,cues,role,q)
  if d.status=='REFUSE':return bank,ledger,d
  subset=bank.clone([] if d.status=='APPEND_CANDIDATE'else [d.row]);n=len(subset.w_ca3_attractors)
  with torch.no_grad():i=ReadoutBanks._imprint_ca3_pole(subset,torch.from_numpy(q.copy()),stimulus,[],float(f_mod))
  if i!=0 or len(subset.w_ca3_attractors)!=1:raise ValueError('native eligible subset disagreement')
  if inject_failure:raise ValueError('injected post-native failure')
  candidate=bank.clone()
  for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience'):
   old_t=getattr(candidate,k);new_t=getattr(subset,k)
   if d.status=='APPEND_CANDIDATE':setattr(candidate,k,torch.cat([old_t,new_t],dim=0))
   else:old_t[d.row].copy_(new_t[0])
  candidate.sdr_column_usage=subset.sdr_column_usage.clone();candidate.validate(next_ledger)
  # Verify all old unrelated rows and exact current source before return.
  for j in range(len(ledger.entries)):
   if d.status=='MERGE_CANDIDATE'and j==d.row:continue
   if any(not torch.equal(getattr(candidate,k)[j],getattr(bank,k)[j])for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience')):raise ValueError('unrelated native rows changed')
  current,_=binding(core,scope,cues,role)
  if current!=req or bank.digest()!=old:raise ValueError('source/bank changed')
  return candidate,next_ledger,d
 except (ValueError,TypeError,KeyError,UnicodeError,RuntimeError):
  assert bank.digest()==old
  return bank,ledger,Decision('REFUSE',reason='invalid_data_or_transaction_failure')
