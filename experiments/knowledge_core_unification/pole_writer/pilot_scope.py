"""Prospective A-only pilot sidecar/staging API; no live owner commit or hook.
Source identity = exact literal input span, supplied role/class; never answer ID.
Quiescent owner/thread-bound lease; all writer operations staged on clones.
"""
from dataclasses import dataclass
import hashlib,os,threading,weakref
import numpy as np
import torch
from writer import Bank,ReadoutBanks
from pole_witness import vector,sim,THRESHOLD,BOUNDARY
# Freeze pinned source callable before any experimental process-local harness hook.
_NATIVE_IMPRINT=ReadoutBanks._imprint_ca3_pole
if _NATIVE_IMPRINT.__module__!="ziwago.cognition.language.parts.banks" or _NATIVE_IMPRINT.__qualname__!="ReadoutBanks._imprint_ca3_pole":raise RuntimeError("import pilot scope before native writer hook")

def name(x):return type(x)is str and 0<len(x)<=256
@dataclass(frozen=True)
class LiteralOccurrence:
 scope:str
 source_id:str
 revision:int
 occurrence_id:str
 raw:bytes
 start:int
 end:int
 role:str
 source_class:str
 identity:str
 def __post_init__(self):
  if not all(name(x)for x in (self.scope,self.source_id,self.occurrence_id,self.role,self.source_class,self.identity))or type(self.revision)is not int or not 0<=self.revision<2**31 or type(self.raw)is not bytes or not 0<len(self.raw)<=65536 or type(self.start)is not int or type(self.end)is not int or not 0<=self.start<self.end<=len(self.raw):raise ValueError('invalid literal source receipt')
  self.raw.decode('utf-8','strict')
  if self.raw[self.start:self.end].decode('utf-8','strict')!=self.identity:raise ValueError('input identity must equal literal span')
 @property
 def key(self):return self.scope,self.role,self.source_class,self.identity
 @property
 def raw_sha(self):return hashlib.sha256(self.raw).hexdigest()
class Registry:
 def __init__(self,cap=8192):
  if type(cap)is not int or not 1<=cap<=65536:raise ValueError('source cap')
  self.cap=cap;self._occ={};self._source={};self._revoked=set();self.epoch=0
 def add(self,r):
  if type(r)is not LiteralOccurrence:raise ValueError('typed input receipt')
  if r.occurrence_id in self._occ:raise ValueError('occurrence replay')
  if len(self._occ)>=self.cap:raise ValueError('source cap')
  k=(r.scope,r.source_id);prior=self._source.get(k)
  if prior is not None and (r.revision<prior[0]or (r.revision==prior[0]and prior[1]!=r.raw_sha)):raise ValueError('stale/conflicting source bytes')
  self._source[k]=(r.revision,r.raw_sha);self._occ[r.occurrence_id]=r;self.epoch+=1
 def revoke(self,occurrence_id):
  if occurrence_id not in self._occ:raise ValueError('unknown occurrence')
  if occurrence_id not in self._revoked:self._revoked.add(occurrence_id);self.epoch+=1
 def current(self,r):
  if type(r)is not LiteralOccurrence or self._occ.get(r.occurrence_id)!=r or r.occurrence_id in self._revoked or self._source.get((r.scope,r.source_id))!=(r.revision,r.raw_sha):return False
  # Same exact source span with conflicting supplied role/class is unknown, not chosen.
  return not any(x.occurrence_id!=r.occurrence_id and x.occurrence_id not in self._revoked and (x.scope,x.source_id,x.revision,x.start,x.end)==(r.scope,r.source_id,r.revision,r.start,r.end)and x.key!=r.key for x in self._occ.values())
@dataclass(frozen=True,eq=False)
class PoleRow:
 receipt:LiteralOccurrence
 query:np.ndarray
@dataclass(frozen=True,eq=False)
class Stage:
 bank:Bank
 rows:tuple
 status:str
 row:int
 prior_digest:str
 result_digest:str
 epoch:int
 receipt:LiteralOccurrence
 lease:object
 execution_permitted:bool=False
class PilotScope:
 """Owner-bound revocable lease for a disposable readout identity. Public
 stage is candidate only; intentionally no method committing a real owner.
 Caller must complete whole-owner transaction/fail-stop independently.
 """
 def __init__(self,owner,registry,capacity=4096):
  if type(registry)is not Registry or type(capacity)is not int or not 1<=capacity<=4096:raise ValueError('bounded pilot scope')
  self._owner=weakref.ref(owner);self._pid=os.getpid();self._tid=threading.get_ident();self._active=True;self._lease=object();self.registry=registry;self.capacity=capacity
 def close(self):self._active=False
 def check(self,owner):
  if not self._active or self._owner() is not owner or self._pid!=os.getpid()or self._tid!=threading.get_ident():raise ValueError('expired/foreign pilot owner scope')
 def eligible_rows(self,owner,rows,receipt):
  self.check(owner)
  if not self.registry.current(receipt):return ()
  if type(rows)is not tuple or len(rows)>self.capacity or any(type(r)is not PoleRow for r in rows):raise ValueError('invalid sidecar')
  return tuple(i for i,row in enumerate(rows)if row.receipt.key==receipt.key and self.registry.current(row.receipt))
 def choose(self,owner,rows,receipt,q):
  self.check(owner);q=vector(q)
  if not self.registry.current(receipt):return 'REFUSE',None
  ids=self.eligible_rows(owner,rows,receipt);matches=[(sim(rows[i].query,q),i)for i in ids]
  if matches:
   v,i=max(matches,key=lambda z:(z[0],-z[1]))
   if abs(v-THRESHOLD)<=BOUNDARY:return 'REFUSE',None
   if v>THRESHOLD+BOUNDARY:return 'MERGE',i
  if len(rows)>=self.capacity:return 'REFUSE',None
  return 'APPEND',len(rows)
 def stage(self,owner,bank,rows,receipt,q,stimulus_ids,response_content_ids,f_mod):
  """Admission evaluated BEFORE response_content_ids validation/usage. Original
  native SDR arrays may be supplied by training AFTER source gate; no targets
  or response IDs enter choose. No readout/trace/owner commit here.
  """
  self.check(owner);q=vector(q);status,i=self.choose(owner,rows,receipt,q)
  if status=='REFUSE':return None
  epoch=self.registry.epoch;pin=bank.digest()
  if type(bank)is not Bank or len(bank.w_ca3_attractors)!=len(rows)or any(not np.array_equal(e.query,bank.w_ca3_attractors[j].numpy())for j,e in enumerate(rows)):raise ValueError('sidecar/bank mismatch')
  if type(f_mod)not in (int,float)or not np.isfinite(f_mod):raise ValueError('invalid native modulation')
  for ids in (stimulus_ids,response_content_ids):
   if type(ids)not in (tuple,list)or len(ids)>65536 or any(type(t)is not int or not 0<=t<2**31 for t in ids):raise ValueError('invalid native SDR inputs')
  sub=bank.clone([] if status=='APPEND'else [i]);index=_NATIVE_IMPRINT(sub,torch.from_numpy(q.copy()),list(stimulus_ids),list(response_content_ids),float(f_mod))
  if index!=0 or len(sub.w_ca3_attractors)!=1:raise ValueError('native subset disagreement')
  out=bank.clone()
  for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience'):
   if status=='APPEND':setattr(out,k,torch.cat([getattr(out,k),getattr(sub,k)],0))
   else:getattr(out,k)[i].copy_(getattr(sub,k)[0])
  out.sdr_column_usage=sub.sdr_column_usage.clone();next_rows=rows+(PoleRow(receipt,q),)if status=='APPEND'else rows
  for j in range(len(rows)):
   if status=='MERGE'and j==i:continue
   if any(not torch.equal(getattr(out,k)[j],getattr(bank,k)[j])for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience')):raise ValueError('unrelated row mutation')
  self.check(owner)
  if epoch!=self.registry.epoch or bank.digest()!=pin or not self.registry.current(receipt):raise ValueError('stale stage')
  return Stage(out,next_rows,status,i,pin,out.digest(),epoch,receipt,self._lease)

 def validate_stage(self,owner,current_bank,prior_rows,stage):
  """Pre-commit validation only; caller owns complete disposable-owner outcome.
  Does not mutate owner, bank, trace or sidecar.
  """
  self.check(owner)
  if type(stage)is not Stage or stage.lease is not self._lease or stage.epoch!=self.registry.epoch or not self.registry.current(stage.receipt)or current_bank.digest()!=stage.prior_digest or stage.bank.digest()!=stage.result_digest:raise ValueError('stale or changed stage')
  if stage.status=='APPEND':
   if len(stage.rows)!=len(prior_rows)+1 or stage.row!=len(prior_rows)or stage.rows[-1].receipt!=stage.receipt or any(a is not b for a,b in zip(prior_rows,stage.rows)):raise ValueError('invalid staged append')
  elif stage.status=='MERGE':
   if stage.rows is not prior_rows or stage.row not in self.eligible_rows(owner,prior_rows,stage.receipt):raise ValueError('invalid staged merge')
  else:raise ValueError('invalid staged status')
  if len(stage.bank.w_ca3_attractors)!=len(stage.rows)or any(not np.array_equal(e.query,stage.bank.w_ca3_attractors[j].numpy())for j,e in enumerate(stage.rows)):raise ValueError('staged row disagreement')
  return True

def capture_bank(readout):
 """Read-only copy of actual CPU readout's four pole-writer tensors. Not a
 full state snapshot; cannot authorize live commit or rollback owner.
 """
 out=Bank()
 for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage'):
  t=getattr(readout,k,None)
  if not isinstance(t,torch.Tensor)or t.device.type!='cpu'or t.dtype!=torch.float32 or not bool(torch.isfinite(t).all()):raise ValueError('invalid actual CPU bank tensor')
  setattr(out,k,t.detach().clone())
 n=len(out.w_ca3_attractors)
 if tuple(out.w_ca3_attractors.shape)!=(n,64)or tuple(out.w_ca3_sdr.shape)!=(n,2048)or tuple(out.w_ca3_salience.shape)!=(n,)or tuple(out.sdr_column_usage.shape)!=(2048,):raise ValueError('actual bank geometry')
 return out
