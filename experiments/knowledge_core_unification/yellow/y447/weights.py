"""Exact same-owner temporal SLL tensor substitution: three observed learned
coordinate matrices only. No external weight import or runtime update policy.
"""
from dataclasses import dataclass
import torch
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
def _masked(snapshot,paths):
 def replace(node,path):
  if not path:return None
  x,*rest=path
  if isinstance(node,dict):out=dict(node);out[x]=replace(node[x],rest);return out
  if isinstance(node,list):out=list(node);out[x]=replace(node[x],rest);return out
  if isinstance(node,tuple):out=list(node);out[x]=replace(node[x],rest);return tuple(out)
  raise ValueError('unsupported checkpoint path')
 out=snapshot
 for p in paths:out=replace(out,p)
 return out
FIELDS=('w_projector','mesh_vector_encoder','temporal_encoder')
@dataclass(frozen=True)
class WeightSlice:
 architecture:str
 token_sha:str
 values:tuple
 digest:str
 source_clock:tuple

def capture(core):
 loop=core.spiking_language_loop;v=tuple(getattr(loop,k).detach().cpu().clone() for k in FIELDS)
 if any(not bool(torch.isfinite(x).all()) for x in v):raise ValueError('nonfinite weights')
 return WeightSlice(loop.architecture_id,data_sha256(list(loop.token_ids)),v,data_sha256(v),clocks(core))

def apply(core,w):
 loop=core.spiking_language_loop
 require_quiescent_prediction_credit(loop,"disposable exact SLL swap")
 if type(w) is not WeightSlice or w.architecture!=loop.architecture_id or w.token_sha!=data_sha256(list(loop.token_ids)) or w.digest!=data_sha256(w.values):raise ValueError('invalid same-owner SLL slice')
 original=capture(core);pin=state_hash(core);rp=rng_pin();clock=clocks(core);s=core.export_runtime_state(reuse_tensors=True,versions={});paths=[('spiking_language_loop',k) for k in FIELDS]
 for k,v in zip(FIELDS,original.values,strict=True):assert data_sha256(s['spiking_language_loop'][k])==data_sha256(v)
 complement=data_sha256(_masked(s,paths))
 try:
  for k,o,v in zip(FIELDS,original.values,w.values,strict=True):
   t=getattr(loop,k)
   if t.shape!=v.shape or t.dtype!=v.dtype:raise ValueError('shape/dtype mismatch')
   with torch.no_grad():t.copy_(v.to(t))
  after=core.export_runtime_state(reuse_tensors=True,versions={});assert data_sha256(_masked(after,paths))==complement and capture(core).digest==w.digest and rng_pin()==rp and clocks(core)==clock
 except BaseException:
  for k,v in zip(FIELDS,original.values):
   t=getattr(loop,k)
   with torch.no_grad():t.copy_(v.to(t))
  assert state_hash(core)==pin;raise
 return dict(receiver_before=pin,hybrid_sha=state_hash(core),source_clock=w.source_clock,receiver_clock=clock,source_sll_sha=w.digest,original_sll_sha=original.digest,delta_norm={k:float((v.float()-o.float()).norm()) for k,v,o in zip(FIELDS,w.values,original.values)},token_sha=w.token_sha,architecture=w.architecture,complement_sha=complement,all_nonselected_bytes_exact=True,paths=[list(p) for p in paths],rng_sha=rp)

def apply_subset(core,w,fields):
 """One or more declared matrices only; every other serialized leaf exact."""
 loop=core.spiking_language_loop;require_quiescent_prediction_credit(loop,'disposable exact SLL subset swap')
 if type(fields) is not tuple or not fields or len(set(fields))!=len(fields) or any(k not in FIELDS for k in fields):raise ValueError('declared subset required')
 if type(w) is not WeightSlice or w.architecture!=loop.architecture_id or w.token_sha!=data_sha256(list(loop.token_ids)) or w.digest!=data_sha256(w.values):raise ValueError('invalid same-owner SLL slice')
 original=capture(core);pin=state_hash(core);rp=rng_pin();clock=clocks(core);s=core.export_runtime_state(reuse_tensors=True,versions={});paths=[('spiking_language_loop',k) for k in fields];idx=[FIELDS.index(k) for k in fields]
 for k,v in zip(FIELDS,original.values,strict=True):assert data_sha256(s['spiking_language_loop'][k])==data_sha256(v)
 complement=data_sha256(_masked(s,paths))
 try:
  for i in idx:
   t=getattr(loop,FIELDS[i]);v=w.values[i]
   if t.shape!=v.shape or t.dtype!=v.dtype:raise ValueError('shape/dtype mismatch')
   with torch.no_grad():t.copy_(v.to(t))
  after=core.export_runtime_state(reuse_tensors=True,versions={});now=capture(core)
  assert data_sha256(_masked(after,paths))==complement and rng_pin()==rp and clocks(core)==clock
  for i,v in enumerate(now.values):assert data_sha256(v)==data_sha256(w.values[i] if i in idx else original.values[i])
 except BaseException:
  for i in idx:
   t=getattr(loop,FIELDS[i]);v=original.values[i]
   with torch.no_grad():t.copy_(v.to(t))
  assert state_hash(core)==pin;raise
 return dict(receiver_before=pin,hybrid_sha=state_hash(core),source_clock=w.source_clock,receiver_clock=clock,source_sll_sha=w.digest,original_sll_sha=original.digest,selected_fields=list(fields),selected_source_sha=data_sha256(tuple(w.values[i] for i in idx)),selected_original_sha=data_sha256(tuple(original.values[i] for i in idx)),token_sha=w.token_sha,architecture=w.architecture,complement_sha=complement,all_nonselected_bytes_exact=True,paths=[list(p) for p in paths],rng_sha=rp)
