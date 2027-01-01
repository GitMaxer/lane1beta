"""Exact narrow physiological swap; not a full native clock rewind or knowledge reset.

Only explicit instantaneous membrane/refractory/chemistry quantities selected.
All other serialized owner bytes (including learned tensors, hippocampal
structures, clocks, event caches, RNG, tokens) must remain unchanged.
"""
from dataclasses import dataclass
import math
import torch
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks,rng_pin,state_hash

PYR=('v_s','v_d','v_a','refr','ca','energy','ado_i','allo','noise')
DEN=('branch_v','plateau')
CHEM=('zone_atp','zone_ado','zone_load','vlpo')
# Concentrations only, not phase/ticks/events/time/GABA weights or learned maps.
CONC=('da','ne','ach','ht','cort','ado','ox','lactate','ecb','da_phasic','no','histamine','bdnf')

def _get(root,path):
 for x in path:root=root[x] if isinstance(root,(dict,list,tuple)) else getattr(root,x)
 return root

def _set(root,path,v):
 obj=_get(root,path[:-1]);old=getattr(obj,path[-1]);
 if isinstance(old,torch.Tensor):
  if type(v) is not torch.Tensor or old.shape!=v.shape or old.dtype!=v.dtype:raise ValueError('state shape mismatch')
  with torch.no_grad():old.copy_(v.to(old.device))
 elif isinstance(old,float) and isinstance(v,float):setattr(obj,path[-1],v)
 else:raise ValueError('unsupported state leaf')

def _serial_path(s,path):
 # Actual exported schema. Only concrete objects, not unresolved references.
 if path[0]=='moe_cortex':prefix=['moe_cortex','state'];rest=path[1:]
 else:prefix=['core'];rest=path
 node=_get(s,prefix)
 for x in rest:
  if isinstance(node,dict) and 'attributes' in node:prefix.append('attributes');node=node['attributes']
  if isinstance(node,dict) and '__sequence__' in node:prefix.append('items');node=node['items']
  prefix.append(x);node=node[x]
 return tuple(prefix),node

def paths(core):
 p=[]
 for i,col in enumerate(core.moe_cortex.columns):
  p += [('moe_cortex','columns',i,'pyr',x) for x in PYR]
  p += [('moe_cortex','columns',i,'dendrite',x) for x in DEN]
 p += [('chemistry',x) for x in CHEM]
 p += [('chemistry','s',x) for x in CONC if hasattr(core.chemistry.s,x)]
 return tuple(p)

@dataclass(frozen=True)
class Phys:
 paths:tuple
 values:tuple
 digest:str
 source_clock:tuple

def capture(core):
 p=paths(core);vals=[]
 for k in p:
  v=_get(core,k)
  if isinstance(v,torch.Tensor):
   if not bool(torch.isfinite(v).all()):raise ValueError('nonfinite physiology')
   vals.append(v.detach().cpu().clone())
  elif type(v) is float and math.isfinite(v):vals.append(v)
  else:raise ValueError('nonphysical leaf '+str(k))
 return Phys(p,tuple(vals),data_sha256((p,tuple(vals))),clocks(core))

def _masked(snapshot, paths):
 # Data-only checkpoint copy-on-path. Scalars cannot be omitted by the
 # trainer_handoff tensor-only omit_paths API, so replace only explicitly
 # pinned leaves in a detached shallow tree with a constant marker.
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

def apply(core,phys):
 if type(phys) is not Phys or phys.paths!=paths(core) or data_sha256((phys.paths,phys.values))!=phys.digest:raise ValueError('invalid physiology snapshot')
 # Export immutable logical complement hash before any mutation; runtime
 # snapshot includes object reference aliases, no implicit entire-life copy.
 start=clocks(core);rng=rng_pin();before=core.export_runtime_state(reuse_tensors=True,versions={});omissions=[]
 for k in phys.paths:
  sp,v=_serial_path(before,k);assert data_sha256(v)==data_sha256(_get(core,k));omissions.append(sp)
 complement=data_sha256(_masked(before,omissions));original=capture(core);pin=state_hash(core)
 try:
  for k,v in zip(phys.paths,phys.values,strict=True):_set(core,k,v)
  after=core.export_runtime_state(reuse_tensors=True,versions={});assert data_sha256(_masked(after,omissions))==complement
  actual=capture(core);assert actual.digest==phys.digest and clocks(core)==start and rng_pin()==rng
 except BaseException:
  for k,v in zip(original.paths,original.values,strict=True):_set(core,k,v)
  assert state_hash(core)==pin;raise
 return dict(receiver_before=pin,hybrid_sha=state_hash(core),source_clock=phys.source_clock,receiver_clock=start,source_phys_sha=phys.digest,original_phys_sha=original.digest,complement_sha=complement,all_nonselected_bytes_exact=True,paths=[list(k) for k in omissions],rng_sha=rng)
