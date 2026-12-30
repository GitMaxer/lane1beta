"""Candidate-only bounded source-role address; no response IDs, runtime mutation or authority.
Requires current verified source receipt and exact reversible original BPE tuple.
Only literal role identity queries with two observed roles; physical context residual
is bounded analytically to same-key native CA3 merge geometry. Not an autonomous parser.
"""
import math
import torch
from torch.nn import functional as F
import role_source_panel as rp
import path_source as ps
import dataclasses,hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'blue_capacity'
OM=ROOT/'results'/'octonion.npy';PM=ROOT/'path_results'/'position.npy'
if hashlib.sha256(OM.read_bytes()).hexdigest()!='4d3a061ab8c65211fd72e09cec09847e9e423076d46998c34197a3bbcfae6eb0' or hashlib.sha256(PM.read_bytes()).hexdigest()!='6bff65b0f2b26d8fb99b9cc4cc4bd6ff20947d389a321139ad94692106e1e05f':raise RuntimeError('exact prospective detached operators')
MATS=np.load(OM,allow_pickle=False)[1:4];PHASE=np.load(PM,allow_pickle=False)

ANGLE=1/16
MERGE=.985
def req(v,m):
 if not v:raise ValueError(m)
def address(core,event,prompt_ids,raw_q,byte_decoder,receipt,registry,scope,sham=False):
 req(event.status=="witnessed" and len(event.occurrences)==2 and event.requested_role in rp.ROLES,"unsupported source operation")
 occ=event.selected()
 req(occ is not None and receipt is not None and registry.current(receipt),"source witness unavailable")
 req(receipt.raw==event.raw and receipt.source_id==event.source_id and receipt.revision==event.revision and scope.current_path(receipt) and receipt.key==(ps.scope(event),occ.role,rp.SOURCE_CLASS,occ.literal) and (receipt.start,receipt.end)==(occ.start,occ.end),"wrong role/current source")
 req(isinstance(raw_q,torch.Tensor)and raw_q.shape==(64,)and raw_q.dtype==torch.float32 and raw_q.device.type=="cpu"and bool(torch.isfinite(raw_q).all())and float(raw_q.norm())>1e-8,"actual source geometry")
 m=rp.span_token_ids(core,event,prompt_ids,byte_decoder)
 basis=torch.from_numpy(rp.role_projection()).to(raw_q)
 vectors={}
 for o,ids in m.items():
  v=torch.stack([core.get_vec64(t).to(raw_q)for t in ids]).sum(dim=0)
  req(bool(torch.isfinite(v).all())and float(v.norm())>1e-8,"observed sensory direction")
  vectors[o.role]=F.normalize(v,dim=0)
 role=rp.ROLES.index(occ.role)
 v=F.normalize(basis[:,:24].T@vectors[occ.role],dim=0)
 req(float(v.norm())>.99,"unsupported role projection")
 # Use exact preregistered real orthogonal operators, same dimensionality.
 steps=rp.span_token_ids(core,dataclasses.replace(event,occurrences=event.occurrences+event.steps),prompt_ids,byte_decoder)
 m0=np.eye(24,dtype=np.float32)
 for i,o in enumerate(event.steps):
  mat=MATS[ps.STEPS.index(o.literal)]
  if scope.binding=='position':mat=PHASE[i]@mat
  m0=mat@m0
 v=F.normalize(torch.from_numpy(m0).to(raw_q)@v,dim=0)
 anchor=torch.zeros_like(raw_q)
 # role-neutral address sham is prospective (not an opposite-source receipt).
 # Both use true source witness; sham uses same 24D block for either role.
 block=0 if sham else role
 anchor[24*block:24*(block+1)]=v
 raw=F.normalize(raw_q,dim=0)
 partner=F.normalize(basis[:,:24].T@vectors[rp.ROLES[1-role]],dim=0)
 residual=torch.zeros_like(raw_q)
 residual[24*(1-block):24*(2-block)]=partner
 residual[48:]=F.normalize(basis[:,48:].T@raw,dim=0)
 t=F.normalize(residual,dim=0)
 req(float(t.norm())>.99 and abs(float((anchor*t).sum()))<1e-6,"unqualified residual")
 q=F.normalize(math.cos(ANGLE)*anchor+math.sin(ANGLE)*t,dim=0)
 req(bool(torch.isfinite(q).all())and abs(float((q*anchor).sum())-math.cos(ANGLE))<2e-6,"bounded role address")
 return q,dict(anchor=anchor,residual=t,angle=ANGLE,role=occ.role,source_ids=tuple(prompt_ids),span_ids={o.role:tuple(ids) for o,ids in m.items()},path_scope=ps.scope(event),binding=scope.binding,operator_sha=hashlib.sha256(m0.tobytes()).hexdigest(),step_ids={o.role:tuple(steps[o])for o in event.steps},authority=False,execution_permitted=False)
