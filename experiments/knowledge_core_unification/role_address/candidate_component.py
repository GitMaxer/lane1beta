"""Candidate-only bounded source-role address; no response IDs, runtime mutation or authority.
Requires current verified source receipt and exact reversible original BPE tuple.
Only literal role identity queries with two observed roles; physical context residual
is bounded analytically to same-key native CA3 merge geometry. Not an autonomous parser.
"""
import math
import torch
from torch.nn import functional as F
import role_source_panel as rp

ANGLE=1/16
MERGE=.985
def req(v,m):
 if not v:raise ValueError(m)
def address(core,event,prompt_ids,raw_q,byte_decoder,receipt,registry,sham=False):
 req(event.status=="witnessed" and len(event.occurrences)==2 and event.requested_role in rp.ROLES,"unsupported source operation")
 occ=event.selected()
 req(occ is not None and receipt is not None and registry.current(receipt),"source witness unavailable")
 req(receipt.raw==event.raw and receipt.source_id==event.source_id and receipt.revision==event.revision and receipt.key==(rp.SCOPE,occ.role,rp.SOURCE_CLASS,occ.literal) and (receipt.start,receipt.end)==(occ.start,occ.end),"wrong role/current source")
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
 return q,dict(anchor=anchor,residual=t,angle=ANGLE,role=occ.role,source_ids=tuple(prompt_ids),span_ids={o.role:tuple(ids) for o,ids in m.items()},authority=False,execution_permitted=False)

if __name__=="__main__":
 from ziwago.core.sdr import CompositionalVSABPEEncoder
 from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
 from pilot_scope import Registry,LiteralOccurrence
 from pathlib import Path
 import hashlib,json
 a=Path('native_pilot/A2939_assets/witness_geometry/data/gpt2')
 class Core:
  def __init__(self):
   self.vsa=CompositionalVSABPEEncoder(str(a/'vocab.json'),str(a/'merges.txt'),seed=2939)
   self._id_to_token_raw=self.vsa.id_to_token
  def get_vec64(self,t):return self.vsa.project_token_to_cortex(t)
 core=Core();reg=Registry();events={e.source_id:e for e in rp.panel()};records=[]
 with open('native_pilot/A2939_witness_geometry.jsonl')as f:
  for l in f:
   r=json.loads(l)
   if r['stage']=='panel' and r['tag']=='stock-initial':
    records.append(r)
   if r['stage']=='start':
    ids={c['key']:tuple(c['prompt_ids'])for c in r['cases']}
 for e in events.values():
  for o in e.occurrences:reg.add(rp.receipt(e,o,LiteralOccurrence))
 import base64,numpy as np
 pairs=[]
 for r in records:
  e=events[r['key']];o=e.selected();rec=rp.receipt(e,o,LiteralOccurrence)
  x=next(v['q']for v in r['events']if v['stage']=='ca3_cleanup');b=base64.b64decode(x['b64']);assert hashlib.sha256(b).hexdigest()==x['sha256']
  raw=torch.from_numpy(np.frombuffer(b,dtype=np.float32).copy())
  q,meta=address(core,e,ids[e.source_id],raw,_GPT2_BYTE_DECODER,rec,reg)
  sh,sm=address(core,e,ids[e.source_id],raw,_GPT2_BYTE_DECODER,rec,reg,sham=True)
  assert not meta['authority'] and not meta['execution_permitted']
  pairs.append((e,rec,q,sh,meta))
 count=0;least=1.;cross=0.
 for j,(e,r,q,sh,m) in enumerate(pairs):
  for f,t,z,s,n in pairs[j+1:]:
   if r.key==t.key:
    assert torch.equal(m['anchor'],n['anchor'])
    dot=float(q@z);least=min(least,dot);assert dot>=math.cos(2*ANGLE)-1e-6 and dot>MERGE;count+=1
   elif r.identity==t.identity and r.role!=t.role:
    assert abs(float(m['anchor']@n['anchor']))<1e-7
    cross=max(cross,float(q@z))
    assert float(sh@s)>=math.cos(2*ANGLE)-1e-6
  wrong=rp.receipt(e,next(o for o in e.occurrences if o.role!=r.role),LiteralOccurrence)
  try:address(core,e,ids[e.source_id],q,_GPT2_BYTE_DECODER,wrong,reg)
  except ValueError:pass
  else:raise AssertionError('opposite role receipt admitted')
 for e,r,q,sh,m in pairs:
  reg.revoke(r.occurrence_id)
  try:address(core,e,ids[e.source_id],q,_GPT2_BYTE_DECODER,r,reg)
  except ValueError:pass
  else:raise AssertionError('revoked source admitted')
 print('COMPONENT_PASS',len(pairs),count,least,cross,'no live owner/no native learning')
