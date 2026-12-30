import json,base64,hashlib,torch,numpy as np,sys
from writer import Bank,ReadoutBanks
from ziwago.organism.trainer_handoff import data_sha256
def tensor(x):
 b=base64.b64decode(x['b64']);assert hashlib.sha256(b).hexdigest()==x['sha256'];return torch.from_numpy(np.frombuffer(b,dtype=np.float32).copy().reshape(x['shape']))
p=sys.argv[1];panels=[];start=None
b=Bank();b.sdr_column_usage.fill_(1)
keys=[];pending=None;count=0
for l in open(p):
 r=json.loads(l);s=r['stage']
 if s=='start':start=r
 elif s=='panel' and 'heldout' in r['key'] and r['tag']=='post-A':panels.append(r)
 elif s=='scoped_ca3_write':pending=r
 elif s=='ca3_write':
  w=pending;assert w and w['source']==r['key'] and w['row']==r['selected']
  assert b.digest()==w['bank_before'],(count,'before')
  q=tensor(r['q']);assert data_sha256(q)==w['q_sha']
  assert w['input_stimulus_ids']==r['stimulus_ids'] and w['training_response_content_ids']==r['response_content_ids']
  i=w['row'];append=w['admission']=='APPEND';sub=b.clone([] if append else [i])
  assert ReadoutBanks._imprint_ca3_pole(sub,q,r['stimulus_ids'],r['response_content_ids'],r['gain'])==0 and len(sub.w_ca3_attractors)==1
  for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience'):
   if append:setattr(b,k,torch.cat([getattr(b,k),getattr(sub,k)],0))
   else:getattr(b,k)[i].copy_(getattr(sub,k)[0])
  if append:keys.append(tuple(w['key']))
  b.sdr_column_usage=sub.sdr_column_usage.clone()
  assert torch.equal(tensor(r['sdr_after']),b.w_ca3_sdr[i]) and torch.equal(tensor(r['pole_after']),b.w_ca3_attractors[i])
  assert b.digest()==w['bank_after'],(count,'after',b.digest(),w['bank_after'])
  count+=1;pending=None
 elif s=='scoped_wave_summary':assert b.digest()==r['bank_digest']
print('EXACT',count,b.digest(),len(keys),keys)

from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from torch.nn import functional as F
import role_source_panel as rp
from pathlib import Path
import math
a=Path('native_pilot/A2939_assets/witness_geometry/data/gpt2')
class Core:
 def __init__(self):
  self.vsa=CompositionalVSABPEEncoder(str(a/'vocab.json'),str(a/'merges.txt'),seed=2939)
  self._id_to_token_raw=self.vsa.id_to_token
 def get_vec64(self,t):return self.vsa.project_token_to_cortex(t)
core=Core()
events={e.source_id:e for e in rp.panel()}
print('tags',len(panels))
for r in panels:
 e=events[r['key']];occur=r['scoped'][0];ix=[i for i,k in enumerate(keys) if k==tuple(occur['key'])]
 print(r['key'],ix)
 c=[x for x in r['scoped'] if x['stage']=='scoped_cleanup']
 obs=[x for x in r['events'] if x['stage']=='ca3_cleanup']
 assert len(c)==len(obs)
 for x,o in zip(c,obs):
  raw=tensor(o['q']);sd=tensor(o['sdr']);g=x['geometry'];assert data_sha256(raw)==g['raw_q'] and data_sha256(sd)==x['actual_sdr_sha']
  direction,_=rp.physical_direction(core,e,occur['actual_source_ids'],raw,_GPT2_BYTE_DECODER)
  q=rp.mix(raw,direction)
  assert data_sha256(direction)==g['direction'] and data_sha256(q)==g['mixed_q']
  v=b.clone(ix);cos=(v.w_ca3_attractors@F.normalize(q,dim=0)).clamp(min=0)
  idf=1/torch.sqrt(v.sdr_column_usage);qw=F.normalize(sd*idf+1e-8,dim=0);rw=v.w_ca3_sdr*idf
  ov=(rw@qw)/rw.norm(dim=1).clamp(min=1e-8);drive=torch.where(cos>.01,ov,torch.zeros_like(ov));relevance=cos*(.30+.25*(drive>.0125).float())+.60*drive;score=relevance*(1+.15*torch.tanh(v.w_ca3_salience-1))
  pp,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(v,q,sd)
  top=float(score.max());assert (not info and top<.12) or info[0][0]==top
  assert (x['authority'] and round(top,4)==x['actual_resonance']) or (not x['authority'] and top<.25)
  print('  ', 'auth',x['authority'],'cos',cos.tolist(),'raw overlap',ov.tolist(),'score',score.tolist(),'native',info[0][0]if info else None)
