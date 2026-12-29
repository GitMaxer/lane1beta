import json,torch,hashlib
from pathlib import Path
import panel as rp
import relation_writer as rw
import relation_query as rq
import relation_preflight as run
import relational_fact_proposal as lp
import role_native_pilot as orig
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER,_init_bpe_worker,_worker_bpe_state,_bpe_encode_piece,_GPT2_PAT
from torch.nn import functional as F
assert all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==h for m,h in(run.PINS|orig.PINS|rq.PINS|rw.PINS).items())
a=Path('native_pilot/A2939_assets/witness_geometry/data/gpt2');_init_bpe_worker(str(a/'vocab.json'),str(a/'merges.txt'))
class Fixture:
 def __init__(self):
  self.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=2959)
  self.vsa=CompositionalVSABPEEncoder(str(a/'vocab.json'),str(a/'merges.txt'),seed=2959)
  self._id_to_token_raw=self.vsa.id_to_token
 def encode_text(self,text):
  v,m,c=_worker_bpe_state();return [i for piece in _GPT2_PAT.findall(" "+text.strip())for i in _bpe_encode_piece(piece,v,m,c)]
 def get_vec64(self,t):return self.vsa.project_token_to_cortex(t)
core=Fixture();events=rp.source_panel();facts=rp.observed_facts();rows=run.freeze(core,events,facts);mapping={r['key']:r for r in rows};em=[]
writer=rw.RelationWriter(core,events,facts)
data=[]
# Detached fixture manually exercises exact original native Readout methods and
# actual registered source geometry; no Flat/physiology/teacher efficacy claim.
with writer.batch_scope(core,run.TRAIN,em.append):
 for sid in run.TRAIN:
  e=writer.events[sid];ids=core.encode_text(e.prompt)
  ev,a,b=writer.begin_source(core,e.prompt,ids,_GPT2_BYTE_DECODER,True)
  sc=lp.SourceScope(core,e,a,b,writer.registry,writer.fact_registry,ids,_GPT2_BYTE_DECODER,writer.events)
  v=F.normalize(torch.stack([core.get_vec64(t)for t in ids]).sum(0),dim=0);c=sc.capture_clause(core,ids,v);p=sc.propose(core,c,v)
  assert p is not None
  q=p.anchor64.clone();sc.close()
  data.append((sid,ids,q))
 for sid,ids,q in data:
  target=mapping[sid]['response_ids']
  row=ReadoutBanks._imprint_ca3_pole(writer.ro,q,ids,target,1.5)
  writer.ro.register_episode_trace(row,list(target)+[50256])
assert len(writer.rows)==2 and writer.fact_bank.counts()['events']==writer.fact_bank.counts()['facts']==4
assert [writer.ro.episode_trace_status(i)for i in range(2)]==['ambiguous','ambiguous']
# Query controller actual native detached ReadLease cleanup and fact replay;
# fixture clause capture is not authentic Flat hook.
for sid in run.HELD:
 e=writer.events[sid];ids=core.encode_text(e.prompt);qctrl=rq.RelationQuery(core,writer,'fact',em.append)
 qctrl.begin(e.prompt,False);qctrl.in_clause=True
 # Context-only real source subset rejects; whole source exact cue accepts.
 ctx=qctrl.source_scope._spans['context'];v=F.normalize(torch.stack([core.get_vec64(t)for t in ctx]).sum(0),dim=0);qctrl.clauses.append(qctrl.source_scope.capture_clause(core,ctx,v))
 p0,old=qctrl.cleanup(v,writer.ro._compute_cortical_sdr2048(list(ctx),normalize=False));assert not qctrl.decisions[-1].authority and not qctrl.proposals
 raw=F.normalize(torch.stack([core.get_vec64(t)for t in ids]).sum(0),dim=0);qctrl.clauses.append(qctrl.source_scope.capture_clause(core,ids,raw))
 p,info=qctrl.cleanup(raw,writer.ro._compute_cortical_sdr2048(ids,normalize=False));qctrl.telemetry([p],[info[0][0]])
 proposal=qctrl.source_scope.resolve_selected(core,p);assert proposal is not None and qctrl.selected is not None
 ctx=qctrl.fact_context(core,proposal,p,(),0);assert ctx['trace_status']=='unique' and ctx['trace']==list(mapping[sid]['response_ids'])+[50256]
 wrong=qctrl.fact_context(core,proposal,p,(99,),1);assert wrong['trace_status']=='no_authority'
 qctrl.end_query()
 print('ACTUAL DETACHED READOUT',sid,ctx['pole_idx'],ctx['trace_status'])
writer.close()
print('PASS exact helper pins; four actual native writes, two global ambiguous, four actual context traces,4 current held source reads,4 context-only clause refusals,4 wrong prefixes; no Flat owner')
