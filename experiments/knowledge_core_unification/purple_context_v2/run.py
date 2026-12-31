"""Purple P02: real native SLL acquisition under a source-scoped two-stream route."""
import argparse,contextlib,hashlib,inspect,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import role_source_panel as rp
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease,FIELDS,_bank_digest
from transport import mix_native,ANGLE,FLAT_SHA
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from ziwago.app.data import TokenizedDialogPair

RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
PUBLIC={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
MODES=('off','context','sham')
# Source observations and teaching truth separate. B partners share fixed source key.
SOURCE={
 4021:(('Clara','giver',('Jonas','Mira','Felix')),('Edgar','receiver',('Lena','Noel','Iris'))),
 4023:(('Diana','giver',('Oscar','Nina','Hector')),('Simon','receiver',('Lydia','Ruth','Hugo')))}
TEACHER={
 4021:(('amber','violet','silver'),('green','orange','black')),
 4023:(('yellow','blue','white'),('purple','red','brown'))}
def hf(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha(t):return data_sha256(t)
def owner(c):
 v={};s=c.export_runtime_state(reuse_tensors=True,versions=v);h=sha(s);assert all(t._version==n for t,n in v.values());return h
def rng():return sha([torch.get_rng_state(),repr(random.getstate()),repr(np.random.get_state())])
@contextlib.contextmanager
def hook(obj,name,fn):
 old=vars(obj).get(name);had=name in vars(obj);setattr(obj,name,fn)
 try:yield
 finally:
  if had:setattr(obj,name,old)
  else:delattr(obj,name)

def event(key,split,template,giver,receiver,role):
 if template==0:prompt=f'{giver} sent a badge to {receiver}. What was its color?'
 else:prompt=f'{receiver} got a badge from {giver}. Specify the color.'
 raw=prompt.encode()
 return rp.SourceEvent(key,0,raw,split,template,role,(rp.span(raw,giver,'giver'),rp.span(raw,receiver,'receiver')))
def events(seed):
 out=[]
 for k,(identity,role,partners) in enumerate(SOURCE[seed]):
  for j,partner in enumerate(partners):
   giver,receiver=(identity,partner)if role=='giver'else(partner,identity)
   for t,split in ((0,'train'),(1,'held')):
    out.append(event(f'{k}:{j}:{split}',split,t,giver,receiver,role))
 return out

def source(c,e,reg):
 ids=list(c.encode_text(e.prompt)); spans=rp.span_token_ids(c,e,ids,_GPT2_BYTE_DECODER)
 recs={o:rp.receipt(e,o,LiteralOccurrence)for o in e.occurrences}
 for r in recs.values():reg.add(r)
 selected=e.selected();other=next(o for o in e.occurrences if o!=selected)
 def sense(o):
  x=torch.stack([c.get_vec64(t).detach().float()for t in spans[o]]).sum(0)
  assert x.shape==(64,)and float(x.norm())>1e-8
  return F.normalize(x,dim=0)
 return dict(event=e,ids=ids,receipt=recs[selected],partner=recs[other],q=sense(selected),residual=sense(other),content=list(c.clause_content_ids(ids)))

def truth(c,seed,s):
 k,j,_=s['event'].source_id.split(':');a=TEACHER[seed][int(k)][int(j)];ids=list(c.encode_text(a))
 assert len(ids)==1 and ids[0]!=c.eos_token_id and ids[0]not in s['ids']
 assert a.lower()not in s['event'].prompt.lower()
 return a,ids[0]

class Route:
 def __init__(self,c,scope,rows,s,mode):
  self.c=c;self.scope=scope;self.rows=rows;self.s=s;self.mode=mode;self.prep=[];self.capture=[];self.frames=[];self.reads=[];self.learn=[]
 @contextlib.contextmanager
 def active(self):
  c=self.c;s=self.s;scope=self.scope;rows=self.rows;ro=c.dendritic_plateau_readout;l=c.spiking_language_loop;life=c._require_life()
  comp0=c._language_token_components;trans0=c._transmit_temporal_vector;tick0=life.tick;learn0=l.learn
  with ReadLease(ro,scope,rows)as lease:
   def select(prompt,*a,**kw):
    assert prompt.strip()==s['event'].prompt and not kw.get('enable_multi_hop',False)
    assert len(self.prep)==0
    d=lease.cleanup(ro,prompt.strip(),s['receipt'],s['q'],ro._compute_cortical_sdr2048(s['content'],normalize=False))
    assert d.authority and d.receipt is not None and not d.execution_permitted
    i,r,why=lease.resolve(ro,d.vector,d.receipt)
    assert i==next(j for j,x in enumerate(rows)if x.receipt.key==s['receipt'].key)
    assert scope.registry.current(s['partner'])
    self.decision=d;self.row=i;self.prep.append(dict(row=i,selected=sha(d.vector),resonance=r,status=why))
    # Forward actual lease-selected pole into original Native prepare.
    c.last_multi_hop_used=False;c.last_ca3_top1_resonance=float(d.telemetry['resonance'])
    c.last_identity_profile_used=False;c.last_consolidated_schema_boost_used=bool(d.telemetry['consolidated_boost'])
    c.last_selected_ca3_pole_indices=[i];c.last_selected_ca3_pole_saliences=[float(d.telemetry['salience'])]
    c.last_selected_ca3_pole_resonances=[float(d.telemetry['resonance'])]
    return [d.vector.clone()]
   def tick(o,x,*a,**kw):
    before=int(c.chemistry.tick);out=tick0(o,x,*a,**kw);after=int(c.chemistry.tick)
    assert o is c and after==before+1 and len(out.zone_event_frames)==1
    f=out.zone_event_frames[0];assert int(f.tick_id)==after
    self.frames.append((after,sha(f.router_input),sha(f.mesh_activity),sha(f.spikes_by_zone)))
    return out
   def components(*a,**kw):
    assert self.prep and torch.equal(a[0],self.decision.vector)
    before=len(self.capture);start=len(self.frames)
    def tx(x):
     i,_,why=lease.resolve(ro,self.decision.vector,self.decision.receipt)
     assert i==self.row and scope.registry.current(s['receipt'])and scope.registry.current(s['partner']),why
     y,applied=mix_native(x,s['residual'],self.mode)if self.mode!='off'else(x,False)
     z=trans0(y)
     if self.mode!='off':
      assert applied and abs(float(F.cosine_similarity(x,y,dim=0))-np.cos(ANGLE))<2e-6 and abs(float(x.norm()-y.norm()))<2e-6
     else:assert not applied and torch.equal(x,y)
     self.capture.append(dict(before=sha(x),mixed=sha(y),encoded=sha(z),applied=applied))
     return z
    with hook(c,'_transmit_temporal_vector',tx):ret=comp0(*a,**kw)
    assert len(self.capture)==before+1
    d,out,_,ids=ret
    # Training components use 'spiking'; inference uses 'mesh_decoder'.
    logits=d.get('mesh_decoder',d.get('spiking'));x=l.decoder_input(l.last_features).detach()
    assert list(ids)==list(range(50257)) and logits.shape==(50257,)and torch.equal(logits,x@l.w_projector)
    assert sha(out.presented_input)==self.capture[-1]['encoded']
    self.reads.append(dict(pos=int(a[2]),prefix=list(a[1]),read=sha(x),logits=sha(logits),winner=int(logits.argmax()),eventful=bool(l.last_spike_nonzero),vocab=len(ids),frames=self.frames[start:],spikes=int(l.last_zonal_spike_count),applied=self.capture[-1]['applied'],capture=self.capture[-1]))
    return ret
   def learn(out,target,*a,**kw):
    n=int(l.total_updates);r=learn0(out,target,*a,**kw)
    self.learn.append(dict(pos=self.reads[-1]['pos'],eventful=self.reads[-1]['eventful'],updates=int(l.total_updates)-n,loss_status=r.get('loss_status'),loss=float(r.get('loss',0.)or 0.),readout_delta=float(r.get('readout_applied_delta_norm',0.)or 0.),mesh_encoder_delta=float(r.get('mesh_vector_encoder_applied_delta_norm',0.)or 0.)))
    return r
   with contextlib.ExitStack()as stack:
    for obj,name,fn in ((c,'compute_clause_attractor_poles',select),(c,'_language_token_components',components),(life,'tick',tick),(l,'learn',learn)):stack.enter_context(hook(obj,name,fn))
    yield self
 def receipt(self,start,end):
  assert len(self.prep)==1 and len(self.frames)==end-start and [x[0]for x in self.frames]==list(range(start+1,end+1))
  assert len(self.capture)==len(self.reads)
  return dict(prep=self.prep[0],reads=self.reads,learn=self.learn,ticks=end-start)

def eval_one(c,scope,rows,s,mode,seed,cache):
 prior=owner(c);before=int(c.chemistry.tick);r0=rng();w=sha(c.spiking_language_loop.w_projector);bk=_bank_digest(c.dendritic_plateau_readout)
 target=truth(c,seed,s)[1];route=Route(c,scope,rows,s,mode)
 with c.evaluation_context(strict_content=True,external_backup_cache=cache):
  with route.active():
   g=c.pure_neural_generate_response(s['event'].prompt,max_tokens=2,use_ngrams=False,enable_multi_hop=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
  end=int(c.chemistry.tick)
 assert owner(c)==prior and int(c.chemistry.tick)==before and rng()==r0 and sha(c.spiking_language_loop.w_projector)==w and _bank_digest(c.dendritic_plateau_readout)==bk
 z=route.receipt(before,end);assert not z['learn']
 emitted=g['selected_surface_token_ids'];decisions=g['selected_decoder_decision_token_ids'];ledger=[r for r in g['token_evidence_trace']if r['decision'].get('committed')]
 assert len(ledger)==len(decisions) and all(t['learned_vocabulary_count']==50257 for t in ledger)
 eos=g['generation_finish_reason']=='learned_eos';events=bool(ledger) and all(t['mesh_event_available']for t in ledger)
 exact=emitted==[target] and decisions==[target,c.eos_token_id] and eos and events
 return dict(key=s['event'].source_id,exact=exact,first=bool(decisions)and decisions[0]==target,eventful=events,eos=eos,decisions=decisions,emitted=emitted,restored=True,**z)

def train_one(c,scope,rows,s,mode,seed,wave):
 target=truth(c,seed,s)[1];start=int(c.chemistry.tick);route=Route(c,scope,rows,s,mode)
 pair=TokenizedDialogPair('purple-p02:'+s['event'].source_id,list(s['ids']),[target])
 prior=int(c.spiking_language_loop.total_updates);bk=_bank_digest(c.dendritic_plateau_readout)
 with route.active():
  r=c.train_wave_with_neuromodulator_reward([pair],wave_idx=wave,training_modules=['spiking'])
 end=int(c.chemistry.tick)
 assert _bank_digest(c.dendritic_plateau_readout)==bk
 z=route.receipt(start,end);assert int(c.spiking_language_loop.total_updates)-prior==sum(x['updates']for x in z['learn'])==int(r['spiking_token_updates'])
 return dict(key=s['event'].source_id,wave=wave,updates=int(r['spiking_token_updates']),trained=r['pair_training_status_counts']['fully_trained'],blocked=r['physiology_blocked_pairs'],**z)

def schedule(xs,roundno):
 n=len(xs);a=xs if roundno%2 else list(reversed(xs));r=(roundno-1)%n;return a[r:]+a[:r]
def panel(c,scope,rows,xs,mode,seed,name):
 with ExternalEvaluationBackupCache()as ca:
  result=[eval_one(c,scope,rows,s,mode,seed,ca)for s in xs]
 print(seed,mode,name,'exact',sum(x['exact']for x in result),'first',sum(x['first']for x in result),'eventful',sum(x['eventful']for x in result),flush=True)
 return result
def run(seed,assets,mode,smoke=False):
 assert runtime_source_sha256()==RUNTIME and hf(inspect.getsourcefile(Flat))==FLAT_SHA
 for k,v in PUBLIC.items():assert hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p02-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)))
   assert list(c.spiking_language_loop.token_ids)==list(range(50257))
   c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   reg=Registry();src=[source(c,e,reg)for e in events(seed)];ro=c.dendritic_plateau_readout;scope=PilotScope(ro,reg,capacity=8);bank=capture_bank(ro);assert len(bank.w_ca3_attractors)==0;rows=()
   for s in src:truth(c,seed,s)
   try:
    for s in src:
     if s['event'].source_id not in ('0:0:train','1:0:train'):continue
     stage=scope.stage(ro,bank,rows,s['receipt'],s['q'].numpy().copy(),s['content'],[],1.)
     assert stage is not None and stage.status=='APPEND' and scope.validate_stage(ro,bank,rows,stage)
     bank,rows=stage.bank,stage.rows
    for k in FIELDS:setattr(ro,k,getattr(bank,k).clone())
    assert len(rows)==2
    aa=[s for s in src if s['event'].source_id.split(':')[1]in ('0','1')];bb=[s for s in src if s['event'].source_id.split(':')[1]=='2']
    at=[s for s in aa if s['event'].split=='train'];ah=[s for s in aa if s['event'].split=='held']
    bt=[s for s in bb if s['event'].split=='train'];bh=[s for s in bb if s['event'].split=='held']
    if smoke:
     z=train_one(c,scope,rows,at[0],mode,seed,1);print('SMOKE train',z['updates'],z['ticks'],flush=True)
     e=panel(c,scope,rows,ah[:1],mode,seed,'smoke');return dict(smoke=True,train=z,panel=e)
    panels={'initial':panel(c,scope,rows,ah,mode,seed,'initial')};lessons=[]
    initial=owner(c)
    for rnd in range(1,13):
     for s in schedule(at,rnd):lessons.append(train_one(c,scope,rows,s,mode,seed,rnd))
     print(seed,mode,'round',rnd,'updates',sum(x['updates']for x in lessons),flush=True)
     if rnd in (4,8,12):panels['A'+str(rnd)]=panel(c,scope,rows,ah,mode,seed,'A'+str(rnd))
    gate=not any(x['exact']for x in panels['initial'])and all(x['eventful']for x in panels['initial'])and all(x['exact']for x in panels['A12'])
    print(seed,mode,'A_GATE',gate,flush=True)
    b_lessons=[]
    if gate:
     panels['B0']=panel(c,scope,rows,bh,mode,seed,'B0')
     for rnd in range(1,5):
      for s in schedule(bt,rnd):b_lessons.append(train_one(c,scope,rows,s,mode,seed,12+rnd))
     panels['A_after_B']=panel(c,scope,rows,ah,mode,seed,'A_after_B')
     panels['B4']=panel(c,scope,rows,bh,mode,seed,'B4')
    # Negative authority controls use native actual scoped entry. No decoder execution.
    u=source(c,event('unknown','held',1,'Unknown','Una','giver'),reg)
    with ReadLease(ro,scope,rows)as lease:
     dec=lease.cleanup(ro,u['event'].prompt,u['receipt'],u['q'],ro._compute_cortical_sdr2048(u['content'],normalize=False));assert not dec.authority
    s=ah[0];reg.revoke(s['partner'].occurrence_id)
    assert not reg.current(s['partner']) and reg.current(s['receipt'])
    neg=dict(unknown_refused=not dec.authority,revoked_partner_refused=not reg.current(s['partner']))
    # Two distinct same-role current literals on same exact raw: ambiguity guard must reject.
    e=rp.SourceEvent('ambiguous',0,b'Clara or Diana sent a badge to Jonas. What was its color?','held',0,'giver',(rp.span(b'Clara or Diana sent a badge to Jonas. What was its color?','Clara','giver'),rp.span(b'Clara or Diana sent a badge to Jonas. What was its color?','Diana','giver'),rp.span(b'Clara or Diana sent a badge to Jonas. What was its color?','Jonas','receiver')))
    rs=[rp.receipt(e,o,LiteralOccurrence)for o in e.occurrences]
    for x in rs:reg.add(x)
    with ReadLease(ro,scope,rows)as lease:
     dec2=lease.cleanup(ro,e.prompt,rs[0],s['q'],ro._compute_cortical_sdr2048(c.clause_content_ids(c.encode_text(e.prompt)),normalize=False));assert not dec2.authority and 'ambiguous' in dec2.reason
    neg['ambiguous_refused']=True
    return dict(seed=seed,mode=mode,source_only_bank=True,training_module='spiking',gate=gate,panels=panels,lessons=lessons,B_lessons=b_lessons,negative=neg,initial_owner=initial,wall=time.monotonic()-start)
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SOURCE,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 assert not a.out.exists()
 r=run(a.seed,a.assets,a.mode,a.smoke);a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,hf(a.out),flush=True)
