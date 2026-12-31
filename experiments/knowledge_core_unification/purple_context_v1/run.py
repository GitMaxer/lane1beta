"""Purple P01 source-only stable CA3 / contextual transport qualification."""
import argparse,contextlib,hashlib,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import role_source_panel as rp
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease,FIELDS,_bank_digest
from transport import mix_native,ANGLE,FLAT_SHA
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER

RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
PUBLIC={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
MODES=('off','context','sham')
DESIGN={4011:(('Nora','Liam','Iris','giver'),('Owen','Lucy','Nina','receiver')),4013:(('Eva','Leo','Maya','giver'),('Hugo','Ella','Zoe','receiver'))}
def hf(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sha(t):return data_sha256(t)
def vec(t):return dict(sha=sha(t),v=t.detach().cpu().contiguous().reshape(-1).tolist(),shape=list(t.shape))
def rawsha(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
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
def events(seed):
 out=[]
 for k,(identity,p1,p2,role) in enumerate(DESIGN[seed]):
  for tag,partner,temp in [('cal',p1,0),('same',p1,1),('new',p2,1),('new_wrap',p2,2)]:
   giver,receiver=(identity,partner) if role=='giver' else (partner,identity)
   out.append(rp.source_event(f'{seed}:{k}:{tag}', 'train' if tag=='cal' else 'held',temp,giver,receiver,role))
 return out

def source(c,e,reg):
 ids=list(c.encode_text(e.prompt)); spans=rp.span_token_ids(c,e,ids,_GPT2_BYTE_DECODER)
 recs={o:rp.receipt(e,o,LiteralOccurrence) for o in e.occurrences}
 for r in recs.values():reg.add(r)
 selected=e.selected();other=next(o for o in e.occurrences if o!=selected)
 def sense(o):
  x=torch.stack([c.get_vec64(t).detach().float() for t in spans[o]]).sum(0)
  assert x.shape==(64,) and float(x.norm())>1e-8
  return F.normalize(x,dim=0)
 content=list(c.clause_content_ids(ids));q=sense(selected);res=sense(other)
 return dict(event=e,ids=ids,spans={o.role:list(z) for o,z in spans.items()},receipt=recs[selected],partner=recs[other],q=q,residual=res,content=content)

def read_case(c,sc,scope,rows,mode,revoked=False):
 ro=c.dendritic_plateau_readout; l=c.spiking_language_loop
 prior=owner(c);before=int(c.chemistry.tick);r0=rng();w=sha(l.w_projector);bank=_bank_digest(ro)
 q=sc['q'];sdr=ro._compute_cortical_sdr2048(sc['content'],normalize=False);records=[];captures=[];frames=[]
 with ReadLease(ro,scope,rows)as lease:
  decision=lease.cleanup(ro,sc['event'].prompt,sc['receipt'],q,sdr)
  row,rr,reason=lease.resolve(ro,decision.vector,decision.receipt) if decision.authority else (None,0.,decision.reason)
  expected=next((i for i,r in enumerate(rows) if r.receipt.key==sc['receipt'].key),None)
  if decision.authority:assert row==expected and decision.receipt.row==row and not decision.execution_permitted
  selected=decision.vector.clone()
  actual_context=bool(row is not None and scope.registry.current(sc['receipt'])and scope.registry.current(sc['partner']))
  assert actual_context != revoked, (row,reason,revoked)
  life=c._require_life();tick0=life.tick;comp0=c._language_token_components;trans0=c._transmit_temporal_vector
  def tick(o,x,*a,**kw):
   start=int(c.chemistry.tick);out=tick0(o,x,*a,**kw);end=int(c.chemistry.tick)
   assert o is c and end==start+1 and len(out.zone_event_frames)==1
   f=out.zone_event_frames[0];assert int(f.tick_id)==end
   frames.append(dict(tick=end,input=sha(x),router=sha(f.router_input),mesh=sha(f.mesh_activity),spikes=sha(f.spikes_by_zone),final=sha(f.mesh_final_source)))
   return out
  def components(*a,**kw):
   def tx(x):
    # Revalidate genuine read lease / partner on the actual native seam.
    ok=row is not None and scope.registry.current(sc['receipt']) and scope.registry.current(sc['partner'])
    if ok:
     i,_,_=lease.resolve(ro,decision.vector,decision.receipt);ok=i==row
    y,applied=mix_native(x,sc['residual'],mode) if ok and mode!='off' else (x,False)
    z=trans0(y)
    captures.append(dict(before=vec(x),mixed=vec(y),encoded=vec(z),applied=applied,authorized=ok,angle_cos=float(F.cosine_similarity(x,y,dim=0)),norm_before=float(x.norm()),norm_after=float(y.norm())))
    return z
   n=len(captures)
   with hook(c,'_transmit_temporal_vector',tx):ret=comp0(*a,**kw)
   assert len(captures)==n+1
   d,out,_,ids=ret
   read=l.decoder_input(l.last_features).detach().float().clone();logits=d['mesh_decoder'].detach().float().clone()
   assert len(ids)==50257 and ids==list(range(50257))
   assert logits.shape==(50257,) and torch.isfinite(logits).all()
   expected_logits=read@l.w_projector
   assert torch.equal(logits,expected_logits)
   assert sha(out.presented_input)==captures[-1]['encoded']['sha']
   val,ind=torch.topk(logits,2)
   records.append(dict(read=vec(read),read_norm=float(read.norm()),eventful=bool(l.last_spike_nonzero),winner_count=int(l.last_mesh_winner_count),spike_count=int(l.last_zonal_spike_count),scores_sha=rawsha(logits),top2=[[int(ids[i]),float(v)] for i,v in zip(ind,val)],vocab=len(ids),presented=sha(out.presented_input),position=0))
   return ret
  with c.evaluation_context(strict_content=True):
   with hook(life,'tick',tick):
    c._prepare_language_sequence(selected,[selected],fast=False,concepts=c._language_concept_labels(sc['ids']),hippocampal_learning_override=False)
    prefill=len(frames)
    with hook(c,'_language_token_components',components):
     c._language_token_distribution(selected,[],0,ablation={'ca3':True},mesh_recovery_extra_windows=0)
   after=int(c.chemistry.tick)
  assert len(captures)==len(records)==1 and len(frames)==after-before and [f['tick']for f in frames]==list(range(before+1,after+1))
 assert owner(c)==prior and int(c.chemistry.tick)==before and rng()==r0 and sha(l.w_projector)==w and _bank_digest(ro)==bank
 return dict(key=sc['event'].source_id,mode=mode,selected_row=row,resonance=rr,reason=reason,selected=vec(selected),raw_q=vec(q),residual=vec(sc['residual']),source_sha=sc['receipt'].raw_sha,partner=sc['partner'].identity,span_ids=sc['spans'],prefill=prefill,ticks=len(frames),capture=captures[0],read=records[0],frames=frames,owner=prior,W=w,bank=bank,restored=True,ca3_trace_ablation=True)

def run(seed,assets):
 assert runtime_source_sha256()==RUNTIME
 import inspect
 assert hf(inspect.getsourcefile(Flat))==FLAT_SHA
 for k,v in PUBLIC.items():assert hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p01-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)))
   assert list(c.spiking_language_loop.token_ids)==list(range(50257))
   c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.learning_enabled=False;c.life.learning_enabled=False
   reg=Registry();src=[source(c,e,reg)for e in events(seed)];ro=c.dendritic_plateau_readout;scope=PilotScope(ro,reg,capacity=8);bank=capture_bank(ro);assert len(bank.w_ca3_attractors)==0;rows=();writes=[]
   try:
    for s in src:
     if s['event'].split!='train':continue
     stage=scope.stage(ro,bank,rows,s['receipt'],s['q'].numpy().copy(),s['content'],[],1.)
     assert stage is not None and stage.status=='APPEND' and scope.validate_stage(ro,bank,rows,stage)
     bank,rows=stage.bank,stage.rows
     writes.append(dict(key=s['event'].source_id,row=stage.row,query=vec(s['q']),source_only=True))
    for k in FIELDS:setattr(ro,k,getattr(bank,k).clone())
    assert len(rows)==2
    panel=[]
    for s in src:
     if s['event'].split=='train':continue
     for m in MODES:
      x=read_case(c,s,scope,rows,m);panel.append(x);print(seed,x['key'],m,x['selected_row'],x['read']['eventful'],x['read']['spike_count'],x['ticks'],flush=True)
     z=panel[-3:];assert len({x['selected_row']for x in z})==1 and len({x['capture']['before']['sha']for x in z})==1
     assert all(x['frames'][:x['prefill']]==z[0]['frames'][:z[0]['prefill']]for x in z)
     assert z[0]['capture']['before']['sha']==z[0]['capture']['mixed']['sha']
     for x in z[1:]:assert x['capture']['applied'] and abs(x['capture']['angle_cos']-np.cos(ANGLE))<2e-6 and abs(x['capture']['norm_before']-x['capture']['norm_after'])<2e-6
    neg=next(s for s in src if s['event'].split=='held');reg.revoke(neg['partner'].occurrence_id)
    negatives=[read_case(c,neg,scope,rows,m,revoked=True) for m in ('off','context')]
    assert all(not x['capture']['authorized'] and not x['capture']['applied']for x in negatives)
    assert negatives[0]['read']==negatives[1]['read'] and negatives[0]['frames']==negatives[1]['frames']
    unk=rp.source_event('negative-unknown','held',1,'Unknown','Una','giver');u=source(c,unk,reg)
    with ReadLease(ro,scope,rows)as lease:
     dec=lease.cleanup(ro,unk.prompt,u['receipt'],u['q'],ro._compute_cortical_sdr2048(u['content'],normalize=False));assert not dec.authority
    return dict(seed=seed,runtime=RUNTIME,assets=PUBLIC,geometry=[4,256],angle=ANGLE,events=rp.declaration([s['event']for s in src]),writes=writes,panel=panel,negatives=negatives,unknown=dec.reason,ticks=sum(x['ticks']for x in panel+negatives),wall=time.monotonic()-start,source_only=True,release=False)
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=DESIGN,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists()
 r=run(a.seed,a.assets);a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,r['ticks'],hf(a.out),flush=True)
