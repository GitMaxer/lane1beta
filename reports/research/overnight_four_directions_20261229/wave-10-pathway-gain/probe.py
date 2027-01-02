import argparse,json,subprocess,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.query_preparation import build_ordered_residual
from pathway import retrieve
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
SOURCES=('archive reference marker 猫','archive reference marker 狗','the doctor follows the pilot','the pilot follows the doctor','golden sand under cold water','bright stars above green meadow','silver valve closed','silver valve open')
UNKNOWN=('archive reference marker 鸟','the nurse follows the sailor','purple mountain above blue ocean','brass key locked')
STATES={'low':(.125,.875,.5),'mid':(.5,.5,.5),'high':(.875,.125,.5)}
ARMS=('stock','parity','fixed_dwell','weak','wide')
def digest(x):
 import hashlib
 return hashlib.sha256(x).hexdigest()
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def data(x):return x.detach().cpu().float().tolist()
def clock(c):
 x=[int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)];assert len(set(x))==1;return x[0]
def core(a,seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 return ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
def weights(h):
 return {k:thash(getattr(h,k)) for k in ('w_ca3','w_ca3_seq','w_ca3_assoc','w_concept','w_ec_dg','w_dg_ca3','dg_usage')}
@torch.no_grad()
def cues(c):
 qs=[]
 for txt in (*SOURCES,*UNKNOWN):
  ids=c.encode_text(txt);poles=c.compute_clause_attractor_poles(txt);assert len(poles)==1
  q,_=build_ordered_residual(c,txt,poles[0],token_ids=ids);qs.append(q.detach().clone())
 return qs
@torch.no_grad()
def train(c,qs):
 h=c.life.hippo.episodic;before=weights(h);records=[];saved=h.ca3_retrieve
 def capture(x,*args,**kwargs):
  r=saved(x,*args,**kwargs);records.append(dict(cue=data(x),cue_sha=thash(x),pattern=data((x>=x.mean(dim=-1,keepdim=True)).float()),ca3=data(r),metrics=dict(h.last_ca3_metrics),tick=h.tick_n))
  return r
 h.ca3_retrieve=capture
 try:
  for epoch in range(4):
   h.reset_ca3_sequence()
   for i in range(len(SOURCES)):
    start=clock(c);n=h.n_stored;c.life.tick(c,qs[i],hippocampal_learning_override=True)
    assert clock(c)==start+1 and h.n_stored==n+1 and c.chemistry.phase=='awake'
    records[-1].update(source=i,epoch=epoch,physical_tick=clock(c))
 finally:del h.ca3_retrieve
 after=weights(h);assert h.n_stored==32 and after['w_ca3']!=before['w_ca3'] and after['w_ca3_seq']!=before['w_ca3_seq'] and int(c.spiking_language_loop.total_updates)==0
 return records,before,after
def perturb(q,seed,i,noise):
 if noise==0:return q.clone()
 gen=torch.Generator().manual_seed(seed*1009+i);r=torch.randn(q.shape,generator=gen);r=r-(r@q)*q
 return torch.nn.functional.normalize(q+noise*torch.nn.functional.normalize(r,dim=0),dim=0)
@torch.no_grad()
def case(c,snapshot,qs,seed,i,state,noise,arm,expected_weights,training_tick):
 c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False)
 h=c.life.hippo.episodic;assert clock(c)==training_tick and weights(h)==expected_weights
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
 ach,ne,da=STATES[state];c.chemistry.s.ach=ach;c.chemistry.s.ne=ne;c.chemistry.s.da=da;c.chemistry._validate_live_scalar_state()
 q=perturb(qs[i],seed,i,noise);orig_retrieve=h.ca3_retrieve;orig_bundle=c.life.modulator_bundle;orig_tick=c.life.hippo.tick;rec=[];applied=[];relay=[]
 def actuator(core,bundle=None):
  result=orig_bundle(core,bundle)
  if bundle is not None:applied.append({k:float(result[k]) for k in ('ach','ne','da','ado','f_mod','atp_mean')})
  return result
 def ht(x,*args,**kwargs):
  relay.append(dict(sha=thash(x),values=data(x),ach=float(kwargs['ach']),ado=float(kwargs['adenosine']),learn=kwargs['learn']))
  return orig_tick(x,*args,**kwargs)
 def ca3(x,*args,**kwargs):
  if arm=='stock':
   out=orig_retrieve(x,*args,**kwargs);d=dict(gain=1.,ach=float(h._ach),ado=float(h.adenosine),steps=h.last_ca3_metrics['n_steps'])
  else:
   out,d=retrieve(h,x,*args,**kwargs,slope=.5 if arm=='weak' else 2. if arm=='wide' else 0.,fixed_dwell=arm=='fixed_dwell')
   d.pop('trace',None)
  rec.append(dict(cue=data(x),cue_sha=thash(x),ca3=data(out),ca3_sha=thash(out),prepattern=data((x>=x.mean(dim=-1,keepdim=True)).float()),metrics=dict(h.last_ca3_metrics),actuator=d))
  return out
 c.life.modulator_bundle=actuator;c.life.hippo.tick=ht;h.ca3_retrieve=ca3
 try:
  o=c.life.tick(c,q,hippocampal_learning_override=False)
 finally:del c.life.modulator_bundle;del c.life.hippo.tick;del h.ca3_retrieve
 assert clock(c)==training_tick+1 and len(rec)==len(applied)==len(relay)==1 and weights(h)==expected_weights and h.n_stored==32 and int(c.spiking_language_loop.total_updates)==0
 assert applied[0]['ach']==relay[0]['ach']==rec[0]['actuator']['ach'] and applied[0]['ado']==relay[0]['ado']==rec[0]['actuator']['ado'] and not relay[0]['learn']
 assert torch.equal(c.life.action_context,q)
 f=o.zone_event_frames[0];assert int(f.tick_id)==clock(c);out=c.life._last_hippo.hippo;ctx=h._context_ema
 return dict(seed=seed,source=i,state=state,noise=noise,arm=arm,source_sha=thash(qs[i]),input_sha=thash(q),tick=clock(c),chem=applied[0],relay=relay[0],recurrence=rec[0],sha={k:thash(v) for k,v in dict(ec=out.ec,ec_gated=out.ec_gated,dg=out.dg,ca3=out.ca3,ca1=out.ca1_out,context=ctx,router=f.router_input,mesh=f.mesh_activity,spikes=f.spikes_by_zone).items()},vectors={k:data(v) for k,v in dict(ec=out.ec,dg=out.dg,ca3=out.ca3,context=ctx).items()},mismatch=float(out.mismatch),novelty_da=float(out.vta_da_burst),novelty_ne=float(out.lc_ne_burst))
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];training=[];t0=time.monotonic()
 for seed in a.seeds:
  c=core(a,seed);q=cues(c);rec,before,after=train(c,q);tick=clock(c);assert tick==32
  snapshot=c.export_runtime_state()
  training.append(dict(seed=seed,records=rec,before=before,after=after,physical_ticks=tick))
  for i in range(len(q)):
   for state in STATES:
    for noise in ((0.,.20) if i<len(SOURCES) else (0.,)):
     for arm in ARMS:
      rows.append(case(c,snapshot,q,seed,i,state,noise,arm,after,tick))
   print(seed,i,len(rows),round(time.monotonic()-t0,2),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,sources=SOURCES,unknown=UNKNOWN,rows=rows,training=training,physical_ticks=len(rows)+sum(x['physical_ticks'] for x in training),local_ca3_writes=sum(len(x['records']) for x in training)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),len(rows)+sum(x['physical_ticks'] for x in training))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[117,118]);run(p.parse_args())
