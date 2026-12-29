import argparse,hashlib,json,subprocess,time,math,random
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language import query_preparation as qp
from gate import gate
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
SOURCES=('archive reference identifier 猫','archive reference identifier 狗','archive reference identifier -7','archive reference identifier +7','the copper switch is active','the copper switch is not active','the doctor follows the pilot','the pilot follows the doctor')
STATES={'low':(.125,.875,.5,True),'mid':(.5,.5,.5,True),'high':(.875,.125,.5,True),'da_low':(.5,.5,.125,True),'da_high':(.5,.5,.875,True),'off_low':(.125,.875,.5,False),'off_high':(.875,.125,.5,False)}
ARMS=('native','consistent','gated','fixed','scaled')
def digest(x):return hashlib.sha256(x).hexdigest()
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def data(x):return x.detach().cpu().float().tolist()
def clock(c):
 x=[int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
 assert len(set(x))==1
 return x[0]
def bundle(c):
 b=c.modulator_bundle()
 return {k:b[k] for k in ('ach','ne','da','f_mod','atp_mean','chemistry_actuation_enabled') if k in b}
def bankhash(ro):
 return {k:thash(getattr(ro,k)) for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')}
def core(a,seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
 ro=c.dendritic_plateau_readout
 owner=[]
 for i,p in enumerate(SOURCES):
  ids=c.encode_text(p);sub=c.clause_content_ids(ids) or ids
  q=c.compute_stimulus_vec64(sub)
  idx=ReadoutBanks._imprint_ca3_pole(ro,q,ids,[4077+i],1.5)
  owner.append(idx)
 return c,owner
@torch.no_grad()
def case(a,seed,i,state,arm):
 c,owners=core(a,seed);ro=c.dendritic_plateau_readout;source=SOURCES[i]
 ach,ne,da,enabled=STATES[state]
 # Initial physical chemistry-owner state; subsequent native advance runs unchanged.
 c.chemistry.s.ach=ach;c.chemistry.s.ne=ne;c.chemistry.s.da=da
 c.chemistry_actuation_enabled=enabled
 c.chemistry._validate_live_scalar_state()
 start=bundle(c);initial_bank=bankhash(ro);ids=c.encode_text(source);raw=c.compute_stimulus_vec64(ids)
 selected=[];sequence=[];physical=[];finish=[]
 original_select=c.compute_clause_attractor_poles
 original_seq=c._prepare_language_sequence
 original_tick=c.life.tick
 original_finish=qp.finish_ordered_residual
 def select(*args,**kwargs):
  result=original_select(*args,**kwargs)
  selected.append(dict(poles=[data(x) for x in result],indices=list(c.last_selected_ca3_pole_indices),resonances=list(c.last_selected_ca3_pole_resonances),clock=clock(c)))
  return result
 def seq(q,poles,*args,**kwargs):
  sequence.append(dict(q=data(q),sha=thash(q),poles=[thash(x) for x in poles],clock=clock(c)))
  return original_seq(q,poles,*args,**kwargs)
 def tick(owner,x,*args,**kwargs):
  before=clock(c);out=original_tick(owner,x,*args,**kwargs);after=clock(c)
  assert after==before+1 and torch.equal(c.life.action_context,x)
  assert len(out.zone_event_frames)==1 and int(out.zone_event_frames[0].tick_id)==after
  h=c.life._last_hippo.hippo;ctx=c.life.hippo.episodic._context_ema
  f=out.zone_event_frames[0]
  physical.append(dict(clock=after,bundle=bundle(c),owner_chem=[float(getattr(c.chemistry.s,k)) for k in ('ach','ne','da')],input=data(x),sha={k:thash(v) for k,v in dict(input=x,router=f.router_input,ec=h.ec,ec_gated=h.ec_gated,dg=h.dg,ca3=h.ca3,context=ctx,mesh=f.mesh_activity,spikes=f.spikes_by_zone).items()},ec=data(h.ec),dg=data(h.dg),ca3=data(h.ca3),context=data(ctx)))
  return out
 def fn(core,native,raw0,report=None):
  stock,rep=original_finish(core,native,raw0,report)
  sensory=torch.as_tensor(rep['lexical_transmitted'],dtype=native.dtype,device=native.device)
  before=bundle(core);assert clock(core)==0 and before==start
  angle=None;chosen=stock
  if arm=='gated':chosen,angle=gate(native,sensory,before['ach'],enabled=enabled)
  elif arm=='fixed':chosen,angle=gate(native,sensory,.5,enabled=False)
  elif arm=='scaled':chosen=normalize(stock*(.5+before['ach']),dim=0)
  finish.append(dict(native=data(native),sensory=data(sensory),stock=data(stock),chosen=data(chosen),angle=angle,bundle=before,clock=clock(core)))
  return chosen,rep
 c.compute_clause_attractor_poles=select;c._prepare_language_sequence=seq;c.life.tick=tick;qp.finish_ordered_residual=fn
 try:r=c._prepare_language_query(source,raw,fast=True,hippocampal_learning_override=False,query_preparation_mode='native' if arm=='native' else 'consistent')
 finally:qp.finish_ordered_residual=original_finish
 assert len(selected)==len(sequence)==1 and len(physical)==2 and len(r[1])==1
 assert clock(c)==2 and len(finish)==int(arm!='native') and int(c.spiking_language_loop.total_updates)==0
 assert bankhash(ro)==initial_bank and not c.life.hippo.episodic.episodes
 assert thash(r[0])==sequence[0]['sha']==physical[0]['sha']['input']
 assert torch.allclose(torch.tensor(physical[1]['input']),normalize(r[0].roll(1,0),dim=0))
 bank=ro.w_ca3_attractors
 rank=(bank@normalize(r[0],dim=0)).tolist()
 return dict(seed=seed,source=i,state=state,arm=arm,ids=ids,source_sha=digest(source.encode()),raw_sha=thash(raw),start=start,owners=owners,bank=initial_bank,select=selected[0],sequence=sequence[0],finish=finish,physical=physical,rank=rank)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 rows=[];t0=time.monotonic()
 for seed in a.seeds:
  for i in range(len(SOURCES)):
   for state in STATES:
    for arm in ARMS:
     # native and consistent all controls; fixed/scaled at iso-vigilance extremes and neutral;
     # gated on all conditions
     if arm in ('fixed','scaled') and state not in ('low','mid','high'):continue
     rows.append(case(a,seed,i,state,arm))
   print(seed,i,len(rows),round(time.monotonic()-t0,2),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,sources=SOURCES,states=STATES,rows=rows,physical_ticks=2*len(rows),sll_updates=0),f,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),2*len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[83,84]);run(p.parse_args())
