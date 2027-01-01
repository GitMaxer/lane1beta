"""Fresh real native owner hash-only benchmark; no native route changes."""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned,frame
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,PROMPT
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y610.cfast.fast import exact_sha256

def eligible(child):return False
SEEDS=(28661,28663,28667);OFFSETS=(0,1,8);ORDER=('A1','B1','B2','A2')
def coverage(value):
 seen=set();c=dict(tensors=0,logical_bytes=0,exact_tensor_types=0,exact_tensor_bytes=0)
 def visit(v):
  if isinstance(v,torch.Tensor):
   if id(v) in seen:return
   seen.add(id(v));n=v.numel()*v.element_size();c['tensors']+=1;c['logical_bytes']+=n
   if type(v) is torch.Tensor:c['exact_tensor_types']+=1;c['exact_tensor_bytes']+=n
  elif isinstance(v,(tuple,list)):
   for x in v:visit(x)
  elif isinstance(v,dict):
   for x in v.values():visit(x)
 visit(value);return c

def pin(core,q,m):
 require_quiescent_prediction_credit(core.spiking_language_loop,'Y608 owner hash-only snapshot');assert getattr(core,'external_sleep_phase_fn',None) is None
 life=core.life;assert life.torn_tick_report is None
 return dict(owner_sha=state_hash(core),root_sha=data_sha256(life.export_tick_snapshot(core)),rng_sha=rng_pin(),clock=clocks(core),weight_sha=learned(core),h_sha=q.validate(m).h_sha,source_pin=q.packet.source_pin,chemistry=chemistry(core))

def sample(core,q,m,offset):
 before=pin(core,q,m);versions={};t=time.perf_counter();snap=core.export_runtime_state(reuse_tensors=True,versions=versions);export_seconds=time.perf_counter()-t;c=coverage(snap);assert snap['runtime_version']==19
 rows=[]
 for label in ORDER:
  t=time.perf_counter()
  if label.startswith('A'):h=data_sha256(snap);backend='reference'
  else:h,backend=exact_sha256(snap,return_backend=True)
  elapsed=time.perf_counter()-t;rows.append(dict(label=label,sha=h,seconds=elapsed,backend=backend));assert h==before['owner_sha'],'canonical exact full owner SHA differs from independent reference'
 after=pin(core,q,m);assert after==before
 return dict(offset=offset,before=before,after=after,coverage=c,export_seconds=export_seconds,version_entries=len(versions),rows=rows,mutation_free=True,physical_authority=False)

def run(seed,assets,directory):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin0 in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin0
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False);out=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='actual fresh native owner exact canonical C visitor hash only, same snapshot ABBA, no source drive or production reference replacement',physical_ticks=0,preview_ticks=0,samples=[])
 def save():out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  assert core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks']
  freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
  d.update(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,rest_sha=state_hash(core),rest_rng=rng_pin(),rest_clock=clocks(core),weight_sha=learned(core));d['frames']=[];save()
  with core.evaluation_context():
   x=core.compute_stimulus_vec64(core.encode_text(PROMPT));wt=learned(core);clock=clocks(core)
   for i in range(9):
    if i in OFFSETS:
     d['samples'].append(sample(core,q,m,i));save();print(seed,'sample',i,d['samples'][-1]['coverage'],flush=True)
    if i==8:break
    z=core.life.tick(core,x,hippocampal_learning_override=False);ff=[frame(f) for f in z.zone_event_frames];assert len(ff)==1 and ff[0]['tick']==clock[0]+i+1;d['frames']+=ff;d['physical_ticks']+=1;assert learned(core)==wt and q.validate(m).payload==before
  assert state_hash(core)==d['rest_sha'] and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and learned(core)==d['weight_sha'] and q.validate(m).payload==before
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory)
