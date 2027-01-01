"""Compare exact native tick-root certificate with full-owner SHA in actual local-tonic preview.
No branch/tonic or factual input. Speculative stock tick is rolled back
before one committed actual stock tick on same current owner. Fail closed if
full owner/RNG/clock or current observation differs. Preview cost explicit.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from contextlib import ExitStack
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin,predict
from experiments.knowledge_core_unification.yellow.y387.local import arr
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y485.online import event_pair,digest
from experiments.knowledge_core_unification.yellow.y501.tonic import Limits,plan,BASE,after_local,unpack
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze,chem,PROMPTS
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28247,);N=8;LIM=Limits()

def execute(core,x,active=False):
 start=clocks(core);rows={}
 def local(pool,z,call,*a,**kw):
  assert z not in rows;st=clocks(core);assert st[0]==st[1]==start[0]+1;ch=chem(core,st[0]);r=dict(tick=st,chem=ch,plan=None,valid=False)
  try:
   g,k,e,sp=predict(pool,a,kw);tp=plan(g,k,e,sp,chem=ch,tick=st[0],zone=z,limits=LIM,spent_units=0,mode='active');r['plan']=tp
  except ValueError as ex:r['refusal']=str(ex)
  assert np.all(arr(a[3])==BASE);applied=a[3].new_tensor(unpack(r['plan']['tonic']).copy()).reshape(a[3].shape) if active and r['plan'] is not None else a[3];aa=(*a[:3],applied,*a[4:]);o=call(*aa,**kw);r.update(stock_tonic=packed(a[3]),applied=packed(applied),actual_s=packed(o.s),actual_v=packed(o.v_s_pre_reset),actual_theta=packed(o.theta_eff));r['active_verified']=None if not active or r['plan'] is None else after_local(r['plan'],arr(applied).astype('f4'),arr(o.s)>0,arr(o.v_s_pre_reset)-arr(o.theta_eff));
  if r['plan'] is not None:r['valid']=bool(r['active_verified']['mask_exact']) if active else bool(np.array_equal(arr(o.v_s_pre_reset)-arr(o.theta_eff),g) and np.array_equal(arr(o.s)>0,sp))
  r['reachable']=bool(r['plan']['status']=='active_planned' and r['plan']['extra_units']>0) if r['valid'] else None;rows[z]=r;return o
 with ExitStack() as st:
  for z,col in enumerate(core.moe_cortex.columns):
   pool=col.pyr;call=pool.step
   def hook(*a,_p=pool,_z=z,_call=call,**kw):return local(_p,_z,_call,*a,**kw)
   st.enter_context(scoped(pool,'step',hook))
  o=core.life.tick(core,x,hippocampal_learning_override=False)
 end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(start[0]+1,start[1]+1) and ff[0]['tick']==end[0]
 return dict(frame=ff[0],stock_event=list(event_pair(ff[0],end[0])),local=[rows.get(z) for z in range(2)],chem_after=chem(core,end[0]))

def run(seed,assets,out):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);d=dict(seed=seed,trained=True,status='running',committed_ticks=0,preview_ticks=0,rows=[])
 def save():out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  if d['trained']:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['committed_ticks']+=clocks(core)[0]-t[0]
  freeze(core);wt=learned(core);d['frozen_weight_sha']=wt;frames=warm(core,PROMPTS[0]);d['warmup']=frames;d['committed_ticks']+=8
  x=core.compute_stimulus_vec64(core.encode_text(PROMPTS[0]));d['input']=packed(x);save()
  for i in range(N):
   life=core.life;tic=time.perf_counter();pin=state_hash(core);owner_before_s=time.perf_counter()-tic;rp=rng_pin();start=clocks(core);tic=time.perf_counter();snap=life.export_tick_snapshot(core);sp=data_sha256(snap);root_before_s=time.perf_counter()-tic
   r=dict(index=i,start=start,pre_sha=pin,rng=rp,snapshot_sha=sp,owner_before_s=owner_before_s,root_before_s=root_before_s);d['rows'].append(r)
   try:shadow=execute(core,x,active=True);d['preview_ticks']+=1;r['preview']=shadow
   finally:
    life.restore_tick_snapshot(core,snap);tic=time.perf_counter();r['restored_snapshot_sha']=data_sha256(life.export_tick_snapshot(core));r['root_after_s']=time.perf_counter()-tic
    tic=time.perf_counter();r['restored_sha']=state_hash(core);r['owner_after_s']=time.perf_counter()-tic;r['restored_rng']=rng_pin();r['restored_clock']=clocks(core);save()
   assert core.life is life and r['restored_sha']==pin and r['restored_snapshot_sha']==sp and r['restored_rng']==rp and tuple(r['restored_clock'])==start and learned(core)==wt,'full current and native root rollback failed'
   actual=execute(core,x,active=False);d['committed_ticks']+=1;r['actual']=actual;r['committed_clock']=clocks(core);save()
  d['status']='complete';save();print(seed,d['committed_ticks'],d['preview_ticks'],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;run(a.seed,a.assets,a.directory/f'{a.seed}.json')
