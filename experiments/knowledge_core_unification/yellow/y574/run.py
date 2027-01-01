"""Prospective sustained neutral-prepared actual joint tonic carrier. Separate Y561 follow-on."""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
from dataclasses import asdict
from contextlib import ExitStack
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin,predict
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y451.event import branch_increment
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import deliver,unpack,digest,pair
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose,bind,inverse_numeric
from experiments.knowledge_core_unification.yellow.y557.plan import build,verify_current,start,pending,choices,propose,events,transition
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,trial as stock_trial,stock_control,PROMPT
from experiments.knowledge_core_unification.yellow.y387.local import arr
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,pre_receipt,stock_receipt,prepare,verify_prepared,before_apply,after_apply,actual_local_group,exact_lazy

from experiments.knowledge_core_unification.yellow.y574.trial import joint_trial
from experiments.knowledge_core_unification.yellow.y569.run import wt_pin
SEEDS=(28451,28453,28457);EXTRA=32
def run(seed,assets,directory,tick_units,cumulative_units,include_sham):
 SharedLimits(tick_units,cumulative_units,0,'local').validate()
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
 out=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='actual fixed sustained neutral preparation then joint current tonic; no source or outcome used for preparation',tick_units=tick_units,cumulative_units=cumulative_units,include_sham=include_sham,physical_ticks=0,preview_ticks=0,sources=[])
 def save():out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  assert core.moe_cortex.n_columns==4 and core.moe_cortex.neurons_per_column==128 and core.moe_cortex.top_k_active==2
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks']
  freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
  x=core.compute_stimulus_vec64(core.encode_text(PROMPT));d['extra_prep']=[];before=clocks(core);d['prep_before_weight']=learned(core)
  for i in range(EXTRA):
   z=core.life.tick(core,x,hippocampal_learning_override=False);ff=[frame(f) for f in z.zone_event_frames];assert len(ff)==1 and ff[0]['tick']==before[0]+i+1;d['extra_prep'].extend(ff);d['physical_ticks']+=1
  assert clocks(core)==(before[0]+EXTRA,before[1]+EXTRA);d['extra_prep_ticks']=EXTRA;d['prep_after_weight']=learned(core);save()
  trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees)
  d['capacities']=caps;d['top_k']=core.moe_cortex.top_k_active;d['frozen_weight_sha']=learned(core);d['rest_sha']=state_hash(core);d['rest_rng']=rng_pin();d['rest_clock']=clocks(core);moe=core.moe_cortex;d['connector_weight']=wt_pin(moe);d['connectors']=[dict(edge=k,indices=packed(c.col_indices),weights=packed(c.block_weights),mode=c.last_execution_mode,crossover=c.crossover_density,n_pre=c.n_pre,n_post=c.n_post,block=c.block_size) for k,c in moe.inter_column_32x32.items()];d['trees']=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees];save()
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed)
  for name in sorted(w.states)[1:2]:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));src=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,initial_chemistry=chemistry(core),arms={});d['sources'].append(src)
   try:g=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cs,p=build(q,m,g,trees)
   except ValueError as ex:src.update(status='geometry_refused',reason=str(ex));save();continue
   src.update(status='mapped',g=asdict(g),plan=asdict(p),codecs=[asdict(c) if c else None for c in cs]);save()
   for label,mode,boost in [('joint_stock','correct',False),('joint_adaptive','correct',True),('joint_sham','sham',True)]:
    counter=dict(shadow=0,stock_probe=0,active_preview=0,committed=0)
    def checkpoint(raw):
     with (directory/f'{seed}.{name}.{label}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n')
     (directory/f'{seed}.progress.json').write_text(json.dumps(dict(source=name,mode=label,counts=counter)))
    try:
     with core.evaluation_context():
      r=joint_trial(core,q,m,g,cs,p,mode,counter,checkpoint,tick_units,cumulative_units,boost)
    except BaseException:
     d['failed_arm']=dict(source=name,label=label,counts=counter);save();raise
    assert state_hash(core)==d['rest_sha'] and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and q.validate(m).payload==q.packet.payload and wt_pin(core.moe_cortex)==d['connector_weight'] and learned(core)==d['frozen_weight_sha']
    assert counter==r['counts']
    d['physical_ticks']+=r['route_ticks'];d['preview_ticks']+=r['preview_ticks'];src['arms'][label]=r;save();print(seed,name,label,r['status'],r['field']['status'],r['route_ticks'],r['preview_ticks'],r.get('tonic_spent_units',0),flush=True)
   assert all(a['h_unchanged'] for a in src['arms'].values());save()
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--tick-units',type=int,required=True);p.add_argument('--cumulative-units',type=int,required=True);p.add_argument('--include-sham',action='store_true');a=p.parse_args();assert a.seed in SEEDS and a.tick_units==768 and a.cumulative_units==6144 and a.include_sham;a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory,a.tick_units,a.cumulative_units,a.include_sham)
