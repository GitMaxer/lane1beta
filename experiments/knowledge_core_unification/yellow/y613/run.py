"""Contemporaneous fixed repeated owner frozen-map ABBA timing, local only."""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned,frame
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y613.trial import trial
SEEDS=(28651,28653,28657)
ORDERS={28651:(('A',False),('B',True)),28653:(('B',True),('A',False)),28657:(('A',False),('B',True))}
def run(seed,assets,directory):
 SEED=seed;ORDER=ORDERS[seed]
 torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False);out=directory/f'{SEED}.json';d=dict(seed=SEED,status='running',scope='fresh frozen-map AB/BA dual C and independent serial full hashes at every owner boundary; only adjacent reuse varied',order=[list(v) for v in ORDER],tick_units=768,cumulative_units=6144,physical_ticks=0,preview_ticks=0,arms={})
 def save():out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  assert core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks']
  freeze(core);d['warmup']=warm(core,PROMPT);d['physical_ticks']+=8
  d['extra_prep']=[];before=clocks(core);d['prep_before_weight']=learned(core);x=core.compute_stimulus_vec64(core.encode_text(PROMPT))
  for i in range(32):
   a=core.life.tick(core,x,hippocampal_learning_override=False);ff=[frame(f) for f in a.zone_event_frames];assert len(ff)==1 and ff[0]['tick']==before[0]+i+1;d['extra_prep']+=ff;d['physical_ticks']+=1
  assert clocks(core)==(before[0]+32,before[1]+32);d['extra_prep_ticks']=32;d['prep_after_weight']=learned(core);save()
  trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees);d['capacities']=caps;d['top_k']=2;d['frozen_weight_sha']=learned(core);d['rest_sha']=state_hash(core);d['rest_rng']=rng_pin();d['rest_clock']=clocks(core);rest=core.export_runtime_state()
  d['trees']=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees];save()
  w=world(SEED+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=SEED);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
  ch=chemistry(core);g=choose(q.packet.h()>0,caps,safety(ch),active_cap=2);cs,p=build(q,m,g,trees);d.update(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,initial_chemistry=ch,geometry=asdict(g),plan=asdict(p),codecs=[asdict(c) if c else None for c in cs]);save()
  try:
   with torch.no_grad():core.chemistry.zone_atp[0]=.20;core.chemistry.zone_ado[0]=.80
   ch=chemistry(core);assert safety(ch)==(False,True,True,True);pert=state_hash(core);assert pert!=d['rest_sha'] and learned(core)==d['frozen_weight_sha'] and clocks(core)==tuple(d['rest_clock']) and rng_pin()==d['rest_rng'];d.update(perturbed_chemistry=ch,perturbed_sha=pert);save()
   for label,reuse in ORDER:
    counter=dict(preview=0,committed=0);start=time.perf_counter();journal=directory/f'{SEED}.{label}.journal.jsonl'
    try:
     with core.evaluation_context():r=trial(core,q,m,g,cs,p,'correct',counter,journal,reuse)
    except BaseException:
     d['failed_arm']=dict(label=label,counts=counter);save();raise
    wall=time.perf_counter()-start;assert state_hash(core)==pert and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and q.validate(m).payload==before and learned(core)==d['frozen_weight_sha'];assert counter==dict(preview=r['preview_ticks'],committed=r['route_ticks'])
    r['full_arm_wall']=wall;d['physical_ticks']+=r['route_ticks'];d['preview_ticks']+=r['preview_ticks'];d['arms'][label]=r;save();print(SEED,label,r['status'],r['field']['status'],r['route_ticks'],r['preview_ticks'],r['boundary_counts'],r['wall'],flush=True)
  finally:
   core.load_runtime_state(rest,remove_missing_attributes=True,_transactional=False)
   assert state_hash(core)==d['rest_sha'] and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and q.validate(m).payload==before and learned(core)==d['frozen_weight_sha']
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory)
