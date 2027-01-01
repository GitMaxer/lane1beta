"""Integrated sustained preparation, controlled local block, residual safe geometry + joint current tonic."""
import argparse,json,random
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
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y592.stock_trial import trial
from experiments.knowledge_core_unification.yellow.y592.joint_trial import joint_trial
from experiments.knowledge_core_unification.yellow.y448.run import frame
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28471,)
BLOCK=0;ATP=.20;ADO=.80
def run(seed,assets,directory):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
 out=directory/f'{seed}.json';d=dict(seed=seed,status='running',scope='repeated Y579 actual legal empty frontier skips only full shadow; real stock tick always commits',tick_units=768,cumulative_units=6144,physical_ticks=0,preview_ticks=0,sources=[])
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
  trees=tuple(c.dendrite for c in core.moe_cortex.columns);caps=tuple(len(valid(t)) for t in trees)
  d['capacities']=caps;d['top_k']=2;d['frozen_weight_sha']=learned(core);d['rest_sha']=state_hash(core);d['rest_rng']=rng_pin();d['rest_clock']=clocks(core);rest=core.export_runtime_state()
  d['trees']=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level)) for t in trees];save()
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed)
  for name in sorted(w.states)[1:2]:
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
   src=dict(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,initial_chemistry=chemistry(core),arms={});d['sources'].append(src)
   g0=choose(q.packet.h()>0,caps,safety(chemistry(core)),active_cap=2);cs0,p0=build(q,m,g0,trees);src['base_geometry']=asdict(g0);src['base_plan']=asdict(p0);src['base_codecs']=[asdict(c) if c else None for c in cs0]
   def arm(label,g,cs,p,mode,baseline,active=False):
    counter=dict(shadow=0,stock_probe=0,active_preview=0,committed=0) if active else dict(preview=0,committed=0)
    def checkpoint(raw):
     with (directory/f'{seed}.{name}.{label}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n')
     (directory/f'{seed}.progress.json').write_text(json.dumps(dict(source=name,mode=label,counts=counter)))
    try:
     with core.evaluation_context():r=joint_trial(core,q,m,g,cs,p,mode,counter,checkpoint,768,6144) if active else trial(core,q,m,g,cs,p,mode,counter,checkpoint)
    except BaseException:
     d['failed_arm']=dict(label=label,counts=counter);save();raise
    assert state_hash(core)==baseline and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and q.validate(m).payload==before and learned(core)==d['frozen_weight_sha'] 
    assert counter==(r['counts'] if active else dict(preview=r['preview_ticks'],committed=r['route_ticks']))
    d['physical_ticks']+=r['route_ticks'];d['preview_ticks']+=r['preview_ticks'];d['empty_frontier_skips']=d.get('empty_frontier_skips',0)+sum(x['empty_frontier'] is not None for x in r['records']);src['arms'][label]=r;save();print(seed,name,label,r['status'],r['field']['status'],r['route_ticks'],r['preview_ticks'],flush=True)
   arm('unperturbed',g0,cs0,p0,'correct',d['rest_sha'])
   try:
    # Explicit imposed ATP/ADO initial condition outside all read-only contexts.
    with torch.no_grad():
     core.chemistry.zone_atp[BLOCK]=ATP;core.chemistry.zone_ado[BLOCK]=ADO
    ch=chemistry(core);safe=safety(ch);assert not safe[BLOCK] and all(safe[z] for z in range(4) if z!=BLOCK)
    pert=state_hash(core);assert pert!=d['rest_sha'] and learned(core)==d['frozen_weight_sha'] and clocks(core)==tuple(d['rest_clock']) and rng_pin()==d['rest_rng']
    src.update(perturbed_chemistry=ch,perturbed_sha=pert)
    g1=choose(q.packet.h()>0,caps,safe,active_cap=2);cs1,p1=build(q,m,g1,trees);src['remap_geometry']=asdict(g1);src['remap_plan']=asdict(p1);src['remap_codecs']=[asdict(c) if c else None for c in cs1];save()
    arm('frozen_map',g0,cs0,p0,'correct',pert)
    arm('remap',g1,cs1,p1,'correct',pert)
    arm('joint_remap',g1,cs1,p1,'correct',pert,True)
    arm('joint_remap_sham',g1,cs1,p1,'sham',pert,True)
   finally:
    core.load_runtime_state(rest,remove_missing_attributes=True,_transactional=False)
    assert state_hash(core)==d['rest_sha'] and rng_pin()==d['rest_rng'] and clocks(core)==tuple(d['rest_clock']) and learned(core)==d['frozen_weight_sha'] and q.validate(m).payload==before
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;run(a.seed,a.assets,a.directory)
