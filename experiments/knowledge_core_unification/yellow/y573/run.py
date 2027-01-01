"""One real stock trajectory/owner, no previews, no intervention."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y569.run import execute,wt_pin
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y558.run import PROMPT
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
CAL=(28411,28413,28417,28419,28421,28423,28427,28429)
HELD=(28431,28433,28437,28439,28441,28443,28447,28449)
def root_pin(core):
 snap=core.life.export_tick_snapshot(core)
 assert snap['runtime_version']==2 and set(snap['roots'])=={'life','chemistry','son_column','moe_cortex'}
 return data_sha256(snap)
def stock_capture(core,x):
 """Y569 gain=None actual native tick plus actual previous/route provenance."""
 moe=core.moe_cortex;old=clocks(core);seen={};orig_prev=moe._previous_tick_col_spikes;orig_route=moe.route_top_k_columns
 def previous(*a,**kw):
  assert 'last_active' not in seen and clocks(core)==(old[0]+1,old[1]+1)
  seen['last_active']=[int(z) for z in moe.column_last_active_tick]
  q=orig_prev(*a,**kw);seen['previous']={int(k):packed(v) for k,v in q.items()};return q
 def router(*a,**kw):
  assert 'route' not in seen and 'previous' in seen and 'previous_col_spikes' in kw
  p={int(k):packed(v) for k,v in kw['previous_col_spikes'].items()};assert digest(p)==digest(seen['previous'])
  ids,w=orig_route(*a,**kw);seen['route']=list(map(int,ids));seen['gate']=packed(w)
  seen['route_input']=packed(a[0] if a else kw['x_in']);return ids,w
 with scoped(moe,'_previous_tick_col_spikes',previous),scoped(moe,'route_top_k_columns',router):
  o=execute(core,x,None)
 assert digest(o['previous'])==digest(seen['previous']) and len(seen['last_active'])==4 and o['frame']['active']==seen['route'] and len(seen['route'])==2
 assert all(r['gain']==1. for r in o['edges']) and all(c['learn'] is False for c in o['columns'].values())
 del seen['previous'];return o,seen
def held_preflight(directory,seed):
 if seed not in HELD:return
 path=directory/'cal_seal.json';assert path.exists(),'HELD not authorized before strict CAL seal'
 r=json.loads(path.read_text());assert r['sha']==digest({k:v for k,v in r.items() if k!='sha'}) and r['status']=='cal_admitted' and r['all_complete'] and tuple(r['cal_owners'])==CAL and tuple(r['held_planned'])==HELD and r['held_opened'] is False
 assert r['cal_seal']['status']=='sealed_cal_observed_transport_only' and r['cal_seal']['cal_gate']['admitted'] and r['cal_seal']['sha']==digest({k:v for k,v in r['cal_seal'].items() if k!='sha'})
 assert [m['seed'] for m in r['cal_meta']]==list(CAL) and all(m['eligible'] and sha256((directory/f"{m['seed']}.json").read_bytes()).hexdigest()==m['archive_sha'] for m in r['cal_meta']),'original complete CAL archive scope'
def run(seed,assets,directory):
 assert seed in CAL+HELD;held_preflight(directory,seed);torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 out=directory/f'{seed}.json';assert not out.exists(),'no retry/overwrite owner attempt'
 d=dict(seed=seed,status='running',cohort='cal' if seed in CAL else 'held',scope='actual continuous stock feedback observations, no source delivery/speech',physical_ticks=0,speculative_ticks=0,groups=[],training_ticks=0,warmup_ticks=0,observed_ticks=0,observed_receivers=0)
 def save():
  t=out.with_suffix('.partial');t.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));t.replace(out)
 save();core=None
 try:
  for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
  core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False)
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  try:core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'))
  finally:d['training_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['training_ticks'];save()
  assert d['training_ticks']==20;freeze(core);t=clocks(core)
  try:d['warmup']=warm(core,PROMPT)
  finally:d['warmup_ticks']=clocks(core)[0]-t[0];d['physical_ticks']+=d['warmup_ticks'];save()
  assert d['warmup_ticks']==8
  moe=core.moe_cortex;life=core.life;assert moe.n_columns==4 and moe.neurons_per_column==128 and moe.top_k_active==2 and set(moe.inter_column_32x32)=={(z,(z+k)%4) for z in range(4) for k in (1,2)}
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));before=q.packet.payload
  owner=state_hash(core);rp=rng_pin();wt=learned(core);cw=wt_pin(moe);clock=clocks(core);rr=root_pin(core)
  d.update(h_sha=q.packet.h_sha,source_pin=q.packet.source_pin,rest_sha=owner,rest_clock=clock,rest_rng=rp,rest_root=rr,weight=wt,connector_weight=cw,connectors=[dict(edge=k,indices=packed(c.col_indices),weights=packed(c.block_weights),mode=c.last_execution_mode,crossover=c.crossover_density,n_pre=c.n_pre,n_post=c.n_post,block=c.block_size) for k,c in moe.inter_column_32x32.items()]);save()
  try:
   with core.evaluation_context():
    x=core.compute_stimulus_vec64(core.encode_text(PROMPT));d['stimulus_sha']=packed(x)['sha']
    for i in range(64):
     require_quiescent_prediction_credit(core.spiking_language_loop,'Y573 current stock group');assert getattr(core,'external_sleep_phase_fn',None) is None
     clk=clocks(core);pr=rng_pin();root=root_pin(core);assert clk==(clock[0]+i,clock[1]+i)
     if i:assert root==d['groups'][-1]['post_root'] and pr==d['groups'][-1]['post_rng'] and list(clk)==list(d['groups'][-1]['post_clock'])
     assert wt_pin(moe)==cw and q.validate(m).payload==before
     try:
      o,pre=stock_capture(core,x)
     finally:
      used=clocks(core)[0]-clk[0];d['observed_ticks']+=used;d['physical_ticks']+=used
     assert used==1 and clocks(core)==(clk[0]+1,clk[1]+1) and wt_pin(moe)==cw and q.validate(m).payload==before
     d['groups'].append(dict(root=root,rng=pr,clock=clk,pre_route=pre,stock=o,post_root=root_pin(core),post_rng=rng_pin(),post_clock=clocks(core)))
     d['observed_receivers']+=len(o['frame']['active']);save()
     if (i+1)%16==0:print(seed,'stock',i+1,flush=True)
  finally:
   returned=dict(owner=state_hash(core),rng=rng_pin(),clock=clocks(core),root=root_pin(core),weight=learned(core),connector_weight=wt_pin(moe),h_unchanged=q.validate(m).payload==before)
   d['rollback']=returned;d['rollback_exact']=returned==dict(owner=owner,rng=rp,clock=clock,root=rr,weight=wt,connector_weight=cw,h_unchanged=True);save()
  assert d['rollback_exact'] and d['observed_ticks']==64 and d['observed_receivers']==128 and d['physical_ticks']==92
  d['status']='complete';save();print(seed,'complete',d['physical_ticks'],d['observed_receivers'],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory)
