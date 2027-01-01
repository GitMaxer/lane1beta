"""Fresh paired actual compute full-window-only train to default-stock portability."""
import argparse,os,random,json,hashlib
from pathlib import Path
import numpy as np
from .exposed_requal import SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

from .spectral_birth import SOURCE_LABELS,OLD,OLD_HELD,A,B,fit_gate
from .spectral_balanced import schedule
from .observe_source_train_windows import observe
from .source_negative_rows import test_negative,NEG
from .latest_common_migration import matrices
SEEDS=(13201,13203,13207)
ARMS=('default30','full12','full30')
WAVES={'default30':30,'full12':12,'full30':30}
CHECKS={'default30':(10,20,30),'full12':(4,8,12),'full30':(10,20,30)}
assert not set(NEG)&{q for q,t in OLD+OLD_HELD+A+B}

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--joint-refusal',type=Path,required=True);a=p.parse_args()
 jr=json.loads(a.joint_refusal.read_text());assert jr['seed']==13110 and jr['qualified_preflight']is False and jr['exact_full_frames']and jr['matched_nonzero_extra_tokens']==0
 runtime=runtime_package_sha256(a.root);assert runtime==SOURCE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 research_files={k:sha(Path(__file__).with_name(k))for k in ('full_window_portability.py','observe_source_train_windows.py','source_negative_rows.py','spectral_balanced.py','spectral_birth.py')}
 research_sha=hashlib.sha256(json.dumps(research_files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
  assert all(len(core.encode_text(t))==1 for q,t in OLD)
  life=core._require_life();assert life.cfg.language_full_window is False;full=a.arm!='default30'
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  initial_default_pin=pin();initial_matrix=matrices(core);life.cfg.language_full_window=full;life.cfg.validate_controls();initial=pin();assert matrices(core)==initial_matrix;waves=[];fit_checks=[];training_ticks=0;fit_ticks=0;terminal_ticks=0;training_records=[]
  for i in range(1,WAVES[a.arm]+1):
   cases=schedule(i,'balanced-original');assert len(cases)==6 and all(sum(v==lab for q,v in cases)==2 for name,lab in SOURCE_LABELS)
   case_hashes=[hashlib.sha256(q.encode()).hexdigest()for q,t in cases]
   pairs=[TokenizedDialogPair('spectral-fit-'+h,core.encode_text(q),core.encode_text(t),quality_reward_hint=2.)for (q,t),h in zip(cases,case_hashes)]
   t=int(core.chemistry.tick)
   with observe(core,full)as observed:
    r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus')
   ticks=int(core.chemistry.tick)-t;training_records.append(dict(wave=i,tokens=observed))
   assert len(loop.token_ids)==50257
   training_ticks+=ticks;waves.append(dict(wave=i,ticks=ticks,case_hashes=case_hashes,physical_language_frames=sum(t['physical_frames']for t in observed),actual_onset_mesh_events=sum(t['position']==0 and t['actual_mesh_event']for t in observed),actual_onset_tokens=sum(t['position']==0 for t in observed),actual_continuation_mesh_events=sum(t['position']==1 and t['actual_mesh_event']for t in observed),actual_continuation_tokens=sum(t['position']==1 for t in observed),updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')))
   print(a.arm,seed,'wave',i,'ticks',ticks,flush=True)
   if i in CHECKS[a.arm]:
    full_before=pin();w=data_sha256(loop.w_projector);ma=matrices(core);life.cfg.language_full_window=False;before=pin()
    try:
     rows=test_rows(core,OLD,torch);assert pin()==before and data_sha256(loop.w_projector)==w and matrices(core)==ma
    finally:life.cfg.language_full_window=full
    assert pin()==full_before and matrices(core)==ma
    n=sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for r in rows);fit_ticks+=n;gate=fit_gate(rows)
    fit_checks.append(dict(wave=i,pin=before,full_training_pin=full_before,projector_sha=w,fit_gate=gate,rows=rows,physical_ticks=n))
    print(a.arm,seed,'fit-only checkpoint',i,'gate',gate,flush=True)
  stop_wave=waves[-1]['wave'];assert stop_wave==WAVES[a.arm]
  full_terminal_pin=pin();terminal_matrix=matrices(core);life.cfg.language_full_window=False;owner_pin=pin();w=data_sha256(loop.w_projector);assert matrices(core)==terminal_matrix
  groups={}
  for name,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
   rs=test_rows(core,cases,torch);assert pin()==owner_pin and data_sha256(loop.w_projector)==w
   groups[name]=rs;terminal_ticks+=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for x in rs)
  life.cfg.language_full_window=full;assert pin()==full_terminal_pin and matrices(core)==terminal_matrix
  life.cfg.language_full_window=False;assert pin()==owner_pin and matrices(core)==terminal_matrix
  bpath=a.out.with_suffix('.B-sealed.json');saved_json(bpath,dict(seed=seed,arm=a.arm,wave=stop_wave,pin=owner_pin,rows=groups.pop('confirmation')))
  neg=test_negative(core,torch);negative_ticks=sum(r['physical_ticks']for r in neg);assert pin()==owner_pin and matrices(core)==terminal_matrix
  npath=a.out.with_suffix('.negative-sealed.json');saved_json(npath,dict(seed=seed,arm=a.arm,wave=stop_wave,pin=owner_pin,rows=neg,physical_ticks=negative_ticks))
  scores={g:sum(x['free_correct']for x in rs)for g,rs in groups.items()};qualified=scores=={'old':9,'monitor':9}
  result=dict(scope='fresh fixed-calendar full-window-only training portability to default stock; no recovery or held adaptation',classes=3,training_records=training_records,research_source_sha=research_sha,research_source_files=research_files,full_terminal_pin=full_terminal_pin,terminal_stock_config_exact=True,initial_default_pin=initial_default_pin,initial_matrix_sha=initial_matrix,joint_refusal_sha=sha(a.joint_refusal),negative_sha=sha(npath),negative_ticks=negative_ticks,seed=seed,arm=a.arm,runtime=runtime,assets=ASSETS,initial_pin=initial,final_pin=owner_pin,projector_sha=w,qualified=qualified,stop_wave=stop_wave,training_ticks=training_ticks,fit_ticks=fit_ticks,terminal_ticks=terminal_ticks,physical_ticks=training_ticks+fit_ticks+terminal_ticks+negative_ticks,waves=waves,fit_checks=fit_checks,groups=groups,scores=scores,confirmation_sha=sha(bpath))
  saved_json(a.out,result)
  if qualified:
   # Post-seal exact private state; never part of public receipt, no gate change.
   cp=a.out.with_suffix('.pt' if qualified else '.diagnostic.pt');assert not cp.exists()
   state=core.export_runtime_state();assert data_sha256(state)==owner_pin
   tmp=cp.with_suffix('.tmp');torch.save(dict(seed=seed,state=state,pin=owner_pin,torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate()),tmp);os.replace(tmp,cp);del state
   saved_json(a.out.with_suffix('.private-manifest.json'),dict(scope='private post-seal state, not publication',qualified=qualified,seed=seed,arm=a.arm,runtime=runtime,owner_pin=owner_pin,outcome_sha=sha(a.out),confirmation_sha=sha(bpath),script_sha=sha(Path(__file__)),snapshot_bytes=cp.stat().st_size,snapshot_sha=sha(cp)))
  print(a.arm,seed,'sealed',stop_wave,qualified,scores,flush=True)
 finally:core.close()
if __name__=='__main__':main()
