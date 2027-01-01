"""Fresh one-wave exact native full-window frame/recovery preflight."""
import argparse,random,json,hashlib,contextlib,re
from pathlib import Path
import numpy as np
from .exposed_requal import SOURCE,sha
from .spectral_birth import OLD
from .spectral_balanced import schedule
from .train_recovery_window_joint import observe_training_recovery
from .latest_common_migration import matrices
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
SEED=13110
ARMS=('default-stock','full-stock','recovery','sham')
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','margin-final','broad-complete','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();runtime=runtime_package_sha256(a.root);assert runtime==SOURCE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 margin=json.loads(a.margin_final.read_text());broad=json.loads(a.broad_complete.read_text())
 assert margin['completed']==margin['planned']==6 and sum(margin['qualifications'].values())==0
 assert broad['seed']==12647 and broad['classes']==2 and broad['qualification']and len(broad['results'])==750
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 def run(arm):
  torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
  core=Flat(a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
  try:
   loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
   assert all(len(core.encode_text(t))==1 for q,t in OLD)
   life=core._require_life();assert life.cfg.language_full_window is False
   life.cfg.language_full_window=arm!='default-stock';life.cfg.validate_controls()
   pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
   initial=pin();mi=matrices(core);pairs=[TokenizedDialogPair('spectral-fit-'+hashlib.sha256(q.encode()).hexdigest(),core.encode_text(q),core.encode_text(t),quality_reward_hint=2.)for q,t in schedule(1,'balanced-original')]
   before=int(core.chemistry.tick)
   with (contextlib.nullcontext([])if arm=='default-stock'else observe_training_recovery(core,arm))as records:
    r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules='spiking,hippocampus',mesh_recovery_extra_windows=1 if arm in ('recovery','sham')else 0)
   train_ticks=int(core.chemistry.tick)-before;after_full=pin();ma=matrices(core);life.cfg.language_full_window=False;eval_pin=pin();assert matrices(core)==ma
   try:
    fit=test_rows(core,OLD,torch);fit_ticks=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for x in fit);assert pin()==eval_pin and matrices(core)==ma
   finally:life.cfg.language_full_window=arm!='default-stock'
   assert pin()==after_full and matrices(core)==ma
   return dict(arm=arm,initial_pin=initial,initial_matrix_sha=mi,after_full_pin=after_full,stock_eval_pin=eval_pin,after_matrix_sha=ma,train_ticks=train_ticks,fit_ticks=fit_ticks,physical_ticks=train_ticks+fit_ticks,fit_rows=fit,updates=r['spiking_token_updates'],eventless=r['spiking_eventless_tokens'],extra_windows=r.get('spiking_recovery_extra_windows'),tokens=records,ticks_per_window=life.cfg.ticks_per_token,stock_eval_rollback_exact=True)
  finally:core.close()
 rows=[]
 for arm in ARMS:
  try:rows.append(run(arm))
  except Exception as exc:
   saved_json(a.out,dict(scope='joint full-window instrumentation refused; complete arms only, no candidate admission',qualified_preflight=False,failed_arm=arm,error_type=type(exc).__name__,reason=re.sub(r'/workspace/[^\s]+','[private-path]',str(exc))[:500],runtime=runtime,seed=SEED,physical_ticks=sum(r['physical_ticks']for r in rows),arms=rows,unsealed_partial_ticks=True));return
 full=rows[1:];matrix_initial_exact=len({r['initial_matrix_sha']for r in rows})==1;full_initial_exact=len({r['initial_pin']for r in full})==1
 joins=all(len(r['tokens'])==12 and all(t['exact_full_frames']and(not t['actual_extra_windows']or t['position']in (0,1))for t in r['tokens'])for r in full)
 extra={r['arm']:sum(t['actual_extra_windows']for t in r['tokens'])for r in full}
 matched=[(x,y)for x,y in zip(full[1]['tokens'],full[2]['tokens'],strict=True)if x['actual_extra_windows']==y['actual_extra_windows']>0 and x['actual_physical_ticks']==y['actual_physical_ticks']]
 matched_same_input=sum(x['windows'][0]['presented_input_sha']==y['windows'][0]['presented_input_sha']for x,y in matched)
 phase_matches={str(i):dict(matched=sum(x['position']==i for x,y in matched),same_first_input=sum(x['position']==i and x['windows'][0]['presented_input_sha']==y['windows'][0]['presented_input_sha']for x,y in matched))for i in(0,1)}
 allowed=matrix_initial_exact and full_initial_exact and joins and extra['full-stock']==0 and min(extra['recovery'],extra['sham'])>0 and len(matched)>0 and matched_same_input>0
 saved_json(a.out,dict(scope='joint full-window native preflight only; no source qualification or held prompts',qualified_preflight=allowed,seed=SEED,runtime=runtime,margin_final_sha=sha(a.margin_final),broad_complete_sha=sha(a.broad_complete),initial_matrices_exact=matrix_initial_exact,full_initial_pin_exact=full_initial_exact,exact_full_frames=joins,actual_extra_windows=extra,matched_nonzero_extra_tokens=len(matched),matched_nonzero_extra_same_first_input=matched_same_input,phase_matches=phase_matches,physical_ticks=sum(r['physical_ticks']for r in rows),arms=rows))
if __name__=='__main__':main()
