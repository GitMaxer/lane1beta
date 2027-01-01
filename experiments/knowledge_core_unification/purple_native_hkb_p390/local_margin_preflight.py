"""One physical training wave stock vs instrumented stock, no held prompts."""
import argparse,random,json,hashlib,re
from pathlib import Path
import numpy as np
from .exposed_requal import SOURCE,sha
from .spectral_birth import OLD
from .spectral_balanced import schedule
from .local_margin_training import train_only_margin
from .latest_common_migration import matrices
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
SEED=13000
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','balanced-final','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();runtime=runtime_package_sha256(a.root);assert runtime==SOURCE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 b=json.loads(a.balanced_final.read_text());assert b['completed']==b['planned']==6 and sum(b['qualifications'].values())==0
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 def run(inst):
  torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
  core=Flat(a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
  try:
   loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
   assert all(len(core.encode_text(t))==1 for q,t in OLD)
   pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
   initial=pin();mi=matrices(core);pairs=[TokenizedDialogPair('spectral-fit-'+hashlib.sha256(q.encode()).hexdigest(),core.encode_text(q),core.encode_text(t),quality_reward_hint=2.)for q,t in schedule(1,'balanced-original')]
   before=int(core.chemistry.tick)
   if inst:
    with train_only_margin(core,'stock')as writer:
     r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules='spiking,hippocampus')
    assert all(not x['adjunct_applied']for x in writer['rows'])
   else:
    writer=None;r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules='spiking,hippocampus')
   train_ticks=int(core.chemistry.tick)-before;after=pin();ma=matrices(core)
   fit=test_rows(core,OLD,torch);fit_ticks=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for x in fit);assert pin()==after and matrices(core)==ma
   return dict(initial_pin=initial,initial_matrix_sha=mi,after_pin=after,after_matrix_sha=ma,train_ticks=train_ticks,fit_ticks=fit_ticks,physical_ticks=train_ticks+fit_ticks,fit_rows=fit,updates=r['spiking_token_updates'],eventless=r['spiking_eventless_tokens'],writer=writer)
  finally:core.close()
 plain=run(False)
 try:instrumented=run(True)
 except Exception as exc:
  saved_json(a.out,dict(scope='stock instrumentation preflight refused; plain complete only; no native margin admission',seed=SEED,runtime=runtime,balanced_final_sha=sha(a.balanced_final),instrumented_stock_physics_exact=False,matrix_exact=False,fit_rows_exact=False,initial_pin_exact=False,error_type=type(exc).__name__,reason=re.sub(r'/workspace/[^\s]+','[private-path]',str(exc))[:500],physical_ticks=plain['physical_ticks'],instrumented_partial_ticks_unsealed=True,plain=plain))
  return
 report=dict(scope='fresh stock instrumentation equivalence preflight only; no source qualification or held prompts',seed=SEED,runtime=runtime,balanced_final_sha=sha(a.balanced_final),initial_pin_exact=plain['initial_pin']==instrumented['initial_pin'],matrix_exact=plain['initial_matrix_sha']==instrumented['initial_matrix_sha']and plain['after_matrix_sha']==instrumented['after_matrix_sha'],instrumented_stock_physics_exact=plain['train_ticks']==instrumented['train_ticks']and plain['fit_ticks']==instrumented['fit_ticks']and plain['updates']==instrumented['updates']and plain['eventless']==instrumented['eventless'],fit_rows_exact=plain['fit_rows']==instrumented['fit_rows'],raw_after_pin_exact=plain['after_pin']==instrumented['after_pin'],physical_ticks=plain['physical_ticks']+instrumented['physical_ticks'],plain=plain,instrumented=instrumented)
 saved_json(a.out,report)
if __name__=='__main__':main()
