"""Fresh paired fit-only physiological stopping versus preassigned shorter calendar."""
import argparse,os,random,json
from pathlib import Path
import numpy as np
from .exposed_requal import SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

SEEDS=(12801,12803,12807,12809)
CALENDAR={12801:20,12803:24,12807:24,12809:20}
CHECKS=(8,12,16,20,24,28,32)
ARMS=('calendar','fit-stop')

def fit_gate(rows):
 if len(rows)!=4:return False
 return all(r['free_correct'] is True and r['free_ids']==r['target'] and r['free_eos']is True and r['free_physical_ticks']>0 and
            r['teacher'].get('candidate_count')==50257 and r['teacher'].get('event')is True and
            r['teacher'].get('top1')is True and r['teacher'].get('eos')is True and r['teacher'].get('physical_ticks',0)>0 for r in rows)

def stop_at(gates):
 """Only scheduled consecutive fit passes; no other response data."""
 streak=0
 for wave,passed in gates:
  if wave not in CHECKS or type(passed)is not bool:raise ValueError('invalid fit checkpoint')
  streak=streak+1 if passed else 0
  if streak>=2:return wave
 return 32

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args()
 runtime=runtime_package_sha256(a.root);assert runtime==SOURCE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  initial=pin();waves=[];fit_checks=[];training_ticks=0;fit_ticks=0;terminal_ticks=0
  budget=CALENDAR[seed]if a.arm=='calendar'else 32
  for i in range(1,budget+1):
   pairs=[TokenizedDialogPair('p289-'+str(j),core.encode_text(q),core.encode_text(t),quality_reward_hint=2.)for j,(q,t) in enumerate(OLD)]
   t=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');ticks=int(core.chemistry.tick)-t
   assert len(loop.token_ids)==50257
   training_ticks+=ticks;waves.append(dict(wave=i,ticks=ticks,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')))
   print(a.arm,seed,'wave',i,'ticks',ticks,flush=True)
   if i in CHECKS:
    before=pin();w=data_sha256(loop.w_projector);rows=test_rows(core,OLD,torch)
    assert pin()==before and data_sha256(loop.w_projector)==w
    n=sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for r in rows);fit_ticks+=n;gate=fit_gate(rows)
    fit_checks.append(dict(wave=i,pin=before,projector_sha=w,fit_gate=gate,rows=rows,physical_ticks=n))
    print(a.arm,seed,'fit-only checkpoint',i,'gate',gate,flush=True)
    if a.arm=='fit-stop' and len(fit_checks)>=2 and fit_checks[-1]['fit_gate'] and fit_checks[-2]['fit_gate']:
     break
  stop_wave=waves[-1]['wave'];assert stop_wave==(CALENDAR[seed] if a.arm=='calendar' else stop_at([(c['wave'],c['fit_gate'])for c in fit_checks]))
  owner_pin=pin();w=data_sha256(loop.w_projector)
  groups={}
  for name,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
   rs=test_rows(core,cases,torch);assert pin()==owner_pin and data_sha256(loop.w_projector)==w
   groups[name]=rs;terminal_ticks+=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for x in rs)
  bpath=a.out.with_suffix('.B-sealed.json');saved_json(bpath,dict(seed=seed,arm=a.arm,wave=stop_wave,pin=owner_pin,rows=groups.pop('confirmation')))
  scores={g:sum(x['free_correct']for x in rs)for g,rs in groups.items()};qualified=scores=={'old':6,'monitor':6}
  result=dict(scope='fresh native fit-only stopping vs preassigned short calendar, exact common training cadence, no held feedback',calendar_wave=CALENDAR[seed],seed=seed,arm=a.arm,runtime=runtime,assets=ASSETS,initial_pin=initial,final_pin=owner_pin,projector_sha=w,qualified=qualified,stop_wave=stop_wave,training_ticks=training_ticks,fit_ticks=fit_ticks,terminal_ticks=terminal_ticks,physical_ticks=training_ticks+fit_ticks+terminal_ticks,waves=waves,fit_checks=fit_checks,groups=groups,scores=scores,confirmation_sha=sha(bpath))
  saved_json(a.out,result)
  print(a.arm,seed,'sealed',stop_wave,qualified,scores,flush=True)
 finally:core.close()
if __name__=='__main__':main()
