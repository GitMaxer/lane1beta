"""Conditional fresh matched calendar native training-only local threshold adjunct."""
import argparse,os,random,json,hashlib
from pathlib import Path
import numpy as np
from .exposed_requal import SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

from .spectral_birth import SOURCE_LABELS,OLD,OLD_HELD,A,B,fit_gate,CHECKS
from .spectral_balanced import schedule
from .local_margin_training import train_only_margin
SEEDS=(13001,13003)
ARMS=('stock','margin','sham')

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
 p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--balanced-final',type=Path,required=True);p.add_argument('--preflight',type=Path,required=True);a=p.parse_args()
 bfinal=json.loads(a.balanced_final.read_text());assert bfinal['completed']==bfinal['planned']==6 and sum(bfinal['qualifications'].values())==0
 preflight=json.loads(a.preflight.read_text());assert preflight['instrumented_stock_physics_exact']and preflight['matrix_exact']and preflight['fit_rows_exact']and preflight['initial_pin_exact']and preflight['balanced_final_sha']==sha(a.balanced_final)
 runtime=runtime_package_sha256(a.root);assert runtime==SOURCE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 research_files={k:sha(Path(__file__).with_name(k))for k in ('local_margin_birth.py','local_margin_preflight.py','local_margin_training.py','local_margin_match.py','local_margin_rule.py','spectral_balanced.py','spectral_birth.py')}
 research_sha=hashlib.sha256(json.dumps(research_files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
  assert all(len(core.encode_text(t))==1 for q,t in OLD)
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  initial=pin();waves=[];fit_checks=[];training_ticks=0;fit_ticks=0;terminal_ticks=0;writer_receipts=[]
  for i in range(1,33):
   cases=schedule(i,'balanced-original');assert len(cases)==6 and all(sum(v==lab for q,v in cases)==2 for name,lab in SOURCE_LABELS)
   case_hashes=[hashlib.sha256(q.encode()).hexdigest()for q,t in cases]
   pairs=[TokenizedDialogPair('spectral-fit-'+h,core.encode_text(q),core.encode_text(t),quality_reward_hint=2.)for (q,t),h in zip(cases,case_hashes)]
   t=int(core.chemistry.tick)
   with train_only_margin(core,a.arm)as writer:
    r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus')
   ticks=int(core.chemistry.tick)-t;writer_receipts.append(dict(wave=i,**writer))
   assert len(loop.token_ids)==50257
   training_ticks+=ticks;waves.append(dict(wave=i,ticks=ticks,case_hashes=case_hashes,actual_onset_mesh_events=sum(x['actual_mesh_event']for x in writer['tokens']),actual_onset_tokens=len(writer['tokens']),adjunct_writers=sum(x['adjunct_applied']for x in writer['rows']),updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')))
   print(a.arm,seed,'wave',i,'ticks',ticks,flush=True)
   if i in CHECKS:
    before=pin();w=data_sha256(loop.w_projector);rows=test_rows(core,OLD,torch)
    assert pin()==before and data_sha256(loop.w_projector)==w
    n=sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for r in rows);fit_ticks+=n;gate=fit_gate(rows)
    fit_checks.append(dict(wave=i,pin=before,projector_sha=w,fit_gate=gate,rows=rows,physical_ticks=n))
    print(a.arm,seed,'fit-only checkpoint',i,'gate',gate,flush=True)
  stop_wave=waves[-1]['wave'];assert stop_wave==32;hypothetical_fit_stop=stop_at([(c['wave'],c['fit_gate'])for c in fit_checks])
  owner_pin=pin();w=data_sha256(loop.w_projector)
  groups={}
  for name,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
   rs=test_rows(core,cases,torch);assert pin()==owner_pin and data_sha256(loop.w_projector)==w
   groups[name]=rs;terminal_ticks+=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for x in rs)
  bpath=a.out.with_suffix('.B-sealed.json');saved_json(bpath,dict(seed=seed,arm=a.arm,wave=stop_wave,pin=owner_pin,rows=groups.pop('confirmation')))
  scores={g:sum(x['free_correct']for x in rs)for g,rs in groups.items()};qualified=scores=={'old':9,'monitor':9}
  result=dict(scope='fresh native triadic train-only local threshold adjunct, equal marginal same-state dose sham; no held feedback',classes=3,writer_receipts=writer_receipts,research_source_sha=research_sha,research_source_files=research_files,balanced_final_sha=sha(a.balanced_final),preflight_sha=sha(a.preflight),hypothetical_fit_stop=hypothetical_fit_stop,seed=seed,arm=a.arm,runtime=runtime,assets=ASSETS,initial_pin=initial,final_pin=owner_pin,projector_sha=w,qualified=qualified,stop_wave=stop_wave,training_ticks=training_ticks,fit_ticks=fit_ticks,terminal_ticks=terminal_ticks,physical_ticks=training_ticks+fit_ticks+terminal_ticks,waves=waves,fit_checks=fit_checks,groups=groups,scores=scores,confirmation_sha=sha(bpath))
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
