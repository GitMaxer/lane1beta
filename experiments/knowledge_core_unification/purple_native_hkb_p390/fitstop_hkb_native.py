"""Unchanged original HKB-native protocol only after fit-stop/fixed32 qualification."""
import argparse,json,random
from pathlib import Path
import numpy as np
from . import hkb_native as original
from .fit_stop import SEEDS,CHECKS,ARMS,fit_gate,stop_at
from .exposed_requal import SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','manifest','qualification','confirmation','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();q=json.loads(a.qualification.read_text());confirm=json.loads(a.confirmation.read_text());m=json.loads(a.manifest.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root)
 assert seed in SEEDS and q['arm']in ARMS and runtime==SOURCE and list(runtime)==q['runtime']==m['runtime']
 assert Path(ziwago.__file__).resolve().parents[1]==a.root.resolve();original.manifest_verify(a.root)
 assert q['qualified']and q['scores']=={'old':6,'monitor':6}and m['qualified']and m['seed']==seed==confirm['seed']and m['arm']==q['arm']==confirm['arm']
 n=q['stop_wave'];assert [c['wave']for c in q['fit_checks']]==[i for i in CHECKS if i<=n]and all(c['fit_gate']==fit_gate(c['rows'])for c in q['fit_checks'])
 assert n==(32 if q['arm']=='fixed32'else stop_at([(c['wave'],c['fit_gate'])for c in q['fit_checks']]))
 assert q['final_pin']==m['owner_pin']==confirm['pin']==q['fit_checks'][-1]['pin']and confirm['wave']==n
 assert sha(a.qualification)==m['outcome_sha']and sha(a.confirmation)==q['confirmation_sha']==m['confirmation_sha']
 assert sha(a.checkpoint)==m['snapshot_sha']and a.checkpoint.stat().st_size==m['snapshot_bytes']and sha(Path(__file__).with_name('fit_stop.py'))==m['script_sha']
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);owner_pin=obj['pin']
  assert obj['seed']==seed and owner_pin==q['final_pin']and data_sha256(obj['state'])==owner_pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  assert pin()==owner_pin
  w=data_sha256(core.spiking_language_loop.w_projector);assert w==q['projector_sha']
  ticks=0;groups={}
  for name,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
   rs=test_rows(core,cases,torch);ticks+=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for x in rs)
   assert pin()==owner_pin and data_sha256(core.spiking_language_loop.w_projector)==w
   groups[name]=rs
  expected=dict(q['groups'],confirmation=confirm['rows']);allowed=groups==expected
  receipt=dict(seed=seed,birth_policy=q['arm'],stop_wave=n,runtime=runtime,qualified_fresh_owner=allowed,repeat_rows_exact=allowed,owner_pin=owner_pin,qualification_ticks=ticks,groups=groups)
  saved_json(a.out.with_suffix('.requalification.json'),receipt)
  if not allowed:return
  original.OLD_PIN=owner_pin;original.SEED=seed;original.SOURCE=runtime
  result=original.run(core,torch);result.update(scope='unchanged HKB-native direct replication on prospectively qualified fit-only stopping cohort owner; authored domain',birth_policy=q['arm'],stop_wave=n,birth_training_ticks=q['training_ticks'],birth_fit_ticks=q['fit_ticks'],birth_terminal_ticks=q['terminal_ticks'],qualification_ticks=ticks,qualification_receipt_sha=sha(a.out.with_suffix('.requalification.json')))
  saved_json(a.out,result)
 finally:core.close()
if __name__=='__main__':main()
