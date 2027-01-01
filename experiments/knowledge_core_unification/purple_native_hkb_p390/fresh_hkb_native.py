"""Run unchanged HKB-native bridge only on a qualified prospective owner."""
import argparse,json,random
from pathlib import Path
import numpy as np
from . import hkb_native as original
from .prospective_32 import SEEDS,RUNTIMES
from .exposed_requal import sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','qualification','confirmation','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--checkpoint-sha',required=True)
 a=p.parse_args()
 q=json.loads(a.qualification.read_text());confirm=json.loads(a.confirmation.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root)
 assert seed in SEEDS and q['arm'] in RUNTIMES and runtime==RUNTIMES[q['arm']] and list(runtime)==q['runtime']
 assert Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 assert q['qualified'] and q['panels'][-1]['wave']==32 and q['panels'][-1]['scores']=={'old':6,'monitor':6}
 assert q['confirmation_sha']==sha(a.confirmation) and confirm['seed']==seed and confirm['arm']==q['arm'] and confirm['panels'][-1]['wave']==32
 assert q['final_pin']==q['panels'][-1]['pin']==confirm['panels'][-1]['pin']
 assert sha(a.checkpoint)==a.checkpoint_sha
 original.manifest_verify(a.root)
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
  owner_pin=obj['pin'];assert obj['seed']==seed and owner_pin==q['final_pin'] and data_sha256(obj['state'])==owner_pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  assert pin()==owner_pin
  w=data_sha256(core.spiking_language_loop.w_projector);assert w==q['panels'][-1]['projector_sha']
  ticks=0;groups={}
  for name,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
   rows=test_rows(core,cases,torch);ticks+=sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for r in rows)
   assert pin()==owner_pin and data_sha256(core.spiking_language_loop.w_projector)==w
   groups[name]=rows
  expected=dict(q['panels'][-1]['groups'],confirmation=confirm['panels'][-1]['rows'])
  admitted=groups==expected
  receipt=dict(seed=seed,arm=q['arm'],runtime=runtime,qualified_fresh_owner=admitted,owner_pin=owner_pin,qualification_ticks=ticks,repeat_rows_exact=admitted,groups=groups)
  saved_json(a.out.with_suffix('.requalification.json'),receipt)
  if not admitted:return
  # Only metadata constants are specialized; exact original source-memory,
  # native cue, windows, arm order, gains, labels, controls and thresholds.
  original.OLD_PIN=owner_pin;original.SEED=seed;original.SOURCE=runtime
  result=original.run(core,torch);result.update(scope='fixed HKB-native protocol, prospective freshly qualified independent seeded owner, authored source domain',birth_arm=q['arm'],qualification_ticks=ticks,qualification_receipt_sha=sha(a.out.with_suffix('.requalification.json')))
  saved_json(a.out,result)
 finally:core.close()
if __name__=='__main__':main()
