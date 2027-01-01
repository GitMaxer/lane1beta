"""Unchanged 360-row native composition on strictly qualified fit-policy owners."""
import argparse,json,random
from pathlib import Path
import numpy as np
from .composed_native import run,verify_consumers,COMPOSITION_CONSUMERS
from .fit_stop import SEEDS,ARMS,CHECKS,fit_gate,stop_at
from .exposed_requal import SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','manifest','qualification','confirmation','direct-evidence','direct-requalification','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();q=json.loads(a.qualification.read_text());b=json.loads(a.confirmation.read_text());m=json.loads(a.manifest.read_text());prior=json.loads(a.direct_evidence.read_text());r=json.loads(a.direct_requalification.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root)
 assert seed in SEEDS and q['arm']in ARMS and runtime==SOURCE and list(runtime)==q['runtime']==m['runtime']==prior['runtime']==r['runtime']
 assert Path(ziwago.__file__).resolve().parents[1]==a.root.resolve();verify_consumers(a.root)
 assert q['qualified'] and q['scores']=={'old':6,'monitor':6}and m['qualified']and r['qualified_fresh_owner']and r['repeat_rows_exact']
 assert seed==b['seed']==m['seed']==prior['seed']==r['seed'] and q['arm']==b['arm']==m['arm']==prior['birth_policy']==r['birth_policy']
 n=q['stop_wave'];assert n==b['wave']==prior['stop_wave']==r['stop_wave']
 assert [x['wave']for x in q['fit_checks']]==[i for i in CHECKS if i<=n]and all(x['fit_gate']==fit_gate(x['rows'])for x in q['fit_checks'])
 assert n==(32 if q['arm']=='fixed32'else stop_at([(c['wave'],c['fit_gate'])for c in q['fit_checks']]))
 assert sha(a.qualification)==m['outcome_sha']and sha(a.confirmation)==q['confirmation_sha']==m['confirmation_sha']and sha(a.direct_requalification)==prior['qualification_receipt_sha']
 assert q['final_pin']==m['owner_pin']==b['pin']==prior['native_state_pin']==r['owner_pin']==q['fit_checks'][-1]['pin']
 assert sha(a.checkpoint)==m['snapshot_sha']and a.checkpoint.stat().st_size==m['snapshot_bytes']and sha(Path(__file__).with_name('fit_stop.py'))==m['script_sha']
 assert prior['global_matrix_exact']and len(prior['results'])==210
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);pin=obj['pin']
  assert obj['seed']==seed and pin==q['final_pin']and data_sha256(obj['state'])==pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
  result=run(core,torch,pin,seed,runtime,prior)
  result.update(birth_policy=q['arm'],stop_wave=n,birth_training_ticks=q['training_ticks'],birth_fit_ticks=q['fit_ticks'],birth_terminal_ticks=q['terminal_ticks'],direct_requal_ticks=prior['qualification_ticks'],direct_native_ticks=prior['physical_ticks'],direct_evidence_sha=sha(a.direct_evidence),source_consumers=COMPOSITION_CONSUMERS)
  saved_json(a.out,result)
 finally:core.close()
if __name__=='__main__':main()
