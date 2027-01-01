"""Conditional triadic transfer from independently strict margin source owner."""
import argparse,json,random,hashlib
from pathlib import Path
import numpy as np
from .spectral_native import run,TRI_PANELS,tri_gate,manifest_verify,CONSUMERS
from .local_margin_birth import SEEDS as MARGIN_SEEDS,ARMS as MARGIN_ARMS,CHECKS
from .exposed_requal import SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','manifest','qualification','confirmation','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--classes',type=int,choices=(3,),required=True);p.add_argument('--balanced-final',type=Path,required=True);p.add_argument('--preflight',type=Path,required=True);a=p.parse_args()
 q=json.loads(a.qualification.read_text());m=json.loads(a.manifest.read_text());b=json.loads(a.confirmation.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root);classes=a.classes
 assert classes==3 and seed in MARGIN_SEEDS and q['arm']in MARGIN_ARMS
 assert runtime==SOURCE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve();manifest_verify(a.root)
 assert seed==m['seed']==b['seed'] and list(runtime)==q['runtime']==m['runtime']and q['qualified']and m['qualified']
 assert q['scores']=={'old':9,'monitor':9}and q['arm']==m['arm']==b['arm']and b['wave']==q['stop_wave']==32
 assert q['final_pin']==m['owner_pin']==b['pin']and sha(a.qualification)==m['outcome_sha']and sha(a.confirmation)==q['confirmation_sha']==m['confirmation_sha']and sha(a.checkpoint)==m['snapshot_sha']and a.checkpoint.stat().st_size==m['snapshot_bytes']
 assert sha(Path(__file__).with_name('local_margin_birth.py'))==m['script_sha']
 for f,h in q['research_source_files'].items():assert sha(Path(__file__).with_name(f))==h
 assert hashlib.sha256(json.dumps(q['research_source_files'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==q['research_source_sha']
 assert q['classes']==3 and q['balanced_final_sha']==sha(a.balanced_final)and q['preflight_sha']==sha(a.preflight)
 assert [c['wave']for c in q['fit_checks']]==list(CHECKS)and all(c['fit_gate']==tri_gate(c['rows'])for c in q['fit_checks'])
 assert len(q['writer_receipts'])==32
 panels=TRI_PANELS
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);pin=obj['pin']
  assert obj['seed']==seed and pin==q['final_pin']and data_sha256(obj['state'])==pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
  origin={'old':q['groups']['old'],'A':q['groups']['monitor'],'B':b['rows']};repeated={g:test_rows(core,rs,torch)for g,rs in panels}
  ticks=sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for rs in repeated.values()for r in rs)
  exact=origin==repeated
  saved_json(a.out.with_suffix('.requalification.json'),dict(scope='read-only exact qualified source recheck before broad spectral HKB',seed=seed,classes=classes,runtime=runtime,owner_pin=pin,repeat_rows_exact=exact,qualification_ticks=ticks,groups=repeated))
  if not exact:
   saved_json(a.out,dict(scope='refused spectral native transfer on exact requalification mismatch',classes=classes,seed=seed,physical_ticks=0,qualification=False));return
  result=run(core,torch,pin,seed,runtime,origin,classes,a.out);result.update(qualification=True,qualification_sha=sha(a.out.with_suffix('.requalification.json')),hkb_consumers=CONSUMERS,source_birth_arm=q['arm'],source_birth_research_sha=q['research_source_sha'],source_birth_outcome_sha=sha(a.qualification))
  saved_json(a.out,result)
 finally:core.close()
if __name__=='__main__':main()
