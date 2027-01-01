"""Current native runtime only, replay original locked HKB direct 210 cases."""
import argparse,json,random
from pathlib import Path
import numpy as np
from . import hkb_native as original
from .birth import CURRENT_COMMON
from .exposed_requal import SOURCE,sha
from .latest_common_migration import matrices,COMMON_REF,COMMON_TREE
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','manifest','migration','prior','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();m=json.loads(a.manifest.read_text());migration=json.loads(a.migration.read_text());prior=json.loads(a.prior.read_text())
 runtime=runtime_package_sha256(a.root);seed=12623
 assert runtime==CURRENT_COMMON and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve();original.manifest_verify(a.root)
 assert migration['common_ref']==COMMON_REF and migration['common_tree']==COMMON_TREE and migration['current_runtime']==list(runtime)and migration['origin_runtime']==list(SOURCE)==prior['runtime']==m['runtime']
 assert migration['qualification']and migration['prior_B_retained']and migration['exact_state']and migration['global_matrix_exact']and all(g['exact_whole_rows']==6 for g in migration['comparison'].values())
 assert seed==migration['seed']==prior['seed']==m['seed']and sha(a.checkpoint)==m['snapshot_sha']and a.checkpoint.stat().st_size==m['snapshot_bytes']
 assert migration['loaded_pin']==migration['owner_pin']==prior['native_state_pin']==m['owner_pin']and prior['global_matrix_exact']and len(prior['results'])==210
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);pin=obj['pin']
  assert obj['seed']==seed and pin==m['owner_pin']and data_sha256(obj['state'])==pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin and matrices(core)==prior['global_matrix_sha']
  original.OLD_PIN=pin;original.SEED=seed;original.SOURCE=runtime
  x=original.run(core,torch);x.update(scope='latest common exact migrated fallback-trained owner HKB 210-case direct replay, diagnostic only',common_ref=COMMON_REF,common_tree=COMMON_TREE,origin_runtime=SOURCE,migration_sha=sha(a.migration),prior_sha=sha(a.prior))
  assert len(x['results'])==210 and x['global_matrix_exact']and x['native_state_pin']==pin
  key=lambda r:(r['phase'],r['group'],r['source'],r['arm']);old={key(r):r for r in prior['results']};assert len(old)==210
  compare={k:0 for k in ('whole_rows','source_receipt','cue_applications','window_trace','score_trace','free_answer_eos','physical_ticks')}
  for r in x['results']:
   p=old[key(r)];compare['whole_rows']+=p==r
   for k in ('source_receipt','window_trace','score_trace','physical_ticks'):compare[k]+=p[k]==r[k]
   compare['cue_applications']+=p['cue_applied']==r['cue_applied']and p['applications']==r['applications']
   compare['free_answer_eos']+=(p['actual'],p['eos'],p['finish'])==(r['actual'],r['eos'],r['finish'])
  x['migration_compare']=compare;x['theta_exact']=x['theta_sha']==prior['theta_sha'];x['source_prototypes_exact']=x['source_prototypes']==prior['source_prototypes'];x['source_memory_exact']=x['memory_states']==prior['memory_states']and x['changes']==prior['changes']
  saved_json(a.out,x)
 finally:core.close()
if __name__=='__main__':main()
