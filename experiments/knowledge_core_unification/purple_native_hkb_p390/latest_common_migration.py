"""Read-only exact raw-state migration qualification on latest verified common."""
import argparse,json,random,re
from pathlib import Path
import numpy as np
from .birth import CURRENT_COMMON
from .exposed_requal import SOURCE,sha
from .fit_stop import SEEDS as FIT_SEEDS,ARMS as FIT_ARMS,CHECKS,fit_gate,stop_at
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from .summarize_prospective_32 import first_loss
from collections import Counter
COMMON_REF='1f7c2c91686a3701b5ee939dba569efe0181380a'
COMMON_TREE='cadfc16ff6c8ab05f25287ca7455eddc26a9dc3e'

def matrices(core):
 owner=core.spiking_language_loop
 out={'projector':owner.w_projector,'sdr_projection':core.vsa_encoder.w_proj,'router':core.moe_cortex.w_router,'mesh_zone':core.moe_cortex.synaptic_mesh.zone_connection_weights,'mesh_rec':core.moe_cortex.synaptic_mesh.recurrent_connection_weights}
 for i,col in enumerate(core.moe_cortex.columns):
  for name in ('w_ff','w_fb','w_rec'):
   syn=getattr(col,name)
   for k in ('w_slow','w_fast'):out[f'{i}:{name}:{k}']=getattr(syn,k)
  for k in ('w_syn','w_apical_gate'):
   if hasattr(col.dendrite,k):out[f'{i}:dendrite:{k}']=getattr(col.dendrite,k)
 return data_sha256(out)
def safe_error(exc):return dict(error_type=type(exc).__name__,reason=re.sub(r'/workspace/[^\s\'"]+','[private-path]',str(exc))[:500])
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','manifest','qualification','confirmation','direct-evidence','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();q=json.loads(a.qualification.read_text());m=json.loads(a.manifest.read_text());b=json.loads(a.confirmation.read_text());direct=json.loads(a.direct_evidence.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root)
 assert runtime==CURRENT_COMMON and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 assert list(SOURCE)==q['runtime']==m['runtime']==direct['runtime']and q['qualified']and seed==m['seed']==b['seed']==direct['seed']
 assert sha(a.qualification)==m['outcome_sha']and sha(a.confirmation)==m['confirmation_sha']==q['confirmation_sha']and sha(a.checkpoint)==m['snapshot_sha']and a.checkpoint.stat().st_size==m['snapshot_bytes']
 if q['arm']=='hmt12-fallback':
  assert seed==12623 and q['panels'][-1]['scores']=={'old':6,'monitor':6}and q['panels'][-1]['wave']==32
  origin=dict(q['panels'][-1]['groups'],confirmation=b['panels'][-1]['rows']);projector=q['panels'][-1]['projector_sha'];origin_pin=b['panels'][-1]['pin'];policy=q['arm']
 else:
  assert seed in FIT_SEEDS and q['arm']in FIT_ARMS and q['scores']=={'old':6,'monitor':6}and m['qualified']
  n=q['stop_wave'];assert [c['wave']for c in q['fit_checks']]==[i for i in CHECKS if i<=n]and all(c['fit_gate']==fit_gate(c['rows'])for c in q['fit_checks'])
  assert n==(32 if q['arm']=='fixed32'else stop_at([(c['wave'],c['fit_gate'])for c in q['fit_checks']]))
  assert sha(Path(__file__).with_name('fit_stop.py'))==m['script_sha']
  origin=dict(q['groups'],confirmation=b['rows']);projector=q['projector_sha'];origin_pin=b['pin'];policy=q['arm']
 assert q['final_pin']==m['owner_pin']==direct['native_state_pin']==origin_pin and direct['global_matrix_exact']and len(direct['results'])==210
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 report=dict(scope='exact-source migration diagnostic, not independent birth or HKB transfer',seed=seed,origin_policy=policy,origin_runtime=SOURCE,current_runtime=runtime,common_ref=COMMON_REF,common_tree=COMMON_TREE,owner_pin=origin_pin,physical_ticks=0,qualification=False)
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 try:core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 except Exception as exc:
  report.update(refusal='current_source_constructor_boundary',**safe_error(exc));saved_json(a.out,report);return
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
  assert obj['seed']==seed and obj['pin']==origin_pin and data_sha256(obj['state'])==origin_pin
  try:
   core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
   torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
   pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
   loaded=pin();report.update(loaded_pin=loaded,exact_state=loaded==origin_pin)
   if loaded!=origin_pin:
    report['refusal']='current_source_changed_raw_state_pin';saved_json(a.out,report);return
   W=matrices(core);wp=data_sha256(core.spiking_language_loop.w_projector);report.update(global_matrix_exact=W==direct['global_matrix_sha'],projector_exact=wp==projector)
   if W!=direct['global_matrix_sha']or wp!=projector:
    report['refusal']='current_source_changed_matrix_bytes';saved_json(a.out,report);return
  except Exception as exc:
   report.update(refusal='current_source_state_api_boundary',**safe_error(exc));saved_json(a.out,report);return
  groups={}
  for name,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
   try:
    rs=test_rows(core,cases,torch);assert pin()==loaded and matrices(core)==W
   except Exception as exc:
    report.update(refusal='current_source_native_evaluation_boundary',sealed_groups=groups,failed_group=name,**safe_error(exc))
    saved_json(a.out,report);return
   groups[name]=rs;report['physical_ticks']+=sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for r in rs);print(name,sum(r['free_correct']for r in rs),flush=True)
  cmp={}
  for g,rs in groups.items():
   old={r['source']:r for r in origin[g]};assert old.keys()=={r['source']for r in rs}
   cmp[g]=dict(origin_correct=sum(r['free_correct']for r in old.values()),current_correct=sum(r['free_correct']for r in rs),prior_correct_retained=sum(old[r['source']]['free_correct']and r['free_correct']for r in rs),exact_whole_rows=sum(old[r['source']]==r for r in rs),exact_free_outputs=sum((old[r['source']]['free_ids'],old[r['source']]['free_eos'],old[r['source']]['finish'])==(r['free_ids'],r['free_eos'],r['finish'])for r in rs),first_loss=Counter(first_loss(r)for r in rs))
  report.update(groups=groups,comparison=cmp,qualification=cmp['old']['current_correct']==cmp['monitor']['current_correct']==6,prior_B_retained=cmp['confirmation']['prior_correct_retained']==cmp['confirmation']['origin_correct'],global_matrix_exact=True,raw_state_rollback_exact=True)
  saved_json(a.out,report)
 finally:core.close()
if __name__=='__main__':main()
