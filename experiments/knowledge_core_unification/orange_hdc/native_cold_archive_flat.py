"""Fresh actual source archive then independently constructed exact stock root."""
from pathlib import Path
import argparse,gc,json,random,tempfile,shutil,time,hashlib,traceback
import numpy as np
import torch
import panel as rp
from native_flat_scope import require,pin
from shared_pins import PINNED
from shared_stable_bridge import StableBridge
from relation_acquisition import Experiment,A,AH
from local_margin_credit import CreditPolicy
from fast_compact_tdr import FastTDRWindow
from tdr_compile_archive import save as archive_save
from cold_native_boot import prepare,apply_core
from receipt_serialization import equal
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def configure(core):
 core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False
 loop=core.spiking_language_loop;loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
 return tuple(sorted(core._id_to_token_raw))
def fresh(seed,root,assets):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);target=root/'data'/'gpt2';target.mkdir(parents=True)
 for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
 return Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
def run(seed,assets,out,reference):
 raw=reference.read_bytes();ref=json.loads(raw);stock=ref['arms']['stock'];require(ref['seed']==seed and stock['root_restored']and stock['exact_restored'],'complete prior actual stock reference')
 report=dict(status='in_progress',seed=seed,reference_sha=hashlib.sha256(raw).hexdigest())
 def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 save();pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'exact shared source fixture');panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());sids=A[:2]+AH
 with tempfile.TemporaryDirectory(prefix='orange-hdc150-')as tmp:
  d=Path(tmp);archive=d/'source.tdr'
  t=time.perf_counter();source=fresh(seed,d/'source',assets);report['source_constructor_s']=time.perf_counter()-t;window=None
  try:
   ids=configure(source);require(len(ids)==50257,'actual full source vocabulary');t=time.perf_counter();window=FastTDRWindow(source.vsa_encoder,ids);report['source_compile_s']=time.perf_counter()-t
   t=time.perf_counter();expected,nb=archive_save(window,source.vsa_encoder,archive);report.update(archive_sha=expected,archive_bytes=nb,export_s=time.perf_counter()-t);window.close();save()
  finally:
   if window is not None:window.close()
   source.close();del source,window;gc.collect()
  t=time.perf_counter();core=fresh(seed,d/'receiver',assets);report['receiver_constructor_s']=time.perf_counter()-t;bundle=None;bridge=None;initial=None;root=None
  try:
   receiver_ids=configure(core);require(receiver_ids==ids,'exact independent native receiver token inventory')
   t=time.perf_counter();bundle,cache,times=prepare(core.vsa_encoder,ids,archive,expected);report['cold_stages']=times;t0=time.perf_counter();apply_core(core,bundle,cache);report['apply_s']=time.perf_counter()-t0;bundle.close();bundle=None;report['cold_initialize_s']=time.perf_counter()-t
   initial=core.export_runtime_state();root=data_sha256(initial);loop=core.spiking_language_loop
   report.update(root=root,W=data_sha256(loop.w_projector),initial_tokens=list(loop.token_ids),init_count=int(loop.token_vsa_initialized_count));report['exact_initial_root']=all(report[k]==stock[k]for k in('root','W','initial_tokens','init_count'));save();require(report['exact_initial_root'],'cold archive full native initial root mismatch')
   bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=64)
   report['pre']=ex.evaluate(sids,features_for=sids,max_tokens=3);require(ex.last_eval_verified and pin(core)==root and equal(report['pre'],stock['pre']),'cold actual pre physical parity');save()
   report['lesson']=ex.teach(A[0],1,policy);report['trained_root']=pin(core);require(equal(report['lesson'],stock['lesson'])and report['trained_root']==stock['trained_root'],'cold actual teacher/owner parity');save()
   report['post']=ex.evaluate(sids,features_for=sids,max_tokens=3);require(ex.last_eval_verified and pin(core)==report['trained_root']and equal(report['post'],stock['post']),'cold actual post physical parity');report['status']='complete';report['exact_root_and_physical']=True;save()
  except BaseException as e:report['status']='failed';report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
  finally:
   if bridge is not None:bridge.close()
   if initial is not None:core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);require(pin(core)==root,'exact overall cold owner restore');report['root_restored']=True;save()
   if bundle is not None:bundle.close()
   core.close();gc.collect()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.reference)
