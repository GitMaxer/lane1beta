"""Exact fresh compact boot + native materialized cache against prior stock."""
from pathlib import Path
import argparse,gc,json,random,tempfile,shutil,time,hashlib,traceback
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from native_flat_scope import require,pin
from shared_stable_bridge import StableBridge
from relation_acquisition import Experiment,A,AH
from local_margin_credit import CreditPolicy
from native_init_bundle import NativeInitBundle
from materialized_native_tdr import materialize
from receipt_serialization import equal
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def run(seed,assets,out,reference):
 raw=reference.read_bytes();ref=json.loads(raw);stock=ref['arms']['stock'];require(ref['seed']==seed and stock['root_restored']and stock['exact_restored']and 'post'in stock,'complete prior exact actual stock reference')
 report=dict(status='in_progress',seed=seed,shape=[4,256],reference_sha=hashlib.sha256(raw).hexdigest())
 def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 save();pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'exact shared source fixture');panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());sids=A[:2]+AH
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 with tempfile.TemporaryDirectory(prefix='orange-hdc142-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=Flat(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);bundle=None;bridge=None;initial=None;root=None
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;ids=tuple(sorted(core._id_to_token_raw));t=time.perf_counter()
   bundle=NativeInitBundle(core.vsa_encoder,ids);bundle.apply(loop,core.vsa_encoder,ids);report['compile_s']=time.perf_counter()-t
   t0=time.perf_counter();core._tdr_index_cache=materialize(bundle.window,core.vsa_encoder);report['materialize_s']=time.perf_counter()-t0;bundle.close();bundle=None
   report['initialize_s']=time.perf_counter()-t;initial=core.export_runtime_state();root=data_sha256(initial)
   report.update(root=root,W=data_sha256(loop.w_projector),initial_tokens=list(loop.token_ids),init_count=int(loop.token_vsa_initialized_count));report['exact_initial_root']=all(report[k]==stock[k]for k in('root','W','initial_tokens','init_count'));save()
   require(report['exact_initial_root'],'exact full owner initial root remains mismatched')
   bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=64)
   report['pre']=ex.evaluate(sids,features_for=sids,max_tokens=3);require(ex.last_eval_verified and pin(core)==root and equal(report['pre'],stock['pre']),'actual stock pre physical receipt parity');save()
   report['lesson']=ex.teach(A[0],1,policy);report['trained_root']=pin(core);require(equal(report['lesson'],stock['lesson'])and report['trained_root']==stock['trained_root'],'actual native teacher/owner parity');save()
   report['post']=ex.evaluate(sids,features_for=sids,max_tokens=3);require(ex.last_eval_verified and pin(core)==report['trained_root']and equal(report['post'],stock['post']),'actual native post physical parity');save()
   report['status']='complete';report['exact_root_and_physical']=True
  except BaseException as e:report['status']='failed';report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
  finally:
   if bridge is not None:bridge.close()
   if initial is not None:core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);require(pin(core)==root,'exact overall owner restore');report['root_restored']=True;save()
   if bundle is not None:bundle.close()
   core.close();gc.collect()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.reference)
