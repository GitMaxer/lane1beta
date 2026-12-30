"""Full actual disposable Flat boot/physical parity; exact BPE source bundle opt-in."""
from pathlib import Path
import argparse,contextlib,gc,json,random,tempfile,shutil,time,hashlib,traceback
from unittest.mock import patch
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from native_flat_scope import require,pin
from shared_stable_bridge import StableBridge
from relation_acquisition import Experiment,A,AH,B,BH,EOS
from local_margin_credit import CreditPolicy
from native_init_bundle import NativeInitBundle
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def run(seed,assets,out):
 report=dict(status='in_progress',seed=seed,shape=[4,256],arms={});
 def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 save();pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'exact shared source fixture');panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());sids=A[:2]+AH;report['sources']=sids
 for mode in ('stock','compact'):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);arm={};report['arms'][mode]=arm;save()
  with tempfile.TemporaryDirectory(prefix='orange-hdc54-')as tmp:
   d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
   for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
   core=Flat(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);bundle=None;bridge=None;initial=None;root=None
   try:
    core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;ids=tuple(sorted(core._id_to_token_raw));require(len(ids)==50257,'actual full BPE inventory');t=time.perf_counter()
    if mode=='stock':loop.ensure_tokens(ids);core._tdr_index().ensure_vocab(ids)
    else:bundle=NativeInitBundle(core.vsa_encoder,ids);bundle.apply(loop,core.vsa_encoder,ids)
    arm['initialize_s']=time.perf_counter()-t;initial=core.export_runtime_state();root=data_sha256(initial);arm.update(root=root,W=data_sha256(loop.w_projector),initial_tokens=list(loop.token_ids),init_count=int(loop.token_vsa_initialized_count));save()
    if mode=='compact':require(all(arm[k]==report['arms']['stock'][k]for k in('root','W','initial_tokens','init_count')),'exact full owner initial root mismatch')
    bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=64);old_method=Flat._tdr_index
    def scoped_index(owner):return bundle.window.index if owner is core else old_method(owner)
    with (patch.object(Flat,'_tdr_index',scoped_index)if bundle is not None else contextlib.nullcontext()):
     if bundle is not None:bundle.window._check(core.vsa_encoder)
     arm['pre']=ex.evaluate(sids,features_for=sids,max_tokens=3);require(ex.last_eval_verified and pin(core)==root,'exact read-only initial owner');save()
     if bundle is not None:bundle.window._check(core.vsa_encoder);require(arm['pre']==report['arms']['stock']['pre'],'actual pre physical receipt parity')
     arm['lesson']=ex.teach(A[0],1,policy);arm['trained_root']=pin(core);save()
     if bundle is not None:bundle.window._check(core.vsa_encoder);require(arm['lesson']==report['arms']['stock']['lesson']and arm['trained_root']==report['arms']['stock']['trained_root'],'actual native teacher/owner parity')
     arm['post']=ex.evaluate(sids,features_for=sids,max_tokens=3);require(ex.last_eval_verified and pin(core)==arm['trained_root'],'exact read-only trained owner');save()
     if bundle is not None:bundle.window._check(core.vsa_encoder);require(arm['post']==report['arms']['stock']['post'],'actual post physical parity')
    arm['exact_restored']=True
   except BaseException as e:arm['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:
    if bridge is not None:bridge.close()
    if initial is not None:
     core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);require(pin(core)==root,'exact overall owner restore');arm['root_restored']=True;save()
    if bundle is not None:bundle.close()
    core.close();del initial,core,bundle;gc.collect()
 report['status']='complete';report['exact_root_and_physical']=True;save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out)
