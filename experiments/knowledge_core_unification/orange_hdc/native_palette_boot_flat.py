"""Exact fresh actual Flat palette projector boot against prior source reference."""
import argparse,json,random,tempfile,shutil,time,hashlib,traceback
from pathlib import Path
import numpy as np
import torch
import panel as rp
from native_flat_scope import require,pin
from shared_pins import PINNED
from shared_stable_bridge import StableBridge
from relation_acquisition import Experiment,A,AH,B,BH
from native_identity_map import NativeIdentityMAP
from local_margin_credit import CreditPolicy
from receipt_serialization import equal
from transition_palette_archive import load,apply
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
def run(seed,assets,out,archive,manifest,reference):
    raw=reference.read_bytes();ref=json.loads(raw);m=json.loads(manifest.read_text());require(ref['status']=='complete'and ref['seed']==seed and m['status']=='complete'and m['seed']==seed,'reviewed original actual source and independent palette artifact')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();report=dict(status='in_progress',seed=seed,archive_sha=m['archive_sha'],archive_bytes=m['archive_bytes'],reference_sha=hashlib.sha256(raw).hexdigest(),lessons=[])
    def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
    save();pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED==ref['source_pins'],'exact fixed shared source fixtures')
    panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());sids=A+AH+B+BH
    with tempfile.TemporaryDirectory(prefix='orange-hdc184-')as tmp:
        d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
        for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
        t=time.perf_counter();core=Flat(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);report['constructor_s']=time.perf_counter()-t;initial=None;bridge=None;root=None
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;ids=tuple(sorted(core._id_to_token_raw));require(not hasattr(core,'_tdr_index_cache'),'original native lazy cache absent')
            t=time.perf_counter();b=load(archive,core.vsa_encoder,m['archive_sha']);report['load_expand_s']=time.perf_counter()-t;require(b.ids==ids and b.full_W_sha==m['full_W_sha'],'exact full actual native token/value inventory')
            t=time.perf_counter();apply(loop,core.vsa_encoder,b,m['archive_sha']);report['apply_s']=time.perf_counter()-t;del b;require(not hasattr(core,'_tdr_index_cache'),'original native lazy cache still absent')
            loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
            for sid in sids:
                q=panel[sid];tok=core.encode_text(q.prompt);answer=truth[sid]['response'];a=core.encode_text(answer);require(len(a)==1 and answer.encode()not in q.raw and a[0]not in tok,'actual observed source answer absent')
            initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;report['exact_original_initial_root']=root==ref['root_sha'];save();require(report['exact_original_initial_root'],'actual cold palette initial complete native root mismatch')
            bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=256);m0=NativeIdentityMAP(core,bridge,'context_only')
            with m0.scope():
                report['pre']=ex.evaluate(sids,features_for=sids);require(equal(report['pre'],ref['A_evaluations']['0']),'actual palette pre free reference');save()
                for wave in(1,2):
                    for sid in A:
                        r=ex.teach(sid,len(report['lessons'])+1,policy);r.update(phase='A',wave=wave);require(equal(r,ref['A_lessons'][len(report['lessons'])]),'actual palette native teacher reference');report['lessons'].append(r);save()
                report['post']=ex.evaluate(sids,features_for=sids);require(equal(report['post'],ref['A_evaluations']['A2']),'actual palette post free reference');report['trained_root']=pin(core)
            report.update(status='complete',exact_physical_reference=True);save()
        except BaseException as e:report.update(status='failed',failure=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc()));save();raise
        finally:
            if bridge is not None:bridge.close()
            if initial is not None:core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);require(pin(core)==root,'exact overall palette original root restore');report['root_restored']=True
            report['seconds']=time.monotonic()-start;save();core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.archive,a.manifest,a.reference)
