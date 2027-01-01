"""Fresh read-only native 2 width x 2 basis x 2 ONSET preflight."""
import argparse,random,json,time,tempfile,shutil,hashlib,traceback
from pathlib import Path
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge
from native_flat_scope import require,pin,t_sha
from relation_acquisition import Experiment,A,AH
from bpe_input import BPECodec
from native_identity_map import NativeIdentityMAP
from native_onset_kernel_contrast import OnsetKernelContrast
from nested_width_binding import init
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

WIDTHS=(256,512);BASES=('stock','nested');MODES=('raw_square','absolute_linear');SEED=24017
def run(assets,out):
    require(not out.exists(),'refuse overwriting prospective evidence')
    start=time.monotonic();codec=BPECodec(assets)
    pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
    panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());sids=A+AH
    report=dict(status='in_progress',seed=SEED,widths=WIDTHS,bases=BASES,modes=MODES,source_pins=pins,sources=sids,arms={},torch_version=str(torch.__version__),asset_sha={n:hashlib.sha256((assets/n).read_bytes()).hexdigest()for n in ('vocab.json','merges.txt')})
    def save():
        p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
    save()
    for width in WIDTHS:
        random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
        with tempfile.TemporaryDirectory(prefix=f'orange-hdc240-{width}-')as tmp:
            d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
            for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
            core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,width),speech_representation='coincidence',collect_telemetry=False)
            try:
                core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False
                loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(loop.token_ids)==50257 and loop.mesh_vector_encoder.shape==(width,256),'native full vocabulary and exact width')
                loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
                for sid in sids:
                    q=panel[sid];ids=core.encode_text(q.prompt);answer=truth[sid]['response'];t0=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t0)==1 and answer.encode()not in q.raw and t0[0]not in ids,'teacher absent from actual observed source')
                initial=core.export_runtime_state();root=data_sha256(initial);wsha=t_sha(loop.w_projector);ids_sha=data_sha256(tuple(loop.token_ids))
                report.setdefault('owners',{})[str(width)]=dict(root=root,W=wsha,vocab=ids_sha,stock_E=t_sha(loop.mesh_vector_encoder),stock_T=t_sha(loop.temporal_encoder));save()
                for base in BASES:
                    for mode in MODES:
                        key=f'{width}:{base}:{mode}';a=dict(status='in_progress',width=width,basis=base,mode=mode);report['arms'][key]=a;save()
                        core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);require(pin(core)==root,'matched pristine width root')
                        if base=='nested':
                            E,T=init(width,SEED);loop.mesh_vector_encoder.copy_(E.reshape(width,256));loop.temporal_encoder.copy_(T)
                        require(t_sha(loop.w_projector)==wsha,'unchanged actual vocabulary projector')
                        a.update(root=pin(core),W=wsha,E=t_sha(loop.mesh_vector_encoder),T=t_sha(loop.temporal_encoder),effective_basis_sha=t_sha(loop.mesh_vector_encoder.reshape(-1,128,256).sum(0)),effective_basis=loop.mesh_vector_encoder.reshape(-1,128,256).sum(0).tolist());save()
                        bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);p=OnsetKernelContrast(loop,mode);m=NativeIdentityMAP(core,bridge,'context_only')
                        try:
                            with p.scope(),m.scope():
                                v=ex.evaluate(sids,features_for=sids,max_tokens=1)
                            require(pin(core)==a['root'] and t_sha(loop.w_projector)==wsha,'read-only exact current owner')
                            for sid,q in v.items():
                                r=q['rows'][0];require(r['position']==0,'first native row')
                                f=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(f)==r['feature_sha'],'actual full first feature')
                                if r['eventful']:
                                    scores=f@loop.w_projector
                                    r['score_replay_exact']=t_sha(scores)==r['scores_sha']
                                    r['winner_replay_exact']=int(loop.token_ids[int(scores.argmax())])==r['winner']
                                else:r['score_replay_exact']=None;r['winner_replay_exact']=None
                            a.update(evaluations=v,map_receipts=m.summary,onset_counts=p.counts,onset_receipts=p.rows,read_root_restored=True,status='complete');save();print(key,'eventful',sum(q['rows'][0]['eventful']for q in v.values()),'ticks',sum(q['ticks']for q in v.values()),flush=True)
                        except BaseException as e:
                            a.update(status='failed',failure=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc()));save();raise
                        finally:
                            bridge.close();ex.restore(initial,root);a['stock_root_restored']=True;save()
                require(pin(core)==root,'outer width root restored');report['owners'][str(width)]['restored']=True;save()
            finally:core.close()
    report.update(status='complete',seconds=time.monotonic()-start);save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);run(a.assets,a.out)
