"""Fresh exact-root 2x2 native ONSET parity/power contrast; no held-based choice."""
import argparse,random,json,time,tempfile,shutil,hashlib,traceback
from pathlib import Path
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge
from native_flat_scope import require,pin
from relation_acquisition import Experiment,A,AH,B,BH,strict
from bpe_input import BPECodec
from local_margin_credit import CreditPolicy
from native_identity_map import NativeIdentityMAP,ANCHOR
from native_onset_kernel_contrast import OnsetKernelContrast,FACTORIAL_MODES
from bridge_checkpoint import BridgeCheckpoint
from receipt_serialization import equal
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

def run(seed,assets,out,modes):
    require(seed==22217 and tuple(modes)==FACTORIAL_MODES,'fixed prospective seed and complete factor order')
    require(not out.exists(),'refuse overwriting native evidence')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets)
    pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
    panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());shape=(4,256)
    require(all(panel[s].cue.literal==ANCHOR for s in A+AH),'exact anchored old source')
    report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,A=A,AH=AH,B=B,BH=BH,waves=2,b_waves=3,modes=modes,arms={})
    def save():
        p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
    save()
    with tempfile.TemporaryDirectory(prefix='orange-hdc223-')as tmp:
        d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
        for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(loop.token_ids)==50257,'native full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
            for sid in A+AH+B+BH:
                q=panel[sid];ids=core.encode_text(q.prompt);answer=truth[sid]['response'];t0=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t0)==1 and answer.encode()not in q.raw and t0[0]not in ids,'teacher absent from actual observed source')
            initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;save()
            for mode in modes:
                core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);require(pin(core)==root,'matched original owner root');bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=256)
                arm=dict(status='in_progress',initial_root_sha=pin(core),lessons=[],evaluations={});report['arms'][mode]=arm;p=OnsetKernelContrast(loop,mode);save()
                try:
                    with p.scope():
                        m=NativeIdentityMAP(core,bridge,'context_only')
                        with m.scope():
                            arm['evaluations']['0']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);save()
                            for wave in (1,2):
                                for sid in A:
                                    z=ex.teach(sid,len(arm['lessons'])+1,policy);z.update(phase='A',wave=wave);arm['lessons'].append(z);save()
                            last=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);arm['evaluations']['A2']=last;save();print(seed,mode,'A2',strict(last),flush=True)
                        arm['A_map_receipts']=m.summary;arm['A_gate']=dict(train=sum(last[s]['correct']for s in A),held=sum(last[s]['correct']for s in AH),full=all(last[s]['correct']for s in A+AH))
                        cp=BridgeCheckpoint(core,bridge);arm['B_root']=dict(owner_sha=cp.owner,sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace);m=NativeIdentityMAP(core,bridge,'identity_context');save()
                        with m.scope():
                            before=ex.evaluate(A+AH,features_for=A+AH);require(equal(before,{s:last[s]for s in A+AH}),'anchored A exact before B');arm['A_pre_exact']=True;arm['B_zero']=ex.evaluate(B+BH,features_for=B+BH);save()
                            for wave in (1,2,3):
                                for sid in B:
                                    z=ex.teach(sid,len(arm['lessons'])+1,policy);z.update(phase='B',wave=wave);arm['lessons'].append(z);save()
                                if wave in (1,3):
                                    q=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);arm['evaluations']['B'+str(wave)]=q;save();print(seed,mode,'B',wave,strict(q),flush=True)
                        arm['B_map_receipts']=m.summary;final=arm['evaluations']['B3'];prev=[s for s in A+AH if last[s]['correct']];arm['outcome']=dict(A_previous=len(prev),A_retained=sum(final[s]['correct']for s in prev),A_all=sum(final[s]['correct']for s in A+AH),B_all=sum(final[s]['correct']for s in B+BH));save()
                        neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner');old_truth=ex.teacher;ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
                        try:
                            ns=NativeIdentityMAP(core,bridge,'identity_context')
                            with ns.scope():arm['negative']=ex.evaluate(neg,max_tokens=3)
                            arm['negative_map_receipts']=ns.summary
                        finally:ex.teacher=old_truth
                        arm['B_root_restored']=cp.restore();require(arm['B_root_restored']==arm['B_root'],'exact common A checkpoint restore');arm['onset_counts']=p.counts;arm['onset_receipts']=p.rows;save()
                    arm['status']='complete'
                except BaseException as e:
                    arm['status']='failed';arm['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
                finally:
                    bridge.close();ex.restore(initial,root);arm['root_restored']=True;save()
            report['status']='complete';report['root_restored']=all(x['root_restored']for x in report['arms'].values());report['seconds']=time.monotonic()-start;save()
        finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);run(22217,a.assets,a.out,FACTORIAL_MODES)
