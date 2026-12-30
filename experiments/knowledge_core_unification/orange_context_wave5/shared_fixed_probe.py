#!/usr/bin/env python3
"""Independent tiny acquired-owner context/sham/repeat and fact-source revocation."""
from __future__ import annotations
import argparse,json,random,tempfile,shutil,time,hashlib
from pathlib import Path
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge,render
from native_flat_scope import require,pin,trace_pin
from pilot_scope import capture_bank
from bpe_input import BPECodec
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.data import TokenizedDialogPair

TRAIN=('train-0-0-giver-0','train-1-0-giver-0');READ=('held-0-0-giver','held-1-0-giver')
def run(seed,assets,out):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets)
    pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
    declarations={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts())
    report=dict(status='in_progress',seed=seed,source_pins=pins,train=TRAIN,queries=READ,lessons=[],comparisons={},revocation={})
    def save():out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    save()
    with tempfile.TemporaryDirectory(prefix='orange08-fixed-')as tmp:
        d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
        for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False
            loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(core._id_to_token_raw)==50257,'full BPE vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
            initial=core.export_runtime_state();root_sha=data_sha256(initial);report['root_sha']=root_sha;bridge=StableBridge(core,'context');save()
            try:
                for sid in TRAIN:
                    q=declarations[sid];a=truth[sid]['response'];ids=core.encode_text(q.prompt);target_ids=core.encode_text(a)
                    require(tuple(ids)==codec.tokens(q.raw)[0]and tuple(target_ids)==codec.tokens(a.encode())[0]and a.encode()not in q.raw and not any(ids[i:i+len(target_ids)]==target_ids for i in range(len(ids)-len(target_ids)+1)),'actual query-only BPE')
                    before=core.chemistry.tick
                    with bridge.scope(sid,writing=True)as call:
                        wave=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('research:orange08_fixed',ids,target_ids)],wave_idx=len(report['lessons'])+1,training_modules=['dendritic','spiking'])
                    report['lessons'].append(dict(sid=sid,ticks=core.chemistry.tick-before,native_status=wave['pair_training_statuses'][0],**render(call)));save()
                require(len(bridge.rows)==1 and bridge.tracebank.counts()['facts']==2,'one stable row, two actual contextual traces')
                core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
                snapshot=core.export_runtime_state();sha=data_sha256(snapshot);bank=capture_bank(bridge.ro).digest();trace=trace_pin(bridge.ro);report.update(acquired_sha=sha,bank_sha=bank,trace_sha=trace);save()
                def onset(sid,mode):
                    bridge.mode=mode;core.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);require(pin(core)==sha,'fixed acquired owner mismatch');before=core.chemistry.tick
                    with bridge.scope(sid)as call:
                        g=core.pure_neural_generate_response(declarations[sid].prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True)
                    require(call.mesh and call.reads,'missing actual onset')
                    require(capture_bank(bridge.ro).digest()==bank and trace_pin(bridge.ro)==trace,'read modified stored row/trace')
                    return dict(mode=mode,owner_sha=sha,ticks=core.chemistry.tick-before,selected_token=g.get('last_selected_decoder_token_id'),output=g.get('pure_weight_generated_response'),finish=g.get('generation_finish_reason'),**render(call))
                for sid in READ:
                    entries=[onset(sid,mode)for mode in ('context','sham','context')];report['comparisons'][sid]=entries;save();print(sid,[(e['mode'],e['selected_token'],e['mesh'][0]['trace_status'])for e in entries],flush=True)
                core.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);require(pin(core)==sha,'revoke anchor restore')
                q=declarations[READ[0]];w=next(w for w in rp.observed_facts()if w.context.literal==q.context.literal and w.giver.literal==q.cue.literal)
                bridge.fact_sources.revoke(f'{w.source_id}:{w.context.role}:{w.context.start}')
                require(pin(core)==sha and capture_bank(bridge.ro).digest()==bank and trace_pin(bridge.ro)==trace,'source-only revoke changed owner');report['revocation']['source_id']=w.source_id
                for sid in READ:
                    report['revocation'][sid]=onset(sid,'context');save();print('revoked',sid,[m['trace_status']for m in report['revocation'][sid]['mesh']],flush=True)
                report['status']='complete'
            except BaseException as e:
                report['failure']=dict(kind=type(e).__name__,reason=str(e));save();raise
            finally:
                bridge.close();core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);require(pin(core)==root_sha,'discard arm root restore');report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
        finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=7603);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out)
