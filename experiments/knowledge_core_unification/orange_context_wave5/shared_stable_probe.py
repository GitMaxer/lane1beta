#!/usr/bin/env python3
"""Tiny shared-core compatibility probe; not the shared preregistered 72-wave trial."""
from __future__ import annotations
import argparse,json,random,tempfile,shutil,time,hashlib,traceback
from pathlib import Path
import numpy as np
import torch
import panel as rp
from shared_stable_bridge import StableBridge,render
from native_flat_scope import require,pin
from bpe_input import BPECodec
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.data import TokenizedDialogPair

TRAIN=tuple(f'train-{c}-{n}-giver-0'for c,n in ((0,0),(1,0),(0,1),(1,1)))
HELD=tuple(f'held-{c}-{n}-giver'for c,n in ((0,0),(1,0),(0,1),(1,1)))
NEG=('neg-unknown-person','neg-conflicting-relation')
from shared_pins import PINNED

def run(seed,assets,out,modes):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic()
    root=Path(rp.__file__).parent
    actual={p:hashlib.sha256((root/p).read_bytes()).hexdigest()for p in PINNED};require(actual==PINNED,'shared exact source pins')
    codec=BPECodec(assets);fixture=rp.audit();truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts())
    q={x.source_id:x for x in rp.source_panel()}
    report=dict(seed=seed,status='in_progress',shared_commit='7f2f63349d0a348148ecf42826e6daf2cab6f6e3',source_pins=actual,panel_summary=fixture['summary'],source_sha=fixture['source_sha256'],train=TRAIN,held=HELD,negative=NEG,arms={})
    def save():out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    save()
    with tempfile.TemporaryDirectory(prefix='orange06-live-')as tmp:
        d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
        for name in ('vocab.json','merges.txt'):shutil.copyfile(assets/name,target/name)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False
            core.spiking_language_loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(core._id_to_token_raw)==50257,'full vocab')
            core.spiking_language_loop.representation_updates_enabled=False;core.spiking_language_loop.mesh_synapse_updates_enabled=False
            inventory={}
            for sid in (*TRAIN,*HELD,*NEG):
                x=q[sid];a=truth[sid].get('response');ids=core.encode_text(x.prompt);t=core.encode_text(a)if a else []
                require(tuple(ids)==codec.tokens(x.raw)[0]and (a is None or tuple(t)==codec.tokens(a.encode())[0]),'exact source/teacher BPE independently reconstructed')
                require(a is None or a.encode()not in x.raw,'hidden partner raw leakage')
                require(not t or not any(ids[i:i+len(t)]==t for i in range(len(ids)-len(t)+1)),'hidden partner BPE leakage')
                inventory[sid]=dict(prompt=x.prompt,source_ids=ids,answer=a,answer_ids=t,stable_key=x.key,visible_context=x.context.literal,operation=x.operation)
            report['inventory']=inventory
            anchor=core.export_runtime_state();root_sha=data_sha256(anchor);report['root_sha']=root_sha;save()
            for mode in modes:
                core.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False);require(pin(core)==root_sha,'arm root mismatch')
                bridge=StableBridge(core,mode);arm=dict(lessons=[],queries={});report['arms'][mode]=arm;save()
                try:
                    for sid in TRAIN:
                        x=inventory[sid];pair=TokenizedDialogPair('research:orange06_actual',x['source_ids'],x['answer_ids'])
                        before=pin(core);ticks=core.chemistry.tick
                        with bridge.scope(sid,writing=True)as call:
                            wave=core.train_wave_with_neuromodulator_reward([pair],wave_idx=len(arm['lessons'])+1,training_modules=['dendritic','spiking'])
                        require(len(call.writes)==1 and bridge.events==len(arm['lessons'])+1,'actual one teacher trace event')
                        p=wave['pair_training_statuses'];require(len(p)==1,'native pair receipt')
                        arm['lessons'].append(dict(sid=sid,before=before,after=pin(core),ticks=core.chemistry.tick-ticks,native_status=p[0],**render(call)));save()
                        print(seed,mode,sid,call.writes[0]['row'],call.writes[0]['native_global_status'],bridge.tracebank.counts(),flush=True)
                    arm['rows']=len(bridge.rows);arm['facts']=bridge.tracebank.counts();arm['edges']=bridge.index.counts()
                    require(len(bridge.rows)==2 and arm['facts']['events']==4 and arm['facts']['facts']==4,'stable row/fact split not established')
                    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
                    acquired=core.export_runtime_state();sha=data_sha256(acquired)
                    for sid in (*TRAIN,*HELD,*NEG):
                        core.load_runtime_state(acquired,remove_missing_attributes=True,_transactional=False);require(pin(core)==sha,'query owner mismatch')
                        before=core.chemistry.tick
                        with bridge.scope(sid)as call:
                            g=core.pure_neural_generate_response(q[sid].prompt,max_tokens=3,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True)
                        a=inventory[sid]['answer'];s=g.get('pure_weight_generated_response','').strip();f=g.get('generation_finish_reason')
                        arm['queries'][sid]=dict(output=s,finish_reason=f,expected=a,correct=bool(a is not None and s==a and f=='learned_eos'and all(m['eventful']for m in call.mesh)),ticks=core.chemistry.tick-before,**render(call));save()
                        print(seed,mode,sid,repr(s),f,[m['trace_status']for m in call.mesh],flush=True)
                    core.load_runtime_state(acquired,remove_missing_attributes=True,_transactional=False);require(pin(core)==sha,'final query restore')
                    arm['complete']=True;save()
                except BaseException as e:
                    arm['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
                finally:
                    bridge.close();core.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False);require(pin(core)==root_sha,'discard arm root restore');arm['root_restored']=True;save()
            report.update(status='complete',seconds=time.monotonic()-start);save()
        finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=7601);p.add_argument('--modes',nargs='+',choices=('context','sham'),default=('context','sham'));a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.modes)
