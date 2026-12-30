#!/usr/bin/env python3
"""Small common-A acquisition gate on actual shared cue-only relation path.
Not the peer A72. Two contexts / one stable identity, two authored wrappers,
fixed six waves. No held-out learning or seed selection. If and only if a
binding is actually acquired, an optional same-owner B fork may follow.
"""
from __future__ import annotations
import argparse,json,random,tempfile,shutil,time,hashlib,traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge,render
from native_flat_scope import require,pin,t_sha,trace_pin
from pilot_scope import capture_bank
from bpe_input import BPECodec
from local_margin_credit import CreditPolicy
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.data import TokenizedDialogPair

A=tuple(f'train-{c}-0-giver-{w}'for c,w in ((0,0),(1,0),(0,1),(1,1)))
AH=('held-0-0-giver','held-1-0-giver')
B=tuple(f'train-{c}-1-giver-{w}'for c,w in ((0,0),(1,0),(0,1),(1,1)))
BH=('held-0-1-giver','held-1-1-giver')
EOS=50256

def strict(results):return {sid:r['correct']for sid,r in results.items()}
def slot_acquired(results,train=A):
    return [c for c in (0,1)if all(results[s]['correct']for s in train if s.startswith(f'train-{c}-'))]

class Experiment:
    def __init__(self,core,bridge,panel,teacher,report,save):self.core=core;self.bridge=bridge;self.panel=panel;self.teacher=teacher;self.report=report;self.save=save
    def readonly(self):
        c=self.core;c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    def restore(self,snap,sha):
        self.core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);require(pin(self.core)==sha,'exact owner restore')
    def evaluate(self,sids,*,features_for=(),max_tokens=4):
        c=self.core;loop=c.spiking_language_loop;bridge=self.bridge
        state=c.export_runtime_state();root=data_sha256(state);self.last_eval_owner=root;self.last_eval_verified=False;bank=capture_bank(bridge.ro).digest();trace=trace_pin(bridge.ro);side=(bridge.events,bridge.tracebank.counts())
        self.readonly();frozen=c.export_runtime_state();sha=data_sha256(frozen);results={}
        try:
            for sid in sids:
                self.restore(frozen,sha);q=self.panel[sid];target=self.teacher[sid]['response'];expected=list(c.encode_text(target))+[EOS];rows=[];before=c.chemistry.tick
                original=c._language_token_components
                def observe(*args,**kw):
                    prefix=tuple(args[1]if len(args)>1 else kw['prefix']);pos=int(args[2]if len(args)>2 else kw['pos'])
                    heads,frame,_,tokens=rep=original(*args,**kw);scores=heads.get('mesh_decoder',heads.get('spiking'));x=loop.decoder_input(loop.last_features).detach().cpu().contiguous().clone()
                    require(isinstance(scores,torch.Tensor)and scores.numel()==len(tokens)==50257 and tuple(tokens)==tuple(loop.token_ids),'actual full native score order');s=scores.detach().cpu().reshape(-1);winner=int(tokens[int(s.argmax())]);row=dict(prefix=list(prefix),position=pos,winner=winner,feature_sha=t_sha(x),scores_sha=t_sha(s),frame_ticks=[f.tick_id for f in frame.zone_event_frames],eventful=bool(loop.last_spike_nonzero))
                    if pos<len(expected)and list(prefix)==expected[:pos]:
                        y=expected[pos];idx=loop.token_to_col[y];eos=loop.token_to_col[EOS];other=s.clone();other[idx]=-torch.inf;row.update(target=y,target_margin=float(s[idx]-other.max()),target_minus_eos=float(s[idx]-s[eos])if y!=EOS else None)
                        if sid in features_for:row['feature']=x.tolist()
                    rows.append(row);return rep
                with patch.object(c,'_language_token_components',observe):
                    with bridge.scope(sid,route='source_fallback',source_policy='source_only')as call:
                        g=c.pure_neural_generate_response(q.prompt,max_tokens=max_tokens,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True)
                output=g.get('pure_weight_generated_response','').strip();finish=g.get('generation_finish_reason');correct=bool(output==target and finish=='learned_eos'and all(m['eventful']for m in call.mesh) and len(rows)==len(expected) and all(r.get('target')==r['winner'] for r in rows))
                require(capture_bank(bridge.ro).digest()==bank and trace_pin(bridge.ro)==trace and (bridge.events,bridge.tracebank.counts())==side,'free read modified bank/trace or sidecar')
                results[sid]=dict(expected=target,expected_ids=expected,output=output,finish=finish,correct=correct,ticks=c.chemistry.tick-before,rows=rows,**render(call))
        finally:
            self.restore(state,root);self.last_eval_verified=True
        return results
    def teach(self,sid,index,policy):
        c=self.core;q=self.panel[sid];a=self.teacher[sid]['response'];before=c.chemistry.tick;n=len(policy.receipts)
        with policy.scope(c.spiking_language_loop,EOS):
            with self.bridge.scope(sid,writing=True,route='source_fallback',source_policy='source_only',writer_source='native')as call:
                wave=c.train_wave_with_neuromodulator_reward([TokenizedDialogPair('research:orange09B_acquisition',c.encode_text(q.prompt),c.encode_text(a))],wave_idx=index,training_modules=['dendritic','spiking'])
        require(len(call.writes)==1 and len(wave['pair_training_statuses'])==1,'actual lesson receipt')
        return dict(sid=sid,ticks=c.chemistry.tick-before,native_status=wave['pair_training_statuses'][0],credit=policy.receipts[n:],**render(call))

def run(seed,assets,out,mode,waves,continue_b,shape,dose_probe=False,deadline_epoch=None,min_b_seconds=900,legacy_b_witness=False):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets)
    pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
    panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts())
    report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,mode=mode,a_waves=waves,legacy_b_witness=legacy_b_witness,A=A,AH=AH,B=B,BH=BH,lessons=[],evaluations={},B_arms={})
    def save():out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    save()
    with tempfile.TemporaryDirectory(prefix='orange09B-acquisition-')as tmp:
        d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
        for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False
            loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(loop.token_ids)==50257,'full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
            for sid in (*A,*AH,*B,*BH):
                q=panel[sid];ids=core.encode_text(q.prompt);a=truth[sid]['response'];t=core.encode_text(a);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and a.encode()not in q.raw and t[0]not in ids,'actual answer absent from observed source')
            initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy(mode,cap=256);save()
            try:
                report['evaluations']['0']=ex.evaluate(A+AH);save();print(seed,mode,'baseline',strict(report['evaluations']['0']),flush=True)
                for wave in range(1,waves+1):
                    # Fixed alternating interleaving, no response-driven ordering.
                    for sid in A:
                        rec=ex.teach(sid,len(report['lessons'])+1,policy);rec['wave']=wave;report['lessons'].append(rec);save()
                    if wave%2==0 or wave==waves:
                        r=ex.evaluate(A+AH,features_for=A);report['evaluations'][str(wave)]=r;save();print(seed,mode,'wave',wave,strict(r),flush=True)
                last=report['evaluations'][str(waves)];slots=slot_acquired(last);report['A_gate']=dict(full=all(last[s]['correct']for s in A),acquired_slots=slots,held_correct=sum(last[s]['correct']for s in AH),train_correct=sum(last[s]['correct']for s in A));save()
                if continue_b and slots and (deadline_epoch is None or time.time()+min_b_seconds<deadline_epoch):
                    from current_witness_fork import run_b_fork
                    run_b_fork(ex,slots,waves=3)
                elif continue_b and slots:report['B_gate']='deadline_before_fork'
                else:report['B_gate']='no_successful_A_binding'if not slots else 'acquisition_only'
                if dose_probe and (deadline_epoch is None or time.time()+300<deadline_epoch):
                    from input_dose_probe import probe
                    def save_dose(v):report['dose']=v;save()
                    report['dose']=probe(ex,A[:2],save_dose);save()
                report['status']='complete'
            except BaseException as e:
                report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
            finally:
                bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
        finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=('stock','waterfill'),default='waterfill');p.add_argument('--waves',type=int,default=6);p.add_argument('--shape',type=int,nargs=2,default=(4,256));p.add_argument('--continue-b',action='store_true');p.add_argument('--dose-probe',action='store_true');p.add_argument('--deadline-epoch',type=float);p.add_argument('--min-b-seconds',type=int,default=900);p.add_argument('--legacy-b-witness',action='store_true');a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.mode,a.waves,a.continue_b,a.shape,a.dose_probe,a.deadline_epoch,a.min_b_seconds,a.legacy_b_witness)
