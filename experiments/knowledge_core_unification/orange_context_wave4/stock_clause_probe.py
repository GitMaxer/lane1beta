#!/usr/bin/env python3
"""Orange-09A: actual stock clause route and fail-closed provenance.

Fixed shared four training prompts; cold stock gate first. If cold native
fallback drops the cue, do not claim stock acquisition. Use the already
qualified controlled route only as a labelled acquired-owner fixture for
independent stock-clause read/negative/revocation measurements.
"""
from __future__ import annotations
import argparse,json,random,tempfile,shutil,time,hashlib,traceback
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
from edge_index import Cue
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge,render
from native_flat_scope import require,pin,t_sha,trace_pin
from pilot_scope import capture_bank
from bpe_input import BPECodec
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.data import TokenizedDialogPair

TRAIN=tuple(f'train-{c}-{n}-giver-0'for c,n in ((0,0),(1,0),(0,1),(1,1)))
HELD=tuple(f'held-{c}-{n}-giver'for c,n in ((0,0),(1,0),(0,1),(1,1)))
NEG=tuple(q.source_id for q in rp.source_panel()if q.split=='negative')

def run(seed,assets,out,route="stock_clause",legacy_stock_revocations=False,writer_source="full",short=False,source_policy="fact"):
    require(source_policy in ("fact","source_only"),"source policy")
    train,held=(TRAIN[:2],HELD[:2])if short else(TRAIN,HELD)
    require(not legacy_stock_revocations or route=="stock_clause","legacy revocation replay only for stock route")
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets)
    pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
    panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts())
    report=dict(status='in_progress',seed=seed,route=route,writer_source=writer_source,source_policy=source_policy,short=short,legacy_stock_revocations=legacy_stock_revocations,shared_commit='7f2f63349d0a348148ecf42826e6daf2cab6f6e3',source_pins=pins,train=train,held=held,negative=NEG,cold={},cold_stock_repeats=[],lessons=[],acquired={},comparisons={},revocations={})
    def save():out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    save()
    with tempfile.TemporaryDirectory(prefix='orange09-stock-')as tmp:
        d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
        for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:
            core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False
            loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(core._id_to_token_raw)==50257,'full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
            for sid in (*train,*held,*NEG):
                q=panel[sid];ids=core.encode_text(q.prompt);require(tuple(ids)==codec.tokens(q.raw)[0],'exact BPE source')
                a=truth[sid].get('response');t=core.encode_text(a)if a else []
                require(a is None or (a.encode()not in q.raw and not any(ids[i:i+len(t)]==t for i in range(len(ids)-len(t)+1))),'teacher in input')
            initial=core.export_runtime_state();root= data_sha256(initial);report['root_sha']=root;bridge=StableBridge(core,'context');save()
            def readonly():
                core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            def gen(sid):
                return core.pure_neural_generate_response(panel[sid].prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True)
            def restore(snap,sha):
                core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);require(pin(core)==sha,'exact owner restore')
            def result(g):return dict(output=g.get('pure_weight_generated_response'),finish=g.get('generation_finish_reason'),token=g.get('last_selected_decoder_token_id'))
            def scoped(sid,snap,sha,mode='context'):
                restore(snap,sha);bridge.mode=mode;before=core.chemistry.tick
                bank=capture_bank(bridge.ro).digest();trace=trace_pin(bridge.ro)
                with bridge.scope(sid,route=route,source_policy=source_policy)as call:g=gen(sid)
                require(capture_bank(bridge.ro).digest()==bank and trace_pin(bridge.ro)==trace,'scoped read changed physical bank')
                return dict(owner_sha=sha,ticks=core.chemistry.tick-before,mode=mode,**result(g),**render(call))
            def stock(sid,snap,sha):
                restore(snap,sha);mesh=[];original=core._language_token_components;before=core.chemistry.tick
                def observe(*args,**kw):
                    heads,frame,_,tokens=rep=original(*args,**kw);logits=heads.get('mesh_decoder',heads.get('spiking'))
                    mesh.append(dict(frame_ticks=[f.tick_id for f in frame.zone_event_frames],input_sha=t_sha(frame.presented_input),feature_sha=t_sha(loop.decoder_input(loop.last_features)),scores_sha=t_sha(logits)if isinstance(logits,torch.Tensor)else None,vocab_count=len(tokens),eventful=bool(loop.last_spike_nonzero)));return rep
                with patch.object(core,'_language_token_components',observe):g=gen(sid)
                return dict(owner_sha=sha,ticks=core.chemistry.tick-before,mesh=mesh,**result(g))
            try:
                readonly();cold=core.export_runtime_state();coldsha=data_sha256(cold)
                for _ in range(2):report['cold_stock_repeats'].append(stock(TRAIN[0],cold,coldsha));save()
                for sid in train:
                    r=scoped(sid,cold,coldsha);report['cold'][sid]=r;save();print('cold',sid,r['preparation'][0]['bound'],r['preparation'][0]['cleanup'][-1]['source_status'],flush=True)
                # No authority fabricated from a cold cue lost at native fallback.
                native_train=all(x['preparation'][0]['bound']for x in report['cold'].values());report['cold_gate']=native_train;report['acquisition_route']=route if native_train else 'controlled_fixture_only';save()
                restore(initial,root)
                for sid in train:
                    q=panel[sid];a=truth[sid]['response'];before=core.chemistry.tick
                    with bridge.scope(sid,writing=True,route=route if native_train else 'controlled',writer_source=writer_source,source_policy=source_policy if native_train else 'fact')as call:
                        wave=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('research:orange09_preflight',core.encode_text(q.prompt),core.encode_text(a))],wave_idx=len(report['lessons'])+1,training_modules=['dendritic','spiking'])
                    require(len(call.writes)==1,'native teacher write receipt');report['lessons'].append(dict(sid=sid,ticks=core.chemistry.tick-before,native_status=wave['pair_training_statuses'][0],**render(call)));save()
                report['rows']=len(bridge.rows);report['facts']=bridge.tracebank.counts();readonly();snap=core.export_runtime_state();sha=data_sha256(snap);report['acquired_sha']=sha;save()
                for sid in (*train,*held,*NEG):
                    r=scoped(sid,snap,sha);report['acquired'][sid]=r;save();print('read',sid,r['mesh'][0]['trace_status'],r['token'],flush=True)
                if not short:
                    for sid in HELD[:2]:
                        report['comparisons'][sid]=[report['acquired'][sid],scoped(sid,snap,sha,'sham'),scoped(sid,snap,sha,'context')];save()
                    # Three independent source-layer revocation cases; a distinct
                    # wrapper each for cue/context, followed by fact witness loss.
                    for kind,sid in ((('cue',TRAIN[0]),('context',TRAIN[1]))if legacy_stock_revocations else (('cue',HELD[2]),('context',HELD[3]))):
                        restore(snap,sha);idx=0 if kind=='cue'else 1;bridge.query_registry.revoke(bridge.query[sid][idx].occurrence_id);require(pin(core)==sha,'revoke mutated owner')
                        sibling=HELD[2]if legacy_stock_revocations else HELD[0]
                        report['revocations'][kind]=dict(revoked=sid,sibling_sid=sibling,affected=scoped(sid,snap,sha),sibling=scoped(sibling,snap,sha));save()
                    # Independent revision on an untrained wrapper with the same
                    # cue/context and bytes; stale old occurrence is unavailable,
                    # fresh explicitly registered declaration may read the same slot.
                    if not legacy_stock_revocations:
                        revision_sid='train-0-0-giver-1';baseline=scoped(revision_sid,snap,sha)
                        restore(snap,sha);old=bridge.query[revision_sid];new=tuple(replace(o,revision=o.revision+1,occurrence_id=o.occurrence_id+':revision1')for o in old)
                        for o in new:bridge.query_registry.add(o)
                        require(pin(core)==sha,'query revision mutated owner');stale=scoped(revision_sid,snap,sha)
                        bridge.query[revision_sid]=new;bridge.declared[revision_sid]=replace(bridge.declared[revision_sid],revision=1)
                        c0=bridge.declarations[revision_sid];bridge.declarations[revision_sid]=bridge.index.declare(bridge.ro,Cue(c0.schema,new,c0.context,c0.trajectory))
                        fresh=scoped(revision_sid,snap,sha);report['revision']=dict(sid=revision_sid,baseline=baseline,stale=stale,fresh=fresh);save()
                    restore(snap,sha);q=panel[HELD[0]];w=next(w for w in rp.observed_facts()if w.context.literal==q.context.literal and w.giver.literal==q.cue.literal);bridge.fact_sources.revoke(f'{w.source_id}:{w.context.role}:{w.context.start}');require(pin(core)==sha,'fact revoke mutated owner')
                    report['revocations']['fact']=dict(source=w.source_id,sibling_sid=HELD[1],affected=scoped(HELD[0],snap,sha),sibling=scoped(HELD[1],snap,sha));save()
                if short and source_policy=='source_only':
                    # Peer contract: independent fact revocation must remove
                    # the acquired fact trace, not valid observed input context.
                    restore(snap,sha);q=panel[held[0]];w=next(w for w in rp.observed_facts()if w.context.literal==q.context.literal and w.giver.literal==q.cue.literal);bridge.fact_sources.revoke(f'{w.source_id}:{w.context.role}:{w.context.start}');require(pin(core)==sha,'fact revoke mutated owner')
                    report['revocations']['fact']=dict(source=w.source_id,sibling_sid=held[1],affected=scoped(held[0],snap,sha),sibling=scoped(held[1],snap,sha));save()
                report['status']='complete'
            except BaseException as e:
                report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
            finally:
                bridge.close();restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
            if route=='source_fallback' and not short and report['status']=='complete':
                # Independent disposable arm; inject after actual registration
                # (both row and fact-event mutated). Discard entire sidecar and
                # restore exact owner, not a fictional partial transaction.
                class PostRegisterFault(RuntimeError):pass
                restore(initial,root);fb=StableBridge(core,'context');sid=TRAIN[0];q=panel[sid];a=truth[sid]['response'];before=core.chemistry.tick
                caught=False;rec=None
                try:
                    with fb.scope(sid,writing=True,route=route,writer_source=writer_source)as call:
                        native=fb.ro.register_episode_trace
                        def fault(row,payload):
                            native(row,payload);raise PostRegisterFault('injected after native trace event')
                        with patch.object(fb.ro,'register_episode_trace',fault):
                            core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('research:orange09_fault',core.encode_text(q.prompt),core.encode_text(a))],wave_idx=1,training_modules=['dendritic','spiking'])
                except PostRegisterFault:
                    caught=True;rec=dict(ticks=core.chemistry.tick-before,owner_changed=pin(core)!=root,writes=call.writes,facts=fb.tracebank.counts())
                finally:
                    fb.close();restore(initial,root);report['fault']=dict(caught=caught,record=rec,root_restored=True,sidecar_discarded=True);save()
                require(caught and rec['owner_changed']and len(rec['writes'])==1 and rec['facts']['events']==1 and rec['ticks']>0,'actual post-registration fault not qualified')
        finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=2959);p.add_argument('--route',choices=('stock_clause','source_fallback'),default='stock_clause');p.add_argument('--legacy-stock-revocations',action='store_true');p.add_argument('--writer-source',choices=('full','native'),default='full');p.add_argument('--short',action='store_true');p.add_argument('--source-policy',choices=('fact','source_only'),default='fact');a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.route,a.legacy_stock_revocations,a.writer_source,a.short,a.source_policy)
