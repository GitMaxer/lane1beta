"""Frontier 02.6: bounded native gain adaptation, no installed candidates.

Every candidate is a physical one-pair lesson on a disposable actual Flat,
with the Frontier 02.5 context quarantine active throughout training. Only
native task-gain input is attenuated; all original learning receivers execute.
Both endpoint views and exact restore are required. No fabricated events,
post-hoc tensor replacement, target-specific gain or output-vocab filtering.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import wraps
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from tools.probes.frontier_consolidation import (FACTORS, RoleGain, combine_old, judge,
    next_factor, scale_gain, verify_gain_trace)
from tools.probes.frontier_address_admission import AddressLedger, ReleaseEvidence, release
from tools.probes.frontier_address_native import ContextView, registry, wave
from tools.probes.frontier_causal_stability import admit_wave, drift, isolated_trial
from tools.probes.frontier_causal_native import RUNTIME_SHA, owner_flags, old_read, observation, new_read
from tools.probes.frontier_native_readout_trial import (ASSET_SHA,A_WAVES,A_PAIRS,SEED,Flat,
    Abstain,hook,observe_train,pair,train_wave,make_cases,check_vocab,digest,runtime_source_sha256,
    require,Case)
from tools.probes.native_full_vocab_retention import free
from ziwago.organism.flat import ExternalEvaluationBackupCache


def emit(stage, **fields):
    print('FRONTIER026 '+json.dumps({'stage':stage,**fields},sort_keys=True,allow_nan=False),flush=True)


def compact_free(core,cases,ids,panel):
    origin=digest(core);rows=[]
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            r=free(core,c,ids,cache,recovery=1,release=True,max_tokens=3)
            rows.append(r)
            emit('free',panel=panel,case=c.key,split=c.split,exact=bool(r['exact_eos']),
                 eventless=r['eventless_decisions'],physical_ticks=r['physical_ticks'],
                 decoded=core.decode_tokens(r['decision_ids']))
    if digest(core)!=origin:raise RuntimeError('FAIL CLOSED: free panel changed owner')
    return rows


class GainBridge:
    """Attenuate the actual native physiology gain at the training call seam.

    Cross-check each real gain consumption inside SLL.learn and dendritic
    batch input. Original predict/learn, physical clock and event receipts
    remain responsible for determining whether a token can actually learn.
    No hook lives outside the bounded one-wave training scope.
    """
    def __init__(self, core, target, factor, reward):
        self.core=core
        self.targets=(target,core.eos_token_id)
        self.factor,self.reward=factor,float(reward)
        self.gains=[]; self.roles=[]; self.batches=[]

    @contextmanager
    def enabled(self):
        core=self.core
        loop=core.spiking_language_loop
        ro=core.dendritic_plateau_readout
        gain_orig=core._language_learning_gain
        learn_orig=loop.learn
        batch_orig=ro.imprint_response_batch_vectorized

        @wraps(gain_orig)
        def gain():
            native=gain_orig()
            applied=scale_gain(native,self.factor)
            if len(self.gains)>=2:
                raise RuntimeError('unexpected third native gain call')
            self.gains.append((native,applied))
            return applied

        @wraps(learn_orig)
        def learn(cortical_out,target_token,token_ids=None,task_modulation=1.,modulators=None):
            pos=len(self.roles)
            if pos>=2 or len(self.gains)!=pos+1 or target_token!=self.targets[pos]:
                raise RuntimeError('native SLL gain/role identity mismatch')
            native,applied=self.gains[pos]
            if task_modulation!=applied or applied<=0:
                raise RuntimeError('native SLL receiver got a different gain')
            self.roles.append(RoleGain(pos,int(target_token),native,applied,float(task_modulation)))
            return learn_orig(cortical_out,target_token,token_ids,
                              task_modulation=task_modulation,modulators=modulators)

        @wraps(batch_orig)
        def batch(items,*args,**kw):
            if self.batches or len(items)>1:
                raise RuntimeError('unexpected dendritic one-pair batch')
            if len(items)==1:
                q_vec,r_vecs,targets,f_mod,s_content,r_content=items[0]
                if tuple(targets)!=self.targets:
                    raise RuntimeError('wrong dendritic target role order')
                self.batches.append(float(f_mod))
            return batch_orig(items,*args,**kw)

        with ExitStack() as stack:
            stack.enter_context(hook(core,'_language_learning_gain',gain))
            stack.enter_context(hook(loop,'learn',learn))
            stack.enter_context(hook(ro,'imprint_response_batch_vectorized',batch))
            yield self

    def report(self):
        batch=self.batches[0] if len(self.batches)==1 else None
        verified=(len(self.gains)==2 and verify_gain_trace(self.factor,self.targets,
                          tuple(self.roles),batch,self.reward))
        return dict(verified=verified,gain_calls=len(self.gains),roles=[asdict(r) for r in self.roles],
                    batch_gain=batch,reward=self.reward)


def physical_wave(core,new,source,factor):
    bridge=GainBridge(core,new.target,factor,pair(core,new).quality_reward_hint)
    view=ContextView(core,source)
    with view.enabled(),bridge.enabled():
        credit,write,stats=wave(core,new)
    ledger=source.allocate(registry(core))
    require(ledger.pending==(new.target,), 'the expected native pending address was not allocated')
    # Same actual role receipts are independently required by the gate.
    return credit,write,stats,bridge.report(),ledger,dict(view.stats)


def collect(core, old_cases, ids, refs, anchors, read_flags, new):
    previous=digest(core)
    check_vocab(core,ids)
    samples=[];detail=[]
    for case,ref,anchor in zip(old_cases,refs,anchors):
        ob,stats=old_read(core,case,ids,ref,read_flags)
        samples.append(ob)
        detail.append(dict(case=case.key,drift=asdict(drift(anchor,ob)),roles=stats))
    new_panel=new_read(core,new,ids,read_flags)
    require(digest(core)==previous,'endpoint observations changed owner')
    return combine_old(tuple(samples)),new_panel,detail


def run(assets):
    require(runtime_source_sha256()==RUNTIME_SHA,'runtime source differs from 02.5 qualification')
    for name,expected in ASSET_SHA.items():
        p=assets/'data'/'gpt2'/name
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected,
                'wrong public tokenizer asset '+name)
    core=Flat(root=assets,workers=1,cpu_threads=1,seed=SEED,
              cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core,ids);cases=make_cases(core)
        A=[c for c in cases if c.family=='A'];A_train=[c for c in A if c.split=='train']
        B_train=[c for c in cases if c.family=='B' and c.split=='train']
        old_cases=tuple(A_train[:2]);new=B_train[0]
        emit('start',seed=SEED,vocab=len(ids),runtime=RUNTIME_SHA,factors=FACTORS,
             anchor_cases=[c.key for c in old_cases],new_case=new.key,
             mode='research_only_no_runtime_modification')
        initial=compact_free(core,A,ids,'initial_A')
        for wi in range(1,A_WAVES+1):
            schedule=[]
            for repetition in range(3):
                for j in range(2):
                    two=A_train[2*j:2*j+2];reverse=((wi-1)*3+repetition+j)%2==1
                    schedule.extend(two[::-1] if reverse else two)
            require(len(schedule)==A_PAIRS,'fixed A schedule changed')
            tick=int(core.chemistry.tick)
            r=train_wave(core,[pair(core,c) for c in schedule],wi)
            emit('A_train',wave=wi,pairs=len(schedule),ticks=int(core.chemistry.tick)-tick,
                 mesh_updates=r['spiking_token_updates'],dendritic_updates=r['readout_token_updates'])
        trained=compact_free(core,A,ids,'after_A')
        held={c.key for c,r,i in zip(A,trained,initial)
              if c.split=='heldout' and r['exact_eos'] and not i['exact_eos']}
        correct=sum(r['exact_eos'] for r in trained)
        emit('A_gate',exact=correct,total=8,new_heldout=sorted(held))
        require(correct==8 and bool(held),'A acquisition gate failed; no B')
        require(trained==compact_free(core,A,ids,'pre_B_repeat'),'raw same-owner A repeat differs')
        read_flags=owner_flags(core);source=AddressLedger.from_source(registry(core))
        require(new.target not in source.registered and core.eos_token_id in source.registered,
                'expected genuinely novel B address and admitted EOS')
        refs=tuple(observe_train(core,c,ids) for c in old_cases)
        anchors=tuple(observation(c,r,r) for c,r in zip(old_cases,refs))
        anchor=combine_old(anchors)
        checks=tuple(old_read(core,c,ids,r,read_flags)[0] for c,r in zip(old_cases,refs))
        require(drift(anchor,combine_old(checks)).ratio==0,'fixed old reference repeat differs')
        pre_new=new_read(core,new,ids,read_flags)
        origin=digest(core)
        emit('pre_B',old_rows=len(anchor.rows),old_addresses=len(source.registered),
             physical_tick=int(core.chemistry.tick),read_flags=list(read_flags),new_teacher=asdict(pre_new))
        history=()
        while (factor:=next_factor(history)) is not None:
            emit('trial_begin',factor=factor,attempt=len(history)+1,identical_origin=digest(core)==origin)
            def work():
                credit,write,stats,trace,ledger,gating=physical_wave(core,new,source,factor)
                terminal=digest(core)
                view=ContextView(core,source)
                with view.enabled():
                    q_ob,q_new,q_detail=collect(core,old_cases,ids,refs,anchors,read_flags,new)
                require(digest(core)==terminal,'quarantined measurement changed terminal owner')
                r_ob,r_new,r_detail=collect(core,old_cases,ids,refs,anchors,read_flags,new)
                same=digest(core)==terminal
                require(same,'release read changed terminal owner')
                # Free lexical panel is never input to adaptation/admission.
                rows=compact_free(core,cases,ids,f'factor_{factor}_released')
                require(digest(core)==terminal,'free panel changed terminal owner')
                emit('candidate',factor=factor,physical=stats,gain_trace=trace,train_gate=gating,
                     quarantine_gate=dict(view.stats),same_terminal_owner=same,
                     full_mesh_vocab=len(ids),old_quarantine=q_detail,old_release=r_detail,
                     quarantine=asdict(drift(anchor,q_ob)),released=asdict(drift(anchor,r_ob)),
                     new_quarantine=asdict(q_new),new_released=asdict(r_new),
                     exact_A=sum(r['exact_eos'] for c,r in zip(cases,rows) if c.family=='A'),
                     exact_B=sum(r['exact_eos'] for c,r in zip(cases,rows) if c.family=='B'),
                     total_A=8,total_B=8,free_panel_scope='released_readback_only')
                return q_ob,q_new,r_ob,r_new,credit,write,trace,ledger,same
            (result,fp)=isolated_trial(capture=core.export_runtime_state,fingerprint=lambda:digest(core),
                  restore=lambda s:core.load_runtime_state(s,remove_missing_attributes=True),work=work)
            q_ob,q_new,r_ob,r_new,credit,write,trace,ledger,same=result
            restored=(fp==origin and digest(core)==origin)
            if not restored:raise RuntimeError('FAIL CLOSED: trial origin mismatch')
            qa=admit_wave(anchor,q_ob,pre_new=pre_new,post_new=q_new,credit=credit,
                          expected_origin=origin,actual_origin=fp,restored=restored)
            ra=admit_wave(anchor,r_ob,pre_new=pre_new,post_new=r_new,credit=credit,
                          expected_origin=origin,actual_origin=fp,restored=restored)
            rel=release(ledger,ReleaseEvidence(new.target,credit,write,True,same,ra,qa))
            decision=judge(factor,gain_trace_verified=trace['verified'],release=rel,restored=restored,
                           quarantine=qa,released=ra)
            history+=(decision,)
            emit('decision',decision=asdict(decision),quarantined=asdict(qa),released=asdict(ra),
                 address_release=rel.status,release_reasons=rel.reasons,exact_restore=restored,
                 pending_if_eligible=len(rel.ledger.pending),candidate_never_committed=True,
                 next_factor=next_factor(history))
        qualified=next((x.factor for x in history if x.qualified),None)
        require(digest(core)==origin,'terminal pre-B owner mismatch')
        emit('summary',status='qualified_research_candidate' if qualified is not None else 'ladder_exhausted',
             qualified_factor=qualified,attempts=[asdict(x) for x in history],
             pre_B_exact_restore=True,full_B_schedule=False,seed_count=1,raw_vectors_published=False)
    finally:
        core.close()


def fixture():
    """Same 32-ID native controlled fixture as 02.5, gain transmission only."""
    from nightlab_native_fixtures import fixture as controlled_fixture, WORDS, EOS, VOCAB
    core=controlled_fixture(761,capacitance=.1,ff_strength=2.,dwell=3)
    core.encode_text=lambda text:[WORDS[w] for w in text.lower().split()]
    core._id_to_token_raw={v:(' '+k) for k,v in WORDS.items()}
    core._id_to_token_raw[EOS]='<|endoftext|>'
    novel_id=WORDS['tok30']
    for t in range(VOCAB):
        if t!=novel_id:core.dendritic_plateau_readout._ensure_token_col(t)
    try:
        core.spiking_language_loop.learning_enabled=True;core.learning_enabled=True;core.life.learning_enabled=True
        ids=list(core.spiking_language_loop.token_ids)
        old=Case('seam-train-0','seam','train','fixture','alpha gives beta query agent',
                 core.encode_text('alpha')[0],'alpha','seam-train-0',-1,-1)
        new=Case('seam-train-1','seam','train','fixture','beta gives alpha query agent',
                 novel_id,'tok30','seam-train-1',-1,-1)
        train_wave(core,[pair(core,old)]*2,1)
        source=AddressLedger.from_source(registry(core));origin=digest(core)
        traces=[]
        for factor in FACTORS:
            def work():
                credit,write,stats,trace,ledger,gating=physical_wave(core,new,source,factor)
                check_vocab(core,ids)
                return trace,stats,ledger.pending,gating
            (result,fp)=isolated_trial(capture=core.export_runtime_state,fingerprint=lambda:digest(core),
                    restore=lambda s:core.load_runtime_state(s,remove_missing_attributes=True),work=work)
            trace,stats,pending,gating=result
            require(fp==origin and digest(core)==origin and trace['verified'],'fixture gain transmission/restore failed')
            traces.append(trace)
            emit('fixture_gain',factor=factor,trace=trace,physical=stats,pending=len(pending),
                 train_gate=gating,exact_restore=True,full_vocab=False)
        require(all(t['roles'][0]['native']==traces[0]['roles'][0]['native'] for t in traces),
                'first physiology gain differs before any attenuation')
        emit('fixture_result',factors=FACTORS,exact_restore=True,first_native_gain_equal=True,
             transmission_verified=True,scope='32_ID_seam_not_retention')
    finally:
        core.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--assets',type=Path);mode.add_argument('--fixture',action='store_true');args=p.parse_args()
    torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    try:
        fixture() if args.fixture else run(args.assets)
    except Abstain as exc:
        if args.fixture:raise
        emit('summary',status='abstained',reason=str(exc),raw_vectors_published=False)
