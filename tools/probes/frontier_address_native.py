"""Frontier 02.5: isolated allocation and evidence-gated address experiment.

All interventions are scoped research hooks on a disposable actual Flat.
The new address stays registered in the write bank and in the full Mesh
decoder. Only context proposal and token-code cue admission change.
No teacher target, prompt-specific routing, decoder mask or fake credit.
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

from tools.probes.frontier_address_admission import AddressLedger, ReleaseEvidence, release
from tools.probes.frontier_causal_stability import admit_wave, drift, isolated_trial
from tools.probes.frontier_causal_native import (
    RUNTIME_SHA, owner_flags, old_read, observation, new_read, training_roles,
)
from tools.probes.frontier_native_readout_trial import (
    ASSET_SHA, A_WAVES, A_PAIRS, SEED, Flat, Abstain, hook, observe_train,
    pair, train_wave, make_cases, check_vocab, digest, data_sha256,
    runtime_source_sha256, require, Case,
)
from tools.probes.native_full_vocab_retention import free
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit

MATRICES=("w_dend_out","w_core_dend_out","w_swr_dend_out")


def emit(stage, **fields):
    print("FRONTIER025 "+json.dumps({"stage":stage,**fields},sort_keys=True,allow_nan=False),flush=True)


def registry(core):
    ro=core.dendritic_plateau_readout
    ids=tuple(ro.col_to_tok)
    if {t:i for i,t in enumerate(ids)}!=ro.tok_to_col:
        raise RuntimeError("native registry is not an ordered bijection")
    return ids


def column_stats(ro, col):
    values=[getattr(ro,k)[:,col] for k in MATRICES]
    return (tuple(data_sha256(v) for v in values),
            sum(int(torch.count_nonzero(v)) for v in values))


def allocation(core, case, mesh_ids, source):
    """Call the actual native registration APIs from a quiescent origin."""
    require_quiescent_prediction_credit(core.spiking_language_loop,"address allocation")
    ro=core.dendritic_plateau_readout
    before=registry(core)
    require(before==source.registered and case.target not in before
            and core.eos_token_id in before,"expected one genuinely novel readout address")
    n=len(before)
    old_weights=tuple(data_sha256(getattr(ro,k)[:,:n]) for k in MATRICES)
    loop=core.spiking_language_loop
    old_projector=data_sha256(loop.w_projector)
    tick=int(core.chemistry.tick)
    counters=(core.total_pairs_trained,core.total_tokens_trained,loop.total_updates)
    col=ro._ensure_token_col(case.target)
    ro._ensure_token_col(core.eos_token_id)
    loop.ensure_tokens(sorted(core._id_to_token_raw))
    after=registry(core)
    ledger=source.allocate(after)
    require(col==n and ledger.pending==(case.target,),"native allocation identity mismatch")
    _,nz=column_stats(ro,col)
    require(nz==0 and old_weights==tuple(data_sha256(getattr(ro,k)[:,:n]) for k in MATRICES)
            and old_projector==data_sha256(loop.w_projector)
            and int(core.chemistry.tick)==tick
            and counters==(core.total_pairs_trained,core.total_tokens_trained,loop.total_updates),
            "native zero-tick allocation altered existing weights/counters/clock")
    check_vocab(core,mesh_ids)
    return ledger,dict(zero_tick=True,old_weights_unchanged=True,mesh_projector_unchanged=True,
                       new_column_nonzero=nz,old_addresses=n,new_addresses=len(after))


class ContextView:
    """Supply the same native TDR implementation with admitted input IDs only.

    The native proposal's selected *token IDs* are remapped by Flat back
    into the true write-bank columns. The output Mesh vocabulary is untouched.
    """
    def __init__(self, core, source, *, readout=True, tdr=True):
        self.core,self.source=core,source
        self.readout,self.tdr=readout,tdr
        self.stats=dict(tdr_calls=0,tdr_pending_excluded=0,
                        cue_calls=0,cue_pending_excluded=0)

    def ledger(self):
        return self.source.allocate(registry(self.core))

    @contextmanager
    def enabled(self):
        core=self.core
        origin_index=core._tdr_index
        origin_cue=core._language_score_context
        view=self

        class IndexProxy:
            def __init__(self,index):
                self.index=index

            def propose(self,q_vec,prefix,token_ids,**kw):
                ledger=view.ledger()
                requested=tuple(token_ids)
                if requested!=ledger.registered:
                    raise RuntimeError("unexpected TDR address source")
                admitted=ledger.context_view(requested)
                view.stats["tdr_calls"]+=1
                view.stats["tdr_pending_excluded"]+=len(requested)-len(admitted)
                # Same native ranking, not post-top-k score masking,
                # not fake TDR votes, not decoder constraints.
                native=self.index.propose(q_vec,prefix,admitted,**kw)
                selected=tuple(native.report.get("selected_tokens",()))
                if any(t not in admitted for t in selected):
                    raise RuntimeError("TDR selected an ineligible address")
                return native

        @wraps(origin_index)
        def index():
            return IndexProxy(origin_index())

        @wraps(origin_cue)
        def cue(token_ids,scores,like,**kw):
            # Mapping evidence is native episodic/TDR context; it is not
            # changed here. The two tensor routes are basal and apical
            # readout contexts, neither is a post-Mesh decoder score.
            if isinstance(scores,dict):
                return origin_cue(token_ids,scores,like,**kw)
            requested=tuple(token_ids)
            eligible=view.ledger().context_view(requested)
            values=torch.as_tensor(scores).detach().flatten()
            if values.numel()!=len(requested):
                raise RuntimeError("readout cue ID/score mismatch")
            view.stats["cue_calls"]+=1
            view.stats["cue_pending_excluded"]+=len(requested)-len(eligible)
            if eligible==requested:
                return origin_cue(token_ids,scores,like,**kw)
            allowed=set(eligible)
            positions=[i for i,t in enumerate(requested) if t in allowed]
            select=torch.tensor(positions,dtype=torch.long,device=values.device)
            return origin_cue(list(eligible),values.index_select(0,select),like,**kw)

        with ExitStack() as stack:
            if self.tdr:
                stack.enter_context(hook(core,"_tdr_index",index))
            if self.readout:
                stack.enter_context(hook(core,"_language_score_context",cue))
            yield self


def compact_free(core,cases,mesh_ids,panel):
    origin=digest(core);rows=[]
    with ExternalEvaluationBackupCache() as cache:
        for c in cases:
            r=free(core,c,mesh_ids,cache,recovery=1,release=True,max_tokens=3)
            rows.append(r)
            emit("free",panel=panel,case=c.key,split=c.split,exact=bool(r["exact_eos"]),
                 eventless=r["eventless_decisions"],physical_ticks=r["physical_ticks"],
                 decoded=core.decode_tokens(r["decision_ids"]))
    if digest(core)!=origin:
        raise RuntimeError("FAIL CLOSED: free panel changed owner")
    return rows


def metrics(core,old,new,mesh_ids,ref,anchor,read_flags,cases,name,*,free_cases=None):
    before=digest(core)
    check_vocab(core,mesh_ids)
    ob,stats=old_read(core,old,mesh_ids,ref,read_flags)
    post=new_read(core,new,mesh_ids,read_flags) if new is not None else None
    rows=compact_free(core,free_cases,mesh_ids,name) if free_cases else []
    report=dict(old=asdict(drift(anchor,ob)),old_roles=stats,
                new_teacher=asdict(post) if post is not None else None,
                full_mesh_vocab=len(mesh_ids),registered_addresses=len(registry(core)),
                exact_A=sum(r["exact_eos"] for c,r in zip(free_cases or [],rows) if c.family=="A"),
                total_A=sum(c.family=="A" for c in free_cases or []),
                exact_B=sum(r["exact_eos"] for c,r in zip(free_cases or [],rows) if c.family=="B"),
                total_B=sum(c.family=="B" for c in free_cases or []),
                exact_read_restore=digest(core)==before)
    if not report["exact_read_restore"]:
        raise RuntimeError("FAIL CLOSED: candidate measurement altered owner")
    return ob,post,report


def observe_writer(core,new):
    """Capture only realized target-column changes, not signal arrays."""
    ro=core.dendritic_plateau_readout
    original=ro._learn_readout_token
    receipts=[]

    @wraps(original)
    def writer(d_nmda,q_norm,target_col,f_mod,auxiliary_logits=None):
        token=ro.col_to_tok[target_col]
        before,before_nz=column_stats(ro,target_col)
        result=original(d_nmda,q_norm,target_col,f_mod,auxiliary_logits)
        after,after_nz=column_stats(ro,target_col)
        if token==new.target:
            receipts.append(dict(changed=before!=after,initial_nonzero=before_nz,
                  final_nonzero=after_nz,readout_updates=int(result.get("readout_token_updates",0)),
                  bank_updates=int(result.get("bank_token_updates",0))))
        return result

    return hook(ro,"_learn_readout_token",writer),receipts


def wave(core,new):
    scope,receipts=observe_writer(core,new)
    tick=int(core.chemistry.tick)
    with scope:
        result=train_wave(core,[pair(core,new)],4)
    credit=training_roles(new,core.eos_token_id,result)
    evidence=(len(receipts)==1 and receipts[0]["changed"]
              and receipts[0]["initial_nonzero"]==0 and receipts[0]["final_nonzero"]>0
              and receipts[0]["readout_updates"]>0)
    return credit,evidence,dict(ticks=int(core.chemistry.tick)-tick,
             mesh_updates=result.get("spiking_token_updates"),
             dendritic_updates=result.get("readout_token_updates"),
             hippocampal_episodes=result.get("hippocampal_episodes_trained"),
             target_writer_receipts=receipts,actual_target_write=bool(evidence),
             training_credit=asdict(credit))


def run(assets):
    require(runtime_source_sha256()==RUNTIME_SHA,"runtime source differs from 02.4 qualification")
    for name,expected in ASSET_SHA.items():
        p=assets/"data"/"gpt2"/name
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected,
                "wrong public tokenizer asset "+name)
    core=Flat(root=assets,workers=1,cpu_threads=1,seed=SEED,
              cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    try:
        ids=list(range(50257))
        core.spiking_language_loop.ensure_tokens(ids)
        check_vocab(core,ids)
        cases=make_cases(core)
        A=[c for c in cases if c.family=="A"]
        A_train=[c for c in A if c.split=="train"]
        B_train=[c for c in cases if c.family=="B" and c.split=="train"]
        emit("start",seed=SEED,vocab=len(ids),runtime=RUNTIME_SHA,
             experiment="zero_tick_address_isolation_then_one_pair",
             mode="research_only_no_runtime_modification")
        initial=compact_free(core,A,ids,"initial_A")
        for wave_index in range(1,A_WAVES+1):
            schedule=[]
            for repetition in range(3):
                for j in range(2):
                    two=A_train[2*j:2*j+2];reverse=((wave_index-1)*3+repetition+j)%2==1
                    schedule.extend(two[::-1] if reverse else two)
            require(len(schedule)==A_PAIRS,"fixed A schedule changed")
            tick=int(core.chemistry.tick)
            r=train_wave(core,[pair(core,c) for c in schedule],wave_index)
            emit("A_train",wave=wave_index,pairs=len(schedule),
                 ticks=int(core.chemistry.tick)-tick,mesh_updates=r["spiking_token_updates"],
                 dendritic_updates=r["readout_token_updates"])
        trained=compact_free(core,A,ids,"after_A")
        held={c.key for c,r,i in zip(A,trained,initial)
              if c.split=="heldout" and r["exact_eos"] and not i["exact_eos"]}
        correct=sum(r["exact_eos"] for r in trained)
        emit("A_gate",exact=correct,total=8,new_heldout=sorted(held))
        require(correct==8 and bool(held),"A acquisition gate failed; no B")
        again=compact_free(core,A,ids,"pre_B_repeat")
        require(trained==again,"same-owner native raw A repeat differs; no B")
        old,new=A_train[0],B_train[0]
        read_flags=owner_flags(core)
        source=AddressLedger.from_source(registry(core))
        require(new.target not in source.registered and core.eos_token_id in source.registered,
                "B target must be an unallocated readout address")
        ref=observe_train(core,old,ids)
        anchor=observation(old,ref,ref)
        repeat,_=old_read(core,old,ids,ref,read_flags)
        require(drift(anchor,repeat).ratio==0,"fixed reference repeat differs")
        pre_new=new_read(core,new,ids,read_flags)
        origin=digest(core)
        emit("pre_B",old_addresses=len(source.registered),new_teacher=asdict(pre_new),
             old_rows=len(anchor.rows),physical_tick=int(core.chemistry.tick),read_flags=list(read_flags))

        def trial(work):
            return isolated_trial(capture=core.export_runtime_state,
                fingerprint=lambda:digest(core),
                restore=lambda s:core.load_runtime_state(s,remove_missing_attributes=True),work=work)

        # First distinguish the real zero-tick interval into independently
        # replayed bookkeeping versus native registration; no training yet.
        def counter():
            p=pair(core,new)
            tick=int(core.chemistry.tick)
            core.total_pairs_trained+=1
            core.total_tokens_trained+=len(p.stimulus_ids)+len(p.response_ids)
            require(int(core.chemistry.tick)==tick and registry(core)==source.registered,
                    "counter-only control changed physical address state")
            ob,_,report=metrics(core,old,None,ids,ref,anchor,read_flags,cases,"counter_only")
            return dict(arm="counter_only",physical_ticks=0,**report)

        def registr(name,readout,tdr,with_free):
            ledger,allocation_report=allocation(core,new,ids,source)
            view=ContextView(core,source,readout=readout,tdr=tdr)
            with view.enabled():
                ob,_,report=metrics(core,old,None,ids,ref,anchor,read_flags,cases,name,
                                    free_cases=A if with_free else None)
            return dict(arm=name,physical_ticks=0,allocation=allocation_report,
                        pending_addresses=len(ledger.pending),gate_stats=view.stats,**report)

        planned=(("counter_only",counter),
                 ("registry_stock",lambda:registr("registry_stock",False,False,True)),
                 ("registry_readout_only",lambda:registr("registry_readout_only",True,False,False)),
                 ("registry_joint",lambda:registr("registry_joint",True,True,True)))
        for name,work in planned:
            (result,fp)=trial(work)
            require(fp==origin and digest(core)==origin,"registration comparison origin mismatch")
            emit("registration",**result,pre_B_exact_restore=True)

        def stock_wave():
            credit,write,stats=wave(core,new)
            ob,post,report=metrics(core,old,new,ids,ref,anchor,read_flags,cases,"stock_wave",
                                    free_cases=cases)
            emit("wave_endpoint",arm="stock_wave",**stats,**report)
            return ob,post,credit,write,stats

        (stock,fp)=trial(stock_wave)
        ob,post,credit,writer,stats=stock
        verdict=admit_wave(anchor,ob,pre_new=pre_new,post_new=post,credit=credit,
                    expected_origin=origin,actual_origin=fp,restored=digest(core)==origin)
        emit("wave_admission",arm="stock_wave",**asdict(verdict),owner_restored=True,
             candidate_never_committed=True)

        def joint_wave():
            view=ContextView(core,source)
            with view.enabled():
                credit,write,stats=wave(core,new)
                require(view.ledger().pending==(new.target,),"native writer did not allocate pending B")
                train_gate=dict(view.stats)
                terminal=digest(core)
                ob,post,report=metrics(core,old,new,ids,ref,anchor,read_flags,cases,"joint_quarantined",
                                        free_cases=cases)
                require(digest(core)==terminal,"quarantined measurement changed terminal state")
                emit("wave_endpoint",arm="joint_quarantined",**stats,**report,
                     training_gate=train_gate,total_gate_stats=dict(view.stats))
            # The counterfactual release is measured on the identical
            # completed native state (no weight or owner changes).
            same=digest(core)==terminal
            if not same:
                raise RuntimeError("FAIL CLOSED: removing scoped hooks changed owner")
            ro,post_r,report_r=metrics(core,old,new,ids,ref,anchor,read_flags,cases,"joint_released",
                                       free_cases=cases)
            same=same and digest(core)==terminal
            require(same,"released measurement changed terminal owner")
            emit("wave_endpoint",arm="joint_released",**stats,**report_r,
                 same_terminal_owner=True,release_is_readback_only=True)
            return ob,post,ro,post_r,credit,write,source.allocate(registry(core)),same

        (joint,fp)=trial(joint_wave)
        ob,post,ro,post_r,credit,write,ledger,same=joint
        restored=digest(core)==origin
        quarantined=admit_wave(anchor,ob,pre_new=pre_new,post_new=post,credit=credit,
                    expected_origin=origin,actual_origin=fp,restored=restored)
        released=admit_wave(anchor,ro,pre_new=pre_new,post_new=post_r,credit=credit,
                    expected_origin=origin,actual_origin=fp,restored=restored)
        for arm,decision in (("joint_quarantined",quarantined),("joint_released",released)):
            emit("wave_admission",arm=arm,**asdict(decision),owner_restored=restored,
                 candidate_never_committed=True)
        qualification=release(ledger,ReleaseEvidence(new.target,credit,write,True,same,released,quarantined))
        emit("address_release",status=qualification.status,reasons=qualification.reasons,
             pending_before=len(ledger.pending),pending_if_eligible=len(qualification.ledger.pending),
             actual_release_never_committed=True)
        if digest(core)!=origin:
            raise RuntimeError("FAIL CLOSED: terminal pre-B owner mismatch")
        emit("summary",status="actual_native_address_diagnostic_complete",
             pre_B_exact_restore=True,registration_arms=4,physical_B_waves=2,
             full_B_schedule=False,seed_count=1,raw_vectors_published=False)
    finally:
        core.close()


def fixture():
    """32-ID physical seam; not real language/heldout retention."""
    from nightlab_native_fixtures import fixture as controlled_fixture, WORDS, EOS, VOCAB
    core=controlled_fixture(761,capacitance=.1,ff_strength=2.,dwell=3)
    # The standard owner() eagerly registers all 32 readout addresses.
    # This fixture deliberately constructs its roster *before* training:
    # omit one fixed stand-in address, while preserving all Mesh outputs.
    core.encode_text=lambda text:[WORDS[w] for w in text.lower().split()]
    core._id_to_token_raw={v:(" "+k) for k,v in WORDS.items()}
    core._id_to_token_raw[EOS]="<|endoftext|>"
    novel_id=WORDS["tok30"]
    for token in range(VOCAB):
        if token!=novel_id:
            core.dendritic_plateau_readout._ensure_token_col(token)
    try:
        core.spiking_language_loop.learning_enabled=True
        core.learning_enabled=True
        core.life.learning_enabled=True
        ids=list(core.spiking_language_loop.token_ids)
        case=Case("seam-train-0","seam","train","fixture","alpha gives beta query agent",
                  core.encode_text("alpha")[0],"alpha","seam-train-0",-1,-1)
        novel=Case("seam-train-1","seam","train","fixture","beta gives alpha query agent",
                  novel_id,"tok30","seam-train-1",-1,-1)
        train_wave(core,[pair(core,case)]*2,1)
        source=AddressLedger.from_source(registry(core))
        ref=observe_train(core,case,ids);anchor=observation(case,ref,ref)
        flags=owner_flags(core)
        def work():
            ledger,proof=allocation(core,novel,ids,source)
            stock,_=old_read(core,case,ids,ref,flags)
            view=ContextView(core,source)
            with view.enabled():
                gated,_=old_read(core,case,ids,ref,flags)
            return asdict(drift(anchor,stock)),asdict(drift(anchor,gated)),proof,view.stats
        (result,fp)=isolated_trial(capture=core.export_runtime_state,
            fingerprint=lambda:digest(core),
            restore=lambda s:core.load_runtime_state(s,remove_missing_attributes=True),work=work)
        stock,gated,proof,stats=result
        require(stock["available"] and gated["available"] and stats["tdr_pending_excluded"]>0,
                "fixture native observation/address gate unavailable")
        emit("fixture_result",stock=stock,joint=gated,allocation=proof,gate_stats=stats,
             exact_restore=digest(core)==fp,stand_in_codec=True,full_vocab=False,
             pretraining_omitted_address=novel_id)
    finally:
        core.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--assets",type=Path)
    modes.add_argument("--fixture",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    try:
        if args.fixture:
            fixture()
        else:
            run(args.assets)
    except Abstain as exc:
        if args.fixture:
            raise
        emit("summary",status="abstained",reason=str(exc),raw_vectors_published=False)
