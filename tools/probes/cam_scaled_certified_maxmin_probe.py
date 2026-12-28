"""Scaled 4x256 native replication with source/clock control and false-answer stress."""
import argparse,json
from pathlib import Path
import torch

from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.research.cam_context import FactKey
from ziwago.research.cam_dht_version import VersionDeclaration
from ziwago.research.cam_eligible_bucket import eligible_bucket_trial
from tools.probes.cam_source_pair_credit_probe import observe,bank,TRAIN_KEYS,HELD_KEYS
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_source_pair_credit import MODES,SourcePairPolicy,apply_source_pair_credit,proposal
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy,apply_certified_maxmin

def fixture(core,seed):
    keys=tuple(FactKey(f"scaled-entity-{j}","response","counterfactual-scaled") for j in range(4))
    values=(("basal","predictions"),("bottom-up","top-down"))
    pairs=[];dec=[];line=[];specs=[]
    for j,key in enumerate(keys):
        a,b=values[j%2][::(-1 if (seed+j//2)%2 else 1)]
        for k,(value,start,end) in enumerate(((a,0,10),(b,10,20),(a,20,30),(b,20,30))):
            prompt=f"cuefam{j+6} cuefam{k} corge"
            query=f"cuefam{j+6} corge"
            assert len(core.encode_text(value))==1 and core.encode_text(value)[0] not in core.encode_text(query)
            pairs.append(TokenizedDialogPair("cam_xcv_scaled_sources",core.encode_text(prompt),core.encode_text(value),2.5,split="train"))
            dec.append(VersionDeclaration(f"k{j}v{k}",key,value,start,end,"caller-fixture"))
            line.append((f"fact-{j}",k));specs.append(dict(key=j,value=value,start=start,end=end,prompt=prompt,query=query))
    return keys,pairs,tuple(dec),tuple(line),specs

def collect(core,index,key,j,world,v,known,*,terminal=False,bucket_mode="expand",events=True):
    anchor=_identity(core);prompt=f"cuefam{j+6} corge"
    resolution=index.ledger.query(key,valid_at=v,known_at=known)
    expected=resolution.value if resolution.status=="known" else None
    target=None if expected is None else core.encode_text(expected)[0]
    case=GenerationCase(f"{j}-{world}",f"key-{j}",prompt,(expected or "quux",))
    with core.evaluation_context(strict_content=True),eligible_bucket_trial(index,key,valid_at=v,known_at=known,mode=bucket_mode,disposable=True) as (decision,receipts,exp):
        warm=[];q=core.compute_stimulus_vec64(core.encode_text(prompt))
        for _ in range(4):
            t=int(core.chemistry.tick);theta=core.life.hippo.theta;before=theta._token_index
            out=core.life.tick(core,q.clone(),hippocampal_learning_override=False,token_event=events)
            assert int(core.chemistry.tick)==t+1 and theta._token_index==before+int(events) and len(out.zone_event_frames)==1 and out.zone_event_frames[0].tick_id==t+1
            warm.append(dict(tick=t+1,q_sha=data_sha256(q),token_index=theta._token_index,ids=list(core.life._last_hippo.recalled_episode_ids)))
        prep=_identity(core)
        with observe(core) as observed:
            free=run_native_generation_probe(core,[case],max_tokens=3,max_physical_ticks=256,max_seconds=60,detailed_delivery=True,release_adaptation=True,query_preparation_mode=MODE)["rows"][0]
        assert _identity(core)==prep and len(observed)==len(free["raw_decisions"])
        for o,r in zip(observed,free["raw_decisions"],strict=True):
            assert o["eventful"] is r["eventful"] and o["q_sha"]==r["query_sha256"] and o["logits_sha256"]==r["raw_logits_sha256"]
        condition=[]
        if terminal and expected is not None:
            with core.evaluation_context(strict_content=True),observe(core) as condition:
                core.moe_cortex.release_fast_spike_adaptation()
                qraw=core.compute_stimulus_vec64(core.encode_text(prompt))
                bindings=core.role_filler_binder.extract_slot_bindings(prompt)
                qvec,poles,_=core._prepare_language_query(prompt,qraw,use_ngrams=False,fast=True,role_filler_bindings=bindings,query_preparation_mode=MODE)
                qv=core._decoder_query(qvec,poles).detach().clone()
                core.son_column.reset_for_new_stimulus(qvec,initial_epistemic_drive=1.)
                core._language_token_distribution(qv,[],0)
                core._language_token_distribution(qv,[target],1)
            assert _identity(core)==prep and len(condition)==2 and condition[0]["prefix"]==[] and condition[1]["prefix"]==[target]
    assert _identity(core)==anchor
    for o in observed+condition:assert set(o["sources"])<=set(decision["allowed_ids"])
    if condition:assert condition[0]["q_sha"]==observed[0]["q_sha"]
    return dict(key=j,world=world,prompt=prompt,expected=expected,target=target,decision=decision,warm=warm,receipts=receipts,expansions=exp,free=free,observed=observed,conditional=condition,valid_at=v,known_at=known,bucket_mode=bucket_mode,token_events=events)

def run(seed):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    geometry=dict(columns=len(c.moe_cortex.columns),neurons_per_column=int(c.moe_cortex.neurons_per_column),top_k=int(c.moe_cortex.top_k_active))
    assert geometry==dict(columns=4,neurons_per_column=256,top_k=2)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);state=c.export_runtime_state();index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["scaled-certified-maxmin",seed,manifest]),disposable=True)
        end=int(c.chemistry.tick)
        records=[dict(episode_id=b.episode_id,record_id=b.record.record_id,value=b.record.value,acquired=b.record.acquired_at) for b in index.bindings]
        fit=[collect(c,index,keys[j],j,w,v,end,terminal=True) for j in TRAIN_KEYS for w,v in (("A",5),("B",15))]
        x,y,t,selected,terminal_selected=bank(c,fit);bank_sha=data_sha256([x,y,t])
        old_W=c.spiking_language_loop.w_projector.detach().clone()
        arms={};admission="admitted";certificate=None
        if not len(x):admission="no_complete_native_source_bound_pair"
        elif not len(t):admission="no_eventful_terminal_witness"
        else:
            try:
                for mode in MODES:proposal(old_W,x,y,t,c.spiking_language_loop.token_to_col[c.eos_token_id],SourcePairPolicy(mode))
            except ValueError as exc:
                if str(exc)!="Degenerate protected source-credit direction":raise
                admission="degenerate_protected_direction"
        for arm in (("ordinary",*MODES,"maxmin") if admission=="admitted" else ("ordinary",)):
            if arm=="maxmin":
                update=apply_certified_maxmin(c,policy=MaxMinPolicy(),X=x,Y=y,T=t,bank_sha256=bank_sha,anchor_sha256=anchor,source_sha256=source,disposable=True)
                certificate=update
                if update["actual_projector_atomic_writes"]==0:
                    assert _identity(c)==anchor
                    # No duplicate native run or fabricated treatment outcome.
                    arms[arm]=dict(update=update,projector=c.spiking_language_loop.w_projector.tolist(),evaluation=[],ordinary_reference=True,controls=[],future=[])
                    print(seed,admission,arm,update["status"],"no write",flush=True)
                    continue
            elif arm!="ordinary":
                update=apply_source_pair_credit(c,policy=SourcePairPolicy(arm),x=x,y=y,terminal=t,bank_sha256=bank_sha,anchor_sha256=anchor,source_sha256=source,disposable=True)
            else:update=None
            trained_anchor=_identity(c)
            ev=[collect(c,index,key,j,w,v,end,terminal=(w in ("A","B"))) for j,key in enumerate(keys) for w,v in (("A",5),("B",15),("conflict",25),("unknown",35))]
            assert _identity(c)==trained_anchor
            # Scope/clock stress: same physical input, four declared
            # presentations, same held queries, strict native bucket scan vs
            # expansion and token-clock hold. Future-acquisition silence is
            # scored independently; it is not true semantic abstention.
            controls=[];future=[]
            if arm in ("ordinary","maxmin"):
                for mode,events in (("native",True),("expand",False)):
                    for j in HELD_KEYS:
                        for world,v in (("A",5),("B",15),("conflict",25),("unknown",35)):
                            controls.append(collect(c,index,keys[j],j,world,v,end,bucket_mode=mode,events=events))
                future=[collect(c,index,keys[j],j,"future",5,0) for j in HELD_KEYS]
            assert _identity(c)==trained_anchor
            arms[arm]=dict(update=update,projector=c.spiking_language_loop.w_projector.tolist(),evaluation=ev,ordinary_reference=False,controls=controls,future=future)
            print(seed,admission,arm,len(selected),len(terminal_selected),[(g,sum(r["free"]["completed_correct"] for r in ev if r["key"] in g and r["expected"] is not None),sum(r["observed"][0]["eventful"] for r in ev if r["key"] in g and r["expected"] is not None)) for g in (TRAIN_KEYS,HELD_KEYS)],flush=True)
            c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
        return dict(seed=seed,geometry=geometry,source_sha256=source,anchor=anchor,train_ticks=end,chronology=chrono,records=records,specs=specs,
            train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,fit=fit,admission=admission,bank_sha256=bank_sha,selected=selected,terminal_selected=terminal_selected,
            start_projector=old_W.tolist(),eos_id=c.eos_token_id,arms=arms,certificate=certificate,initial_restored=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1061,1063,1069]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require unused output, unique bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_SCALED_NATIVE_CERTIFIED_MAXMIN_CREDIT_DIAGNOSTIC",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
