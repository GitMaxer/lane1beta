"""Native 4x256 source availability and explicitly supervised halt + EOS experiment."""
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

from tools.probes.cam_scaled_certified_maxmin_probe import fixture
from ziwago.research.cam_source_availability import AvailabilityPolicy,source_availability_trial

def collect(core,index,key,j,world,v,known,*,terminal=False,bucket_mode="expand",events=True,policy=AvailabilityPolicy()):
    anchor=_identity(core);prompt=f"cuefam{j+6} corge"
    resolution=index.ledger.query(key,valid_at=v,known_at=known)
    expected=resolution.value if resolution.status=="known" else None
    label=expected or "halt"
    target=core.encode_text(label)[0]
    case=GenerationCase(f"{j}-{world}",f"key-{j}",prompt,(label,))
    with core.evaluation_context(strict_content=True),eligible_bucket_trial(index,key,valid_at=v,known_at=known,mode=bucket_mode,disposable=True) as (decision,receipts,exp),source_availability_trial(core,policy,disposable=True) as cue_rows:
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
        if terminal:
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
    if condition:assert condition[0]["q_sha"]==observed[0]["q_sha"] and condition[0]["feature_sha256"]==observed[0]["feature_sha256"]
    assert len(cue_rows)==len(observed)+len(condition)
    for o,cue in zip(observed+condition,cue_rows,strict=True):
        assert o["pos"]==cue["position"] and o["sources"]==cue["source_ids"] and abs(o["episodic_norm"]-cue["episodic_norm"])<1e-8
    return dict(key=j,world=world,prompt=prompt,expected=expected,label=label,target=target,cues=cue_rows,decision=decision,warm=warm,receipts=receipts,expansions=exp,free=free,observed=observed,conditional=condition,valid_at=v,known_at=known,bucket_mode=bucket_mode,token_events=events)

WORLDS=(("A",5),("B",15),("conflict",25),("unknown",35))
POLICIES=(AvailabilityPolicy(),AvailabilityPolicy("constant",1.),AvailabilityPolicy("signed",1.))

def fit_bank(core,rows):
    """No held-key inputs; first-token labels plus explicit halt terminal EOS.
    Preserve the naturally observed known terminal logits, not refusal logits.
    """
    loop=core.spiking_language_loop
    assert {r["key"] for r in rows}==set(TRAIN_KEYS)
    X=[];Y=[];T=[];selected=[];protected=[]
    for key in TRAIN_KEYS:
        group=[r for r in rows if r["key"]==key]
        assert len(group)==4 and {r["world"] for r in group}=={w for w,_ in WORLDS}
        def admissible(r):
            first,terminal=r["conditional"]
            known=r["expected"] is not None
            return (first["eventful"] and terminal["eventful"]
                    and r["cues"][0]["supported"]==known
                    and (known or not r["decision"]["allowed_ids"])
                    and (not known or terminal["argmax"]==core.eos_token_id))
        # As in XCV, do not teach one side of an incomplete counterfactual
        # key. In particular a known retrieval miss is NOT a refusal label.
        if not all(admissible(r) for r in group):
            continue
        for r in group:
            first,terminal=r["conditional"]
            known=r["expected"] is not None
            X.append(first["feature"]);Y.append(loop.token_to_col[r["target"]]);selected.append((r["key"],r["world"],0))
            if known:
                T.append(terminal["feature"]);protected.append((r["key"],r["world"],1))
            else:
                assert r["label"]=="halt" and terminal["prefix"]==[r["target"]]
                X.append(terminal["feature"]);Y.append(loop.token_to_col[core.eos_token_id]);selected.append((r["key"],r["world"],1))
    if not X or not T:
        return None
    return torch.tensor(X,dtype=torch.float32),torch.tensor(Y,dtype=torch.long),torch.tensor(T,dtype=torch.float32),selected,protected

def run(seed):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);state=c.export_runtime_state();index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["source-availability",seed,manifest]),disposable=True)
        end=int(c.chemistry.tick)
        records=[dict(episode_id=b.episode_id,record_id=b.record.record_id,value=b.record.value,acquired=b.record.acquired_at) for b in index.bindings]
        old_W=c.spiking_language_loop.w_projector.detach().clone()
        arms={}
        for policy in POLICIES:
            fit=[collect(c,index,keys[j],j,w,v,end,terminal=True,policy=policy) for j in TRAIN_KEYS for w,v in WORLDS]
            before=[collect(c,index,keys[j],j,w,v,end,terminal=True,policy=policy) for j in HELD_KEYS for w,v in WORLDS]
            bank=fit_bank(c,fit)
            update=None;after=[];controls=[];selected=[];protected=[]
            if bank is not None:
                X,Y,T,selected,protected=bank
                update=apply_certified_maxmin(c,policy=MaxMinPolicy(row_contract="mixed"),X=X,Y=Y,T=T,bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
                if update["actual_projector_atomic_writes"]:
                    trained=_identity(c)
                    after=[collect(c,index,keys[j],j,w,v,end,terminal=True,policy=policy) for j in range(4) for w,v in WORLDS]
                    if policy.mode=="signed":
                        for j in HELD_KEYS:
                            for w,v in WORLDS:
                                for ab in (AvailabilityPolicy("inverted",1.),AvailabilityPolicy("constant",1.),AvailabilityPolicy()):
                                    controls.append(collect(c,index,keys[j],j,w,v,end,policy=ab))
                                controls.append(collect(c,index,keys[j],j,w,v,end,policy=policy,events=False))
                                controls.append(collect(c,index,keys[j],j,w,v,end,policy=policy,bucket_mode="native"))
                            controls.append(collect(c,index,keys[j],j,"future",5,0,policy=policy))
                    assert _identity(c)==trained
            arms[policy.mode]=dict(fit=fit,before=before,after=after,controls=controls,update=update,selected=selected,protected=protected,projector=c.spiking_language_loop.w_projector.tolist())
            print(seed,policy.mode,"fit",selected,None if update is None else (update["status"],round(update["dual_upper"],4),round(update["native_fp32_primal_lower"],4)),[(r["world"],r["free"]["observed_output"],r["free"]["finish_reason"]) for r in after if r["key"] in HELD_KEYS],flush=True)
            c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
        return dict(seed=seed,geometry=[4,256,2],source_sha256=source,anchor=anchor,train_ticks=end,chronology=chrono,records=records,specs=specs,
                    train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,start_projector=old_W.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],arms=arms,initial_restored=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1073,1079,1087]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require unused output, unique bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_SOURCE_AVAILABILITY_EXPLICIT_HALT_CREDIT",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
