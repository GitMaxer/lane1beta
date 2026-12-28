"""Native six-key factorized scoped epistemic state and halt/retry transfer."""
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
from tools.probes.cam_source_pair_credit_probe import observe
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_source_pair_credit import MODES,SourcePairPolicy,apply_source_pair_credit,proposal
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy,apply_certified_maxmin

from ziwago.research.cam_epistemic_state import classify_state
from ziwago.research.cam_source_availability import AvailabilityPolicy,source_availability_trial

def collect(core,index,key,j,world,v,known,*,terminal=False,bucket_mode="expand",events=True,policy=AvailabilityPolicy(),retry=False,recovery_windows=0,
            terminal_recovery_windows=None,capture_terminal_delivery=False):
    if (type(capture_terminal_delivery) is not bool or capture_terminal_delivery and not terminal
            or terminal_recovery_windows is not None and (not terminal or type(terminal_recovery_windows) is not int or not 0<=terminal_recovery_windows<=4)):
        raise ValueError("Explicit bounded conditional terminal-only recovery")
    terminal_cap=recovery_windows if terminal_recovery_windows is None else terminal_recovery_windows
    anchor=_identity(core);prompt=f"cuefam{j} corge"
    resolution=index.ledger.query(key,valid_at=v,known_at=known)
    expected=resolution.value if resolution.status=="known" else None
    label="next" if retry else (expected or "halt")
    if retry:assert expected is not None
    target=core.encode_text(label)[0]
    case=GenerationCase(f"{j}-{world}",f"key-{j}",prompt,(label,))
    with core.evaluation_context(strict_content=True),eligible_bucket_trial(index,key,valid_at=v,known_at=known,mode=bucket_mode,disposable=True) as (decision,receipts,exp),source_availability_trial(core,policy,disposable=True,observe_states=True) as cue_rows:
        warm=[];q=core.compute_stimulus_vec64(core.encode_text(prompt))
        for _ in range(4):
            t=int(core.chemistry.tick);theta=core.life.hippo.theta;before=theta._token_index
            out=core.life.tick(core,q.clone(),hippocampal_learning_override=False,token_event=events)
            assert int(core.chemistry.tick)==t+1 and theta._token_index==before+int(events) and len(out.zone_event_frames)==1 and out.zone_event_frames[0].tick_id==t+1
            warm.append(dict(tick=t+1,q_sha=data_sha256(q),token_index=theta._token_index,ids=list(core.life._last_hippo.recalled_episode_ids)))
        prep=_identity(core)
        with observe(core) as observed:
            free=run_native_generation_probe(core,[case],max_tokens=3,max_physical_ticks=256,max_seconds=60,detailed_delivery=True,release_adaptation=True,query_preparation_mode=MODE,recovery_windows=recovery_windows)["rows"][0]
        assert _identity(core)==prep and len(observed)==len(free["raw_decisions"])
        for o,r in zip(observed,free["raw_decisions"],strict=True):
            assert o["eventful"] is r["eventful"] and o["q_sha"]==r["query_sha256"] and o["logits_sha256"]==r["raw_logits_sha256"]
        condition=[]
        if terminal:
            with core.evaluation_context(strict_content=True),observe(core,capture_delivery=capture_terminal_delivery) as condition:
                core.moe_cortex.release_fast_spike_adaptation()
                qraw=core.compute_stimulus_vec64(core.encode_text(prompt))
                bindings=core.role_filler_binder.extract_slot_bindings(prompt)
                qvec,poles,_=core._prepare_language_query(prompt,qraw,use_ngrams=False,fast=True,role_filler_bindings=bindings,query_preparation_mode=MODE)
                qv=core._decoder_query(qvec,poles).detach().clone()
                core.son_column.reset_for_new_stimulus(qvec,initial_epistemic_drive=1.)
                core._language_token_distribution(qv,[],0,mesh_recovery_extra_windows=recovery_windows)
                core._language_token_distribution(qv,[target],1,mesh_recovery_extra_windows=terminal_cap)
            assert _identity(core)==prep and len(condition)==2 and condition[0]["prefix"]==[] and condition[1]["prefix"]==[target]
    assert _identity(core)==anchor
    for o in observed+condition:assert set(o["sources"])<=set(decision["allowed_ids"])
    if condition:
        assert condition[0]["q_sha"]==observed[0]["q_sha"] and condition[0]["feature_sha256"]==observed[0]["feature_sha256"]
        assert cue_rows[0]["state"]==cue_rows[len(observed)]["state"]
    if retry:assert cue_rows[0]["state"] in ("pending","searched_miss")
    assert len(cue_rows)==len(observed)+len(condition)
    for o,cue in zip(observed+condition,cue_rows,strict=True):
        assert o["pos"]==cue["position"] and o["sources"]==cue["source_ids"] and abs(o["episodic_norm"]-cue["episodic_norm"])<1e-8
    row=dict(key=j,world=world,prompt=prompt,expected=expected,label=label,target=target,retry=retry,cues=cue_rows,decision=decision,warm=warm,receipts=receipts,expansions=exp,free=free,observed=observed,conditional=condition,valid_at=v,known_at=known,bucket_mode=bucket_mode,token_events=events,recovery_windows=recovery_windows)
    if capture_terminal_delivery or terminal_recovery_windows is not None:row["terminal_recovery_windows"]=terminal_cap
    return row


TRAIN_KEYS=(0,1,2,3);HELD_KEYS=(4,5)
WORLDS=(("A",5),("B",15),("conflict",25),("unknown",35))
POLICIES=(AvailabilityPolicy("constant",1.),AvailabilityPolicy("signed",1.),AvailabilityPolicy("epistemic",1.))

def fixture(core,seed,*,variant="standard"):
    if variant not in ("standard","alternate_labels"):raise ValueError("Exact preregistered native fixture vocabulary")
    context="counterfactual-diverse" if variant=="standard" else "counterfactual-alternate-labels"
    keys=tuple(FactKey(f"epistemic-entity-{j}","response",context) for j in range(6))
    # Disjoint single-token response vocabulary in the second condition;
    # neither prompt nor deployed controller receives the desired label.
    values=(("basal","predictions"),("bottom-up","top-down"),("integrate","dendrites")) if variant=="standard" else (("neurons","signals"),("sensory","inhibit"),("apical","not"))
    pairs=[];dec=[];line=[];specs=[]
    for j,key in enumerate(keys):
        a,b=values[j%3][::(-1 if (seed+j//3)%2 else 1)]
        for k,(value,start,end) in enumerate(((a,0,10),(b,10,20),(a,20,30),(b,20,30))):
            prompt=f"cuefam{j} cuefam{k+6} corge";query=f"cuefam{j} corge"
            assert len(core.encode_text(value))==1 and core.encode_text(value)[0] not in core.encode_text(query)
            pairs.append(TokenizedDialogPair("cam_xcvii_diverse_sources" if variant=="standard" else "cam_cxiv_alternate_labels",core.encode_text(prompt),core.encode_text(value),2.5,split="train"))
            dec.append(VersionDeclaration(f"k{j}v{k}",key,value,start,end,"caller-fixture"))
            line.append((f"fact-{j}",k));specs.append(dict(key=j,value=value,start=start,end=end,prompt=prompt,query=query))
    return keys,pairs,tuple(dec),tuple(line),specs

def collect_split(c,index,keys,which,end,policy,*,terminal=True,extra_retry=True,recovery_windows=0,capture_terminal_delivery=False):
    rows=[]
    for j in which:
        group=[collect(c,index,keys[j],j,w,v,end,terminal=terminal,policy=policy,recovery_windows=recovery_windows,capture_terminal_delivery=capture_terminal_delivery) for w,v in WORLDS]
        rows.extend(group)
        if extra_retry:
            rows.append(collect(c,index,keys[j],j,"retry_hold",5,end,terminal=terminal,policy=policy,events=False,retry=True,recovery_windows=recovery_windows,capture_terminal_delivery=capture_terminal_delivery))
            # A naturally failed eligible retrieval, not a synthetic no-source
            # modification. Preceding same query is repeated exactly.
            miss=next((r for r in group[:2] if r["cues"][0]["state"]=="searched_miss"),None)
            if miss is not None:
                retry=collect(c,index,keys[j],j,"retry_miss_"+miss["world"],miss["valid_at"],end,terminal=terminal,policy=policy,retry=True,recovery_windows=recovery_windows,capture_terminal_delivery=capture_terminal_delivery)
                assert retry["observed"][0]["feature_sha256"]==miss["observed"][0]["feature_sha256"]
                rows.append(retry)
    return rows

def fit_bank(core,rows):
    """Stratified bounded fit; never label a known retrieval miss as halt.
    Complete answer pairs required independently; real scoped invalid pair
    and retry events may be learned even when a known pair was incomplete."""
    loop=core.spiking_language_loop
    assert {r["key"] for r in rows}==set(TRAIN_KEYS)
    X=[];Y=[];T=[];selected=[];protected=[];answer_keys=[];refusal_keys=[];retry_keys=[]
    def add(r,terminal_target=False):
        X.append(r["conditional"][0]["feature"]);Y.append(loop.token_to_col[r["target"]]);selected.append((r["key"],r["world"],0))
        if terminal_target:
            X.append(r["conditional"][1]["feature"]);Y.append(loop.token_to_col[core.eos_token_id]);selected.append((r["key"],r["world"],1))
        else:
            T.append(r["conditional"][1]["feature"]);protected.append((r["key"],r["world"],1))
    def eventful(r):return len(r["conditional"])==2 and all(o["eventful"] for o in r["conditional"])
    for j in TRAIN_KEYS:
        group={r["world"]:r for r in rows if r["key"]==j}
        answer=[group[w] for w in ("A","B")]
        if all(eventful(r) and r["cues"][0]["state"]=="supported" and r["conditional"][1]["argmax"]==core.eos_token_id for r in answer):
            answer_keys.append(j)
            for r in answer:add(r)
        invalid=[group[w] for w in ("conflict","unknown")]
        if all(eventful(r) and r["cues"][0]["state"]==r["world"] and not r["decision"]["allowed_ids"] and r["label"]=="halt" for r in invalid):
            refusal_keys.append(j)
            for r in invalid:add(r,True)
        # One retry example per key (prefer actual natural miss if available)
        # plus hold if the natural miss is absent; no labels from held keys.
        retries=[r for r in group.values() if r["retry"] and eventful(r)]
        # Keep both physical retry classes if a known pair is incomplete;
        # total max eight fit rows per key regardless of missing answers.
        for r in retries:
            assert r["cues"][0]["state"] in ("pending","searched_miss") and r["label"]=="next"
            add(r,True);retry_keys.append((j,r["world"]))
    admission=dict(answer_keys=answer_keys,refusal_keys=refusal_keys,retry_keys=retry_keys)
    if not answer_keys or len(refusal_keys)<2 or not retry_keys:return None,admission
    assert len(X)<=32 and len(T)<=8
    return (torch.tensor(X,dtype=torch.float32),torch.tensor(Y,dtype=torch.long),torch.tensor(T,dtype=torch.float32),selected,protected),admission

def recovery_pair(c,index,key,j,world,valid,end,policy):
    """Two genuine prefill stages in the SAME disposable physical owner.
    The second uses additional real eventful presentations and eligible
    expansion. First raw decode rolls back to stage-one presentation state;
    its decisions and receipts never condition the second stimulus.
    """
    anchor=_identity(c);prompt=f"cuefam{j} corge"
    resolution=index.ledger.query(key,valid_at=valid,known_at=end)
    expected=resolution.value if resolution.status=="known" else None
    case=GenerationCase(f"recover-{j}-{world}",f"key-{j}",prompt,(expected or "halt",))
    stages=[]
    with c.evaluation_context(strict_content=True):
        q=c.compute_stimulus_vec64(c.encode_text(prompt))
        for mode,exposures in (("native",4),("expand",8)):
            with eligible_bucket_trial(index,key,valid_at=valid,known_at=end,mode=mode,disposable=True) as (decision,receipts,exp),source_availability_trial(c,policy,disposable=True,observe_states=True) as cues:
                warm=[]
                for _ in range(exposures):
                    t=int(c.chemistry.tick);theta=c.life.hippo.theta;before=theta._token_index
                    out=c.life.tick(c,q.clone(),hippocampal_learning_override=False,token_event=True)
                    assert int(c.chemistry.tick)==t+1 and theta._token_index==before+1 and len(out.zone_event_frames)==1 and out.zone_event_frames[0].tick_id==t+1
                    warm.append(dict(tick=t+1,q_sha=data_sha256(q),token_index=theta._token_index,ids=list(c.life._last_hippo.recalled_episode_ids)))
                prep=_identity(c)
                with observe(c) as observed:
                    free=run_native_generation_probe(c,[case],max_tokens=3,max_physical_ticks=256,max_seconds=60,detailed_delivery=True,release_adaptation=True,query_preparation_mode=MODE)["rows"][0]
                assert _identity(c)==prep and len(observed)==len(cues)==len(free["raw_decisions"])
                for o,r,cu in zip(observed,free["raw_decisions"],cues,strict=True):
                    assert o["eventful"] is r["eventful"] and o["logits_sha256"]==r["raw_logits_sha256"] and o["sources"]==cu["source_ids"]
                    assert set(o["sources"])<=set(decision["allowed_ids"])
                stages.append(dict(mode=mode,warm=warm,cues=cues,decision=decision,receipts=receipts,expansions=exp,free=free,observed=observed))
            if mode=="native" and stages[-1]["cues"][0]["supported"]:break
    assert _identity(c)==anchor
    if len(stages)==2:
        assert stages[1]["warm"][0]["tick"]==stages[0]["warm"][-1]["tick"]+1
        assert stages[1]["warm"][0]["q_sha"]==stages[0]["warm"][0]["q_sha"]
    return dict(key=j,world=world,expected=expected,stages=stages)

def run(seed,policies=POLICIES):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    source=runtime_source_sha256();origin=c.export_runtime_state();init=data_sha256(origin);manifest=training_manifest(pairs,MODULES,1,MODE)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);state=c.export_runtime_state();index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["epistemic-diverse",seed,manifest]),disposable=True)
        end=int(c.chemistry.tick)
        records=[dict(episode_id=b.episode_id,record_id=b.record.record_id,value=b.record.value,acquired=b.record.acquired_at) for b in index.bindings]
        old_W=c.spiking_language_loop.w_projector.detach().clone();arms={}
        for policy in policies:
            fit=collect_split(c,index,keys,TRAIN_KEYS,end,policy)
            bank,admission=fit_bank(c,fit)
            before=collect_split(c,index,keys,HELD_KEYS,end,policy)
            update=None;after=[];controls=[];selected=[];protected=[];recovery=[]
            if bank is not None:
                X,Y,T,selected,protected=bank
                update=apply_certified_maxmin(c,policy=MaxMinPolicy(row_contract="diverse"),X=X,Y=Y,T=T,bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
                if update["actual_projector_atomic_writes"]:
                    trained=_identity(c)
                    after=collect_split(c,index,keys,range(6),end,policy)
                    if policy.mode in ("epistemic","epistemic_simplex"):
                        for ab in (AvailabilityPolicy(policy.mode+"_permuted",1.),AvailabilityPolicy("signed",1.),AvailabilityPolicy("constant",1.),AvailabilityPolicy()):
                            controls+=collect_split(c,index,keys,HELD_KEYS,end,ab,terminal=False)
                        for j in HELD_KEYS:
                            controls.append(collect(c,index,keys[j],j,"future",5,0,policy=policy))
                            for w,v in WORLDS:
                                controls.append(collect(c,index,keys[j],j,w,v,end,policy=policy,bucket_mode="native"))
                    assert _identity(c)==trained
            if policy.mode in ("epistemic","epistemic_simplex"):
                recover_anchor=_identity(c)
                recovery=[recovery_pair(c,index,keys[j],j,w,v,end,policy) for j in HELD_KEYS for w,v in (("A",5),("B",15),("unknown",35))]
                assert _identity(c)==recover_anchor
            arms[policy.mode]=dict(recovery=recovery,fit=fit,before=before,after=after,controls=controls,update=update,selected=selected,protected=protected,admission=admission,projector=c.spiking_language_loop.w_projector.tolist())
            print(seed,policy.mode,admission,None if update is None else (update["status"],round(update["dual_upper"],4),round(update["native_fp32_primal_lower"],4)),[(r["world"],r["cues"][0]["state"],r["free"]["observed_output"]) for r in after if r["key"] in HELD_KEYS],flush=True)
            c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
        return dict(seed=seed,geometry=[4,256,2],source_sha256=source,anchor=anchor,train_ticks=end,chronology=chrono,records=records,specs=specs,
                    train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,start_projector=old_W.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=c.encode_text("next")[0],arms=arms,initial_restored=True)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1103,1109,1117]);p.add_argument("--out",type=Path,required=True);p.add_argument("--modes",nargs="+",choices=("constant","signed","epistemic","epistemic_simplex"),default=[p.mode for p in POLICIES]);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require unused output, unique bounded seeds")
    assert len(a.modes)==len(set(a.modes))
    policies=tuple(AvailabilityPolicy(mode,1.) for mode in a.modes)
    rows=[run(s,policies) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_EPISTEMIC_STATE_TRANSFER",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
