"""Compare existing and native-stage-aligned local retry credit, fixed row cap.

Actual TRAIN strict-search first distributions and same-query conditional
next+EOS receipts; no held examples in either fit. Same W0, all natural TRAIN
known EOS guard, one bounded solver write and same native controller.
"""
import argparse,json
from pathlib import Path
import torch

from tools.probes.cam_epistemic_transfer_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect,collect_split,fit_bank
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_native_retry_controller_probe import WORLDS,first_digest
from tools.probes.cam_retry_bank_selection import choose_retry_rows
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_terminal_margin_credit import TerminalMarginPolicy,apply_terminal_margin
from ziwago.research.cam_native_retry_controller import NativeRetryPolicy,run_native_retry
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

ARMS=(("none","fixed"),("learned","phase_aligned"),("eligible","phase_aligned"))

def strict_capture(c,index,keys,end,policy):
    checked=[];retries=[]
    for j in TRAIN_KEYS:
        for world,valid,events in (("A",5,True),("B",15,True),("pending",5,False)):
            r=collect(c,index,keys[j],j,"strict_"+world,valid,end,terminal=False,bucket_mode="native",events=events,policy=policy,recovery_windows=1)
            checked.append(r)
            cue=r["cues"][0]
            eligible=(r["decision"]["status"]==cue["scope_status"]=="known" and bool(r["decision"]["allowed_ids"])
                      and not cue["supported"] and cue["state"] in ("pending","searched_miss")
                      and ((cue["state"]=="pending")==(cue["gate_attempts"]==0)==(cue["actual_direct_calls_at_cue"]==0)))
            if eligible:
                a=collect(c,index,keys[j],j,"strict_retry_"+world,valid,end,terminal=True,bucket_mode="native",events=events,policy=policy,retry=True,recovery_windows=1)
                assert a["observed"][0]["feature_sha256"]==r["observed"][0]["feature_sha256"]
                assert a["cues"][0]==cue and a["warm"]==r["warm"] and a["decision"]==r["decision"]
                retries.append(a)
    return checked,retries

def eval_arm(c,index,keys,end,availability,trained,next_id,*,prune_empty_scope=False,post_token_recovery=None):
    rows=[]
    for j in HELD_KEYS:
        for world,v,events in WORLDS:
            cutoff=0 if world=="future" else end
            prompt=f"cuefam{j} corge";res=index.ledger.query(keys[j],valid_at=v,known_at=cutoff)
            expected=res.value if res.status=="known" else None
            arms={}
            for mode,dwell in ARMS:
                a=run_native_retry(c,index,keys[j],valid_at=v,known_at=cutoff,prompt=prompt,next_token_id=next_id,
                    policy=NativeRetryPolicy(mode=mode,first_events=events,recovery_windows=1,availability=availability,retry_dwell=dwell,prune_empty_scope=prune_empty_scope,post_token_recovery=post_token_recovery),
                    anchor_sha256=trained,source_sha256=runtime_source_sha256(),disposable=True)
                assert _identity(c)==trained
                arms[mode+"_"+dwell]=a
            assert len({first_digest(r) for r in arms.values()})==1
            if arms["learned_phase_aligned"]["second"]:
                assert arms["learned_phase_aligned"]["second"]==arms["eligible_phase_aligned"]["second"]
            rows.append(dict(key=j,world=world,expected=expected,target=None if expected is None else c.encode_text(expected)[0],arms=arms))
    return rows

def run(seed):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    availability=AvailabilityPolicy("epistemic_simplex",1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick);state=c.export_runtime_state()
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-retry-controller",seed,manifest]),disposable=True)
        W0=c.spiking_language_loop.w_projector.detach().clone()
        fit=collect_split(c,index,keys,TRAIN_KEYS,end,availability)
        original,base_admission=fit_bank(c,fit)
        strict_checked,strict_retries=strict_capture(c,index,keys,end,availability)
        assert _identity(c)==anchor
        if original is not None:
            base_selected=original[3]
            base_map={(r["key"],r["world"]):r for r in fit}
            budget=sum(p==0 and base_map[j,w]["retry"] for j,w,p in base_selected)
            chosen=choose_retry_rows(fit,strict_retries,budget=budget,train_keys=TRAIN_KEYS)
        else:
            budget=0;chosen=[]
        nonretry=[r for r in fit if not r["retry"]]
        aligned_fit=nonretry+chosen
        qualified=[r for r in nonretry if r["world"] in ("A","B") and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
        protected=[(r["key"],r["world"],1) for r in qualified];T=torch.tensor([r["conditional"][1]["feature"] for r in qualified],dtype=torch.float32)
        arms={};next_id=c.encode_text("next")[0]
        for mode,bank_rows in (("original",fit),("aligned",aligned_fit)):
            bank,admission=fit_bank(c,bank_rows)
            selected=[];update=None
            if bank is not None and len(T):
                X,Y,_,selected,_=bank
                if mode=="aligned" and original is not None:
                    new_map={(r["key"],r["world"]):r for r in bank_rows}
                    assert [x for x in selected if not new_map[x[0],x[1]]["retry"]]==[x for x in base_selected if not base_map[x[0],x[1]]["retry"]]
                    assert len(selected)<=len(base_selected)
                update=apply_terminal_margin(c,policy=TerminalMarginPolicy(max_iterations=8192),X=X,Y=Y,T=T,bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
            W1=c.spiking_language_loop.w_projector.detach().clone();trained=_identity(c)
            rows=eval_arm(c,index,keys,end,availability,trained,next_id)
            arms[mode]=dict(anchor=trained,fit=bank_rows,admission=admission,selected=selected,protected=protected,update=update,projector=W1.tolist(),rows=rows)
            c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==anchor
        for a,b in zip(arms["original"]["rows"],arms["aligned"]["rows"],strict=True):
            x=a["arms"]["none_fixed"]["first"];y=b["arms"]["none_fixed"]["first"]
            assert x["warm"]==y["warm"] and x["cues"][0]==y["cues"][0] and x["decision"]==y["decision"]
        print(seed,budget,[(r["key"],r["world"],r["cues"][0]["state"]) for r in chosen],[(k,None if a["update"] is None else a["update"]["status"],
            [(r["key"],r["world"],r["arms"]["learned_phase_aligned"]["outcome"]["raw_output"]) for r in a["rows"]]) for k,a in arms.items()],flush=True)
        return dict(seed=seed,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,anchor=anchor,initial_restored=True,
                    strict_checked=strict_checked,strict_retries=strict_retries,budget=budget,chosen=[(r["key"],r["world"]) for r in chosen],
                    start_projector=W0.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=next_id,arms=arms,recovery_windows=1,guard_iterations=8192)
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1237,1249,1259]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require new output and bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_STAGE_ALIGNED_RETRY_BANK",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
