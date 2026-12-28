"""Actual native empty-scope no-candidate pruning, with physical parity.
No digest bypass, no changes to theta, direct/PPR call or decoder action.
"""
import argparse,json,time,copy
from pathlib import Path
import torch
from tools.probes.cam_orthogonal_epistemic_probe import fixture,HELD_KEYS,TRAIN_KEYS,collect_split,fit_bank
from tools.probes.cam_native_phase21 import MODULES,MODE
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_native_retry_bank_probe import eval_arm
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_dht_version import bind_native_versions
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_source_availability import AvailabilityPolicy
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,apply_sparse_terminal_margin
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def strip_metrics(node):
    if isinstance(node,dict):
        return {k:strip_metrics(v) for k,v in node.items() if k not in ("actual_inspected_records","actual_inspected_at_cue","prune_empty_scope")}
    if isinstance(node,list):return [strip_metrics(x) for x in node]
    return node

def counts(rows):
    out=dict(known=0,invalid=0,known_inspected=0,invalid_inspected=0,direct_calls=0,ticks=0,frames=0,rollouts=0,actual_retry=0)
    for r in rows:
        known=r["expected"] is not None
        for a in r["arms"].values():
            out["known" if known else "invalid"]+=1
            out["actual_retry"]+=a["actual_retry_count"];out["ticks"]+=a["physical_ticks"]
            for stage in (a["first"],a["second"]):
                if stage is None:continue
                out["rollouts"]+=1;out["frames"]+=sum(len(o["ticks"]) for o in stage["free"]["raw_decisions"])
                for rec in stage["receipts"]:
                    if "actual_ids" in rec:
                        out["direct_calls"]+=1;out["known_inspected" if known else "invalid_inspected"]+=rec["actual_inspected_records"]
    return out

def run(seed):
    c,_=build_scaled(seed);keys,pairs,dec,line,specs=fixture(c,seed)
    assert (len(c.moe_cortex.columns),c.moe_cortex.neurons_per_column,c.moe_cortex.top_k_active)==(4,256,2)
    origin=c.export_runtime_state();init=data_sha256(origin);source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE)
    availability=AvailabilityPolicy("epistemic_simplex",1.)
    try:
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=line,training_sha256=manifest,anchor_sha256=init,source_sha256=source,disposable=True) as chrono:
            c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        anchor=_identity(c);end=int(c.chemistry.tick)
        index=bind_native_versions(c,pairs,dec,chrono,anchor_sha256=anchor,source_sha256=source,namespace=data_sha256(["native-retry-controller",seed,manifest]),disposable=True)
        W0=c.spiking_language_loop.w_projector.detach().clone();next_id=c.encode_text("next")[0]
        fit=collect_split(c,index,keys,TRAIN_KEYS,end,availability);bank,admission=fit_bank(c,fit);selected=[];protected=[];update=None
        if bank is not None:
            X,Y,_,selected,_=bank
            qualified=[r for r in fit if r["world"] in ("A","B") and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==c.eos_token_id]
            protected=[(r["key"],r["world"],1) for r in qualified];T=torch.tensor([r["conditional"][1]["feature"] for r in qualified],dtype=torch.float32)
            if len(T):update=apply_sparse_terminal_margin(c,policy=SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048,polish_rounds=4),X=X,Y=Y,T=T,
                    bank_sha256=data_sha256([X,Y,T]),anchor_sha256=anchor,source_sha256=source,disposable=True)
        W1=c.spiking_language_loop.w_projector.detach().clone();trained=_identity(c);arms={};elapsed={}
        for name in (("reference","pruned") if seed%4==1 else ("pruned","reference")):
            start=time.monotonic();arms[name]=eval_arm(c,index,keys,end,availability,trained,next_id,prune_empty_scope=name=="pruned");elapsed[name]=time.monotonic()-start
        a,b=arms["reference"],arms["pruned"]
        assert strip_metrics(a)==strip_metrics(b)
        for x,y in zip(a,b,strict=True):
            for m in x["arms"]:
                for s in ("first","second"):
                    p,q=x["arms"][m][s],y["arms"][m][s]
                    if p is None:assert q is None;continue
                    for i,j in zip(p["receipts"],q["receipts"],strict=True):
                        if "actual_ids" in i:assert j["actual_inspected_records"]==(i["actual_inspected_records"] if p["decision"]["allowed_ids"] else 0)
                    for i,j in zip(p["cues"],q["cues"],strict=True):
                        assert j["actual_inspected_at_cue"]==(i["actual_inspected_at_cue"] if p["decision"]["allowed_ids"] else 0)
        print(seed,counts(a),counts(b),elapsed,flush=True)
        return dict(seed=seed,geometry=[4,256,2],source_sha256=source,train_ticks=end,record_count=len(index.bindings),train_keys=TRAIN_KEYS,held_keys=HELD_KEYS,anchor=trained,
                    initial_restored=True,start_projector=W0.tolist(),projector=W1.tolist(),eos_id=c.eos_token_id,halt_id=c.encode_text("halt")[0],retry_id=next_id,fit=fit,admission=admission,
                    selected=selected,protected=protected,update=update,arms=arms,timing=elapsed,counts={m:counts(rows) for m,rows in arms.items()})
    finally:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert _identity(c)==init

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[1153,1327,1361]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(a.seeds)<=5 or len(a.seeds)!=len(set(a.seeds)):p.error("Require new output and bounded seeds")
    rows=[run(s) for s in a.seeds]
    with a.out.open("x") as f:json.dump(dict(status="ACTUAL_NATIVE_EMPTY_SCOPE_BUCKET_PRUNE",fixtures=rows,G3_tested=False,release_permitted=False),f,separators=(",",":"),allow_nan=False)
if __name__=="__main__":main()
