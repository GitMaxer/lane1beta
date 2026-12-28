#!/usr/bin/env python3
"""V628: exact same post-storage owner, physiological recovery without learning."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from functools import partial
from contextlib import nullcontext
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_open_role_continual_v613 import run
from tools.probes.native_order_margin_v627 import b_facts,b_held
from tools.probes.native_split_local_v619 import memory_pin
from tools.probes.native_full_vocab_retention import digest
from tools.probes.native_source_margin_v596 import capture_sequence
from tools.probes.native_margin_geometry_v597 import save_features
from tools.probes.deep_research.native_mode_generation import evaluate_mode
from tools.probes.deep_research.native_event_recovery import capture_membrane,substitute_membrane,weight_pins,physiology_receipt,idle_tick

CONDITIONS=(
    ("stock",0,1,True,None),("query_0",0,0,True,None),("query_2",0,2,True,None),
    ("query_4",0,4,True,None),("query_8",0,8,True,None),
    ("query_1_no_release",0,1,False,None),("query_8_no_release",0,8,False,None),
    ("idle_3",3,1,True,None),("idle_6",6,1,True,None),("idle_12",12,1,True,None),
    ("idle_24",24,1,True,None),("idle_48",48,1,True,None),
    ("refractory_pre",0,1,True,"refractory"),("voltage_pre",0,1,True,"voltage"),
    ("membrane_pre",0,1,True,"voltage_and_refractory"))
B_CHECK={"stock","query_8","idle_48","membrane_pre"}
TRACE_CHECK={"stock","query_8","idle_48","membrane_pre"}

def protocol(*,core,ids,train_A,Bfacts,Aheld,Bheld,learn,evaluate,cache,state,save,archive_base,pre):
    learn(False)
    anchor=digest(core);snap=core.export_runtime_state();pin=data_sha256(snap);mem=memory_pin(core);weights=weight_pins(core)
    state["recovery_protocol"]=dict(anchor=anchor,memory_sha=mem,weight_pins=weights,
         pre_B_membrane_sha=data_sha256(pre["membrane"]),conditions=[dict(name=n,idle_ticks=t,query_recovery=r,release_adaptation=l,substitution=g,
                  evaluate_B=n in B_CHECK,teacher_trace_check=n in TRACE_CHECK) for n,t,r,l,g in CONDITIONS],
         trace_prompts=[f.prompt for k,f in train_A if k.endswith("-0")],no_training=True);state["recovery_arms"]={};save()
    def restore():
        core.load_runtime_state(snap,remove_missing_attributes=True)
        if digest(core)!=anchor or data_sha256(snap)!=pin or memory_pin(core)!=mem or weight_pins(core)!=weights:
            raise RuntimeError("recovery owner rollback failed")
    def eval_subset(cases,recovery,release):
        p=digest(core)
        out=evaluate_mode(core,cases,"phase",cache=cache,max_tokens=4,max_seconds=300,max_ticks=5000,
                          recovery_windows=recovery,release_adaptation=release)
        if digest(core)!=p:raise RuntimeError("recovery evaluation owner drift")
        return out
    def learner_traces(recovery,name):
        owner=digest(core);rs=[];xs=[];ys=[]
        for key,f in train_A:
            if not key.endswith("-0"):continue
            x,y,r=capture_sequence(core,f,ids,cache,query_mode="phase",recovery_windows=recovery)
            r["key"]=key;rs.append(r);xs.extend(x);ys.extend(y)
            if digest(core)!=owner:raise RuntimeError("physical trace capture owner drift")
        positions=[p for r in rs for p in r["positions"]]
        out=dict(rows=len(ys),receipts=rs,expected_positions=len(positions),
             eventful_content=sum(p["eventful"] and p["target"]!=core.eos_token_id for p in positions),
             eventful_stop=sum(p["eventful"] and p["target"]==core.eos_token_id for p in positions),
             physical_ticks=sum(r["physical_ticks"] for r in rs),training_only=True)
        if xs:
            out["archive"]=save_features(archive_base.with_name(archive_base.stem+"-"+name+"-traces.npz"),
                        torch.stack(xs),ys,rs,data_sha256(core.spiking_language_loop.w_projector))
        return out
    for name,dose,recovery,release,group in CONDITIONS:
        restore();start=physiology_receipt(core);ticks=[]
        for _ in range(dose):ticks.append(idle_tick(core))
        current_weights=weight_pins(core);current_mem=memory_pin(core)
        changed=[k for k in weights if weights[k]!=current_weights[k]]
        row=dict(declared_idle_ticks=dose,query_recovery=recovery,release_adaptation=release,substitution=group,
                 idle_receipts=ticks,pre=start,after_idle=physiology_receipt(core),actual_idle_ticks=len(ticks),
                 weights_before=weights,weights_after_idle=current_weights,source_memory_unchanged=current_mem==mem,
                 changed_named_weight_groups=changed,release_permitted=False)
        if changed or current_mem!=mem:
            row.update(status="rejected_recovery_mutated_weights_or_source",owner_restored=True)
            restore();state["recovery_arms"][name]=row;save();continue
        same_before_substitution=digest(core)
        with (substitute_membrane(core,pre["membrane"],group) if group else nullcontext()):
            row["evaluated_physiology"]=physiology_receipt(core)
            if weight_pins(core)!=weights or memory_pin(core)!=mem:
                raise RuntimeError("substitution mutated learned weights or source")
            row["A"]=eval_subset(Aheld,recovery,release)
            if name in B_CHECK:row["B"]=eval_subset(Bheld,recovery,release)
            if name in TRACE_CHECK:row["training_traces"]=learner_traces(recovery,name)
            if weight_pins(core)!=weights or memory_pin(core)!=mem:raise RuntimeError("query/trace evaluation changed anchor weights or source")
        if digest(core)!=same_before_substitution:raise RuntimeError("membrane substitution did not exactly restore owner")
        row.update(status="complete",owner_restored=True)
        restore();state["recovery_arms"][name]=row;save()
    restore();state["recovery_anchor_restored"]=True;save()

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6271,6273])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        path=a.out/f"seed-{seed}.json";pre={}
        def stage_probe(core,label):
            if label=="pre_B":pre["membrane"]=capture_membrane(core)
            return dict(label=label,physiology=physiology_receipt(core),weights=weight_pins(core),
                        source_memory_sha=memory_pin(core),membrane_sha=data_sha256(capture_membrane(core)))
        run(seed,a.assets,path,b_hippocampus_only=True,b_source=b_facts(),b_held=b_held(),source_stage_probe=stage_probe,
             local_protocol=partial(protocol,archive_base=path,pre=pre))
        d=json.loads(path.read_text());print(seed,d["status"],{k:(v["status"],v.get("A",{}).get("completed_correct"),v.get("training_traces",{}).get("rows")) for k,v in d.get("recovery_arms",{}).items()},flush=True)
if __name__=="__main__":main()
