#!/usr/bin/env python3
"""Verify Orange-04 transaction and controlled physical ablation receipts."""
import argparse,json
from pathlib import Path
import math
import torch
from ziwago.organism.trainer_handoff import data_sha256

def need(ok,msg):
    if not ok:raise ValueError(msg)
def verify(path):
    d=json.loads(path.read_text());need(d["status"]=="complete"and d["anchor_restored"]and not d["release_permitted"]and d["mismatched_source_refused"],"qualification incomplete")
    traces=[];spike=dend=ticks=0
    for i,rec in enumerate(d["teacher"]):
        w=rec["panel"]["writes"][0];wave=rec["native_wave"]
        need(rec["status"]=="committed"and w["row"]==i and w["trace_status"]=="unique"and w["actual_bpe_source"]==d["inventory"][i]["source_ids"],"teacher address")
        need(w["trace"]==d["inventory"][i]["response_ids"]+[50256] and rec["source_before"]==rec["source_after"],"actual trace")
        need(wave["spiking"]==wave["dendritic"]==len(w["trace"]),"physical credit count")
        need(all(c["mesh_event_available"]and c["loss_status"]=="scored" for c in wave["credit"][0]["token_credit_receipts"]),"not actual native credit")
        spike+=wave["spiking"];dend+=wave["dendritic"];ticks+=rec["after"]["ticks"]-rec["before"]["ticks"];traces.append(w["trace"])
    faults=[]
    for f in d["faults"]:
        need(f["status"]=="rolled_back"and f["reason"]=="InjectedFailure"and f["exact_owner_rollback"]and f["before"]==f["after"]and f["source_before"]==f["source_after"],"transaction rollback")
        need(f["altered"]["bank"]!=f["before"]["bank"],"no actual bank write")
        need((f["altered"]["trace"]==f["before"]["trace"])==(f["fault"]=="before_trace"),"actual trace boundary mismatch")
        faults.append(dict(phase=f["fault"],ticks_rewound=f["altered"]["ticks"]-f["after"]["ticks"]))
    effects=[];read_ticks=0
    for r in d["causal"]:
        a,b,c=(r["arms"][k]for k in ("native_trace","ca3_ablated","native_repeat"))
        need(all(r["exact_repeated"])and a["feature_sha"]==c["feature_sha"]and a["input_sha"]==c["input_sha"]and a["score_sha"]==c["score_sha"],"unmatched replay")
        for arm in (a,b,c):
            need(data_sha256(torch.tensor(arm["feature"],dtype=torch.float32))==arm["feature_sha"],"actual feature archive")
            m=arm["mesh"][0];need(m["frame_ticks"]==list(range(m["before"]+1,m["after"]+1))and m["vocab_count"]==50257,"physical read event receipt");read_ticks+=arm["physical_ticks"]
        need(a["mesh"][0]["ca3_row"]==r["row"] and a["reads"][0]["ctx"]["trace"]==traces[r["row"]],"trace provenance")
        need(b["mesh"][0]["ca3_trace_status"]=="ablated"and not b["mesh"][0]["ca3_cue_available"],"CA3 ablation not actual")
        need(abs(float((torch.tensor(a["feature"],dtype=torch.float64)-torch.tensor(b["feature"],dtype=torch.float64)).norm())-r["distances"]["feature_l2"])<1e-8,"feature comparison")
        effects.append(dict(row=r["row"],pos=r["position"],**r["distances"],all_eventful=a["eventful"]and b["eventful"]and c["eventful"],winner_changed=a["highest"]!=b["highest"]))
    return dict(seed=d["seed"],training_ticks=ticks,spiking=spike,dendritic=dend,faults=faults,physical_read_ticks=read_ticks,comparisons=effects)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("paths",type=Path,nargs="+");a=p.parse_args()
    print(json.dumps([verify(p) for p in a.paths],indent=2))
