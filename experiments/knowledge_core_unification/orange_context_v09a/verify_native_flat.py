#!/usr/bin/env python3
"""Independent saved native physical/credit/source/trace receipt audit."""
import argparse,json
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256

def need(ok,msg):
    if not ok:raise ValueError(msg)
def t_hash(x):return data_sha256(torch.tensor(x,dtype=torch.float32))

def panel(p,expected=None,trace=None):
    reads=p["reads"];mesh=p["mesh"]
    need(len(reads)==len(mesh),"unbound actual cue or mesh receipt")
    ticks=0;events=0
    for r,m in zip(reads,mesh,strict=True):
        need(t_hash(r["query"])==r["query_sha"],"actual syntax query hash")
        need(r["ctx"]["pole_idx"]==m["ca3_row"] and r["ctx"]["trace_status"]==m["ca3_trace_status"],"native selected trace mismatch")
        if r.get("cue")is not None:
            need(t_hash(r["cue"])==r["cue_sha"]==m["cue_sha"] and m["ca3_cue_available"],"actual mesh source cue mismatch")
        else:need(not m["ca3_cue_available"] and m["cue_sha"]is None,"fabricated cue")
        if expected is not None:
            need(r["ctx"]["pole_idx"]==expected and r["ctx"]["trace"]==trace and m["ca3_cue_available"],"wrong selected trained row")
        need(m["frame_ticks"]==list(range(m["before"]+1,m["after"]+1)) and m["vocab_count"]==50257,
             "physical tick or vocabulary receipt mismatch")
        ticks+=m["after"]-m["before"];events+=m["eventful"]
    return ticks,events,len(mesh)

def verify(path):
    d=json.loads(path.read_text())
    need(d["status"]=="complete" and not d["release_permitted"] and d["owner_restored"] and d["vocab_count"]==50257,"incomplete native probe")
    rows=[];training_ticks=training_updates=training_dendritic=0;actual_reads=0;actual_read_ticks=0
    for i,t in enumerate(d["teacher"]):
        need(len(t["writes"])==1 and len(t["native_pair_status"])==1,"native writer/teacher count")
        w=t["writes"][0];p=t["native_pair_status"][0];inv=d["inventory"][i]
        need(w["mode"]=="APPEND" and w["row"]==i and w["query_sha"]==t_hash(w["query"]),"actual writer row/query")
        need(w["actual_bpe_source"]==inv["source_ids"] and w["trace"]==w["native_teacher_trace"]==inv["response_ids"]+[50256],"native BPE/trace sequence")
        need(w["trace_status"]=="unique" and p["episode_trace_status"]=="unique","actual trace registration")
        credits=p["token_credit_receipts"]
        need([r["target_token_id"]for r in credits]==w["trace"] and [r["target_position"]for r in credits]==list(range(len(credits))),"native target receipt")
        need(all(c["mesh_event_available"]and c["loss_status"]=="scored" for c in credits),"actual scored credit missing")
        need(t["spiking_updates"]==p["module_updates"]["spiking"]==len(credits) and t["dendritic_updates"]==p["module_updates"]["dendritic"]==len(credits),"native update counts")
        panel(t);rows.append(w["trace"]);training_ticks+=t["physical_ticks"];training_updates+=t["spiking_updates"];training_dendritic+=t["dendritic_updates"]
    f=d["fault"]
    need(f["exact_owner_restored"]and f["after"]["bank"]==f["before"]["bank"]
         and f["after"]["trace"]==f["before"]["trace"]==f["altered"]["trace"]
         and f["after"]["tick"]==f["before"]["tick"] and f["altered"]["bank"]!=f["before"]["bank"]
         and f["source_before"]==f["source_after"],"fault rollback")
    need(f["panel"]["writes"][0]["trace_status"]=="pending","fault not between bank/trace")
    fault_ticks=f["altered"]["tick"]-f["after"]["tick"]
    for i,t in zip((0,1,0),d["acquired_traversal"],strict=True):
        n,e,r=panel(t,i,rows[i]);actual_reads+=r;actual_read_ticks+=n
    free=[]
    for i in ("0","1"):
        t=d["free"][i];n,e,r=panel(t);actual_reads+=r;actual_read_ticks+=n
        outcome=t["result"];correct=outcome.get("pure_weight_generated_response","").strip()==t["expected_answer"] and outcome.get("generation_finish_reason")=="learned_eos"and e==r
        free.append(dict(expected=t["expected_answer"],actual=outcome.get("pure_weight_generated_response"),correct=correct,
                         learned_eos=outcome.get("generation_finish_reason")=="learned_eos",
                         eventful_reads=e,reads=r,physical_ticks=t["physical_ticks"],apical_rows=[m["ca3_row"]for m in t["mesh"]]))
    cache=[]
    for name,order in (("ABA",(0,1,0)),("BAB",(1,0,1))):
        records=d["traversals"][name];last=None;qs=set()
        for idx,t in zip(order,records,strict=True):
            n,e,r=panel(t,idx,rows[idx]);actual_reads+=r;actual_read_ticks+=n
            need(last is None or t["mesh"][0]["before"]==last,"unexpected within-traversal rewind")
            last=t["mesh"][-1]["after"];qs.update(m["query_sha"]for m in t["reads"])
            cache.extend(t["reads"])
        need(len(qs)==1,"actual query bytes differ across cache traversal")
    rev=d["revocation"]
    need(rev["bank_unchanged"]and rev["trace_unchanged"]and rev["unscoped_legacy_unchanged"],"source-only revocation mutated runtime bank/trace or legacy route")
    for label,idx in (("warm",0),("revoked",None),("other",1)):
        t=rev[label];n,e,r=panel(t,idx,rows[idx]if idx is not None else None);actual_reads+=r;actual_read_ticks+=n
        need(all(m["ca3_row"]==idx for m in t["mesh"]),"source revocation row")
        if idx is None:need(all(not m["ca3_cue_available"] for m in t["mesh"]),"revoked source furnished cue")
    need(rev["warm"]["reads"][0]["query_sha"]==d["legacy_q_cache"]["query_sha"],"different warm cache key")
    return dict(seed=d["seed"],training_ticks=training_ticks,spiking_updates=training_updates,dendritic_updates=training_dendritic,
                fault_rolled_back_ticks=fault_ticks,acquired_traversal=3,controlled_cache_reads=len(cache),
                source_only_revocation=True,actual_mesh_reads=actual_reads,actual_mesh_read_ticks=actual_read_ticks,
                query_control=d["controlled"],free=free,fully_restored=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("paths",type=Path,nargs="+");a=p.parse_args()
    print(json.dumps([verify(p) for p in a.paths],indent=2,ensure_ascii=False))
