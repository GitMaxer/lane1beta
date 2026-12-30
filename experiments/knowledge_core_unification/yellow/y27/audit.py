"""Audit actual source sensory stream, sampled physiology and SWR callbacks."""
import argparse,hashlib,importlib.util,json,math
from collections import Counter
from pathlib import Path
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
import torch
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y27_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr

def audit(path):
    digest=hashlib.sha256();rows=[]
    with open(path,"rb")as f:
        for l in f:digest.update(l);rows.append(json.loads(l))
    start,t=rows[0],rows[-1];req(start["stage"]=="start"and t["stage"]=="terminal"and t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3461,3491),"complete default physiology seed")
    budget=start["physical_budget"];req(budget==t["physical_ticks"]in (4096,12288)and t["clock"]==180+budget and not t["natural_sleep_requested"]and not t["apical_write_permitted"],"actual fixed physical budget and no request")
    wr,tr,credit=st(rows,"relation_ca3_write"),st(rows,"relation_native_trace"),st(rows,"native_pair_credit")
    req(len(wr)==len(tr)==len(credit)==18 and t["train_ticks"]==180 and t["rows_before"]==18,"actual Q8 acquisition")
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    by={}
    for w,r,c in zip(wr,tr,credit):
        sid=w["source"];req(sid==r["source"]==c["lesson_id"].split("-",2)[2]and w["row"]==r["row"]and w["key"]==q.key(decl[sid],"q8")and r["actual_training_target_ids"]==cases[sid]["response_ids"]+[50256],"native source/pair/trace")
        by[sid]=(w["row"],r["actual_training_target_ids"],c["actual"][-1],r["event_id"])
    payloads=st(rows,"payload");req(len(payloads)==18,"actual stored replay candidates")
    for p in payloads:
        row,target,cr,ev=by[p["source"]];req(p["row"]==row and p["status"]=="pinned_actual_payload"and p["actual_target"]==target and p["credit"]==cr and p["event_id"]==ev,"actual original acquired payload")
        v=arr(p["query"]);w=arr(p["row_vector"]);req(v.shape==w.shape==(64,)and data_sha256(torch.from_numpy(v.copy()))==p["query_sha"]and data_sha256(torch.from_numpy(w.copy()))==p["row_sha"],"actual row geometry bytes")
    stream=st(rows,"sensory_stream")[0];req(stream["cadence"]==5 and len(stream["sources"])==18 and [r["source"]for r in stream["sources"]]==[w["source"]for w in wr],"actual training-source sensory stream")
    for r in stream["sources"]:req(arr(r["vector"]).shape==(64,)and r["source"]in by,"native source only vector")
    ps=st(rows,"physiology");req(ps[0]["elapsed"]==0 and ps[-1]["elapsed"]==budget and ps[-1]["tick"]==t["clock"] and ps[-1]["phase"]==t["phase"],"physical sample endpoint")
    req(all(r["tick"]==180+r["elapsed"] for r in ps) and all(a["elapsed"]<z["elapsed"]for a,z in zip(ps,ps[1:])) and set(range(0,budget+1,128))<=set(r["elapsed"]for r in ps),"actual sampled contiguous clock coverage")
    for r in ps:
        req(0<=r["process_s"]<=1 and all(0<=v<=1 for v in r["zone_ado"]+r["zone_atp"])and all(math.isfinite(v)and v>=0 for v in r["effective_load"]),"finite physical state")
    transitions=st(rows,"phase_transition");req(transitions==t["phase_transitions"],"actual phase receipts")
    phase=ps[0]["phase"]
    for r in transitions:
        req(r["old"]==phase and r["tick"]==180+r["elapsed"] and (r["old"],r["new"])in (("awake","nrem"),("nrem","rem"),("rem","awake")),"actual physiology transition order");phase=r["new"]
    req(phase==t["phase"],"physical terminal phase")
    callbacks=st(rows,"actual_swr_callback");req(len(callbacks)==t["actual_swr_callbacks"] and Counter(r["status"]for r in callbacks)==t["callback_counts"],"actual callback receipts")
    for r in callbacks:
        req(r["phase"]=="nrem" and 180<r["tick"]<=t["clock"]and not r["apical_write_permitted"],"actual admitted NREM observation only")
        if r["status"]=="qualified_current_source":req(r["source"]in by and r["row"]==by[r["source"]][0] and r["trace_payload"]==by[r["source"]][1],"native current event row")
    req(t["max_process_s"]>=max(r["process_s"]for r in ps) and t["max_zone_ado"]>=max(max(r["zone_ado"])for r in ps),"runtime max dominates actual samples")
    if "phase_ticks"in t:req(sum(t["phase_ticks"].values())==budget,"actual per-tick phase count")
    return dict(status="INDEPENDENT_Y27_GATE_AUDIT_PASS",seed=t["seed"],budget=budget,training_ticks=180,actual_callbacks=len(callbacks),transitions=len(transitions),final_phase=t["phase"],max_process_s=t["max_process_s"],max_zone_ado=t["max_zone_ado"],sampled_max_process_s=max(r["process_s"]for r in ps),sampled_max_zone_ado=max(max(r["zone_ado"])for r in ps),final_process_s=ps[-1]["process_s"],final_zone_ado=ps[-1]["zone_ado"],min_final_atp=min(ps[-1]["zone_atp"]),final_ach=ps[-1]["ach"],row_bank_exact=stream["row_digest"]==t["row_digest_after"],trace_exact=stream["trace_digest"]==t["trace_digest_after"],rows_after=t["rows_after"],mean_effective_load=t.get("mean_effective_load"),last1024_effective_load=t.get("last1024_effective_load"),typed_arrays=sum(b.check_nested(r)for r in rows),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
