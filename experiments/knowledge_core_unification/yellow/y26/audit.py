"""Independent actual native hippocampal-to-Q8 lineage and geometry audit."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def load(rel,name):
    p=Path(__file__).resolve().parents[1]/rel;s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
q=load("y24/audit.py","y26_independent_q8");b=q.base
req,st,arr,sha=b.req,b.st,b.arr,b.sha

def audit(path):
    digest=hashlib.sha256();records=[]
    with open(path,"rb")as f:
        for l in f:digest.update(l);records.append(json.loads(l))
    start,t=records[0],records[-1];req(start["stage"]=="start"and t["stage"]=="terminal"and t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3407,3433),"prospective complete owner")
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    req(len(cases)==len(decl)==36 and len(start["fact_declaration"])==36,"two-context actual source inventory")
    # Independent witness proof reconstructed from raw literal spans.
    slots={}
    for f in start["fact_declaration"]:
        raw=f["raw"].encode()
        for k in ("giver","receiver","context"):
            s=f[k];req(raw[s["start"]:s["end"]].decode()==s["literal"],"exact independent literal span")
        key=(f["context"]["literal"],f["giver"]["literal"])
        slots.setdefault(key,[]).append((f["receiver"]["literal"],f["group"],f["source_id"],sha(raw)))
    req(len(slots)==18 and all(len(v)==2 and v[0][0]==v[1][0]and all(v[0][i]!=v[1][i]for i in (1,2,3))for v in slots.values()),"two distinct actual fact proofs")
    for d in decl.values():
        raw=d["prompt"].encode();req(sha(raw)==d["raw_sha256"],"actual raw query")
        for k in ("cue","context"):
            s=d[k];req(raw[s["start"]:s["end"]].decode()==s["literal"],"query spans")
        c=cases[d["source_id"]];req(c["response"]==slots[d["context"]["literal"],d["cue"]["literal"]][0][0]and c["response"].encode()not in raw,"literal proof independent teacher")
    wr=st(records,"relation_ca3_write");tr=st(records,"relation_native_trace");cr=st(records,"native_pair_credit");nw=st(records,"ca3_write")
    req(len(wr)==len(tr)==len(cr)==len(nw)==18 and len(st(records,"training"))==1,"native training lineage")
    bank=st(records,"acquired_bank")[0];A=arr(bank["attractors"]);trace=arr(bank["trace"]);lengths=arr(bank["lengths"])
    req(A.shape==(18,64)and trace.shape[0]==len(lengths)==18 and np.all(lengths==2),"actual acquired native row/trace arrays")
    req(bank["physical_clock"]==t["train_ticks"]==180 and t["rows"]==t["captures"]["events"]==t["native_episodes"]==18 and bank["owner"]==t["native_owner"]and bank["trace_digest"]==t["trace_digest"]and bank["sidecar"]==t["sidecar"],"actual restored inspected owner")
    by={}
    for w,n,trc,c in zip(wr,nw,tr,cr):
        sid=w["source"];row=w["row"];d=decl[sid]
        req(sid==n["key"]==trc["source"]==c["lesson_id"].split("-",2)[2] and row==n["selected"]==trc["row"] and w["key"]==q.key(d,"q8")and w["stable_key"]==d["address"],"actual Q8 row and native credit join")
        target=cases[sid]["response_ids"]+[50256]
        req(trc["actual_training_target_ids"]==target and trace[row,:2].tolist()==target and c["actual"][-1]["prefix_ids"]+[c["actual"][-1]["target_token_id"]]==target and trc["fact_status"]=="QUALIFIED","original native trace and actual credit")
        req(w["q_sha"]==b.typed(n["q"],64),"typed native write")
        by[sid]=(row,target,c["actual"][-1],":".join(str(v)for v in (*w["source_ids"],-1,*target)),trc["event_id"])
    payloads=st(records,"payload");req(len(payloads)==t["native_episodes"] and len({r["episode_index"]for r in payloads})==18,"actual unique stored payloads")
    matching=exact=0;cos=[];gaps=[]
    for r in payloads:
        req(r["status"]=="pinned_actual_payload"and r["qualification"]=="qualified_current_source","qualified actual native payload")
        row,target,receipt,key,event=by[r["source"]]
        req(r["row"]==row and r["actual_target"]==target and r["credit"]==receipt and r["episode_key"]==key and r["event_id"]==event,"independent actual payload-to-trace join")
        v=arr(r["query"]);w=arr(r["row_vector"]);req(w.tobytes()==A[row].tobytes() and data_sha256(torch.from_numpy(v.copy()))==r["query_sha"]and data_sha256(torch.from_numpy(w.copy()))==r["row_sha"],"actual stored payload and row bytes")
        sims=A.astype(np.float64)@(v.astype(np.float64)/np.linalg.norm(v.astype(np.float64)));i=int(sims.argmax());resolved=i if sims[i]>=bank["min_resonance"]else None
        req(resolved==r["native_resolved"] and abs(float(sims[i])-r["native_resonance"])<=2e-6 and r["same_row"]==(resolved==row),"independent raw native resolver")
        eq=v.tobytes()==w.tobytes();req(eq==r["query_row_exact"],"exact geometry comparison")
        matching+=resolved==row;exact+=eq;cos.append(float(sims[row]));gaps.append(float(sims[row]-np.delete(sims,row).max()))
    rev=st(records,"revocation");req(len(rev)==2 and rev[0]["kind"]=="stored_context"and rev[0]["status"]=="stale_event_row"and rev[0]["sibling_status"]=="qualified_current_source"and rev[1]["kind"]=="independent_fact"and rev[1]["status"]=="fact_INSUFFICIENT","current source revoke isolated")
    neg=st(records,"negative_control")
    if neg:req(len(neg)==1 and neg[0]==dict(stage="negative_control",clone="unissued_payload",repin="sealed_acquisition",nested_mutation="changed_actual_payload",restored="qualified_current_source"),"actual recorded hardened control")
    return dict(hardened_control=bool(neg),status="INDEPENDENT_Y26_PROVENANCE_PASS",seed=t["seed"],actual_payloads=len(payloads),same_row=matching,exact_query_row=exact,min_cosine=min(cos),min_resolver_margin=min(gaps),actual_training_ticks=180,typed_arrays=sum(b.check_nested(r)for r in records),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
