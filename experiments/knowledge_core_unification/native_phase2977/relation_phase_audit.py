#!/usr/bin/env python3
"""Independent raw receipt audit for fixed short seed2977 relation phase pilot."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import relation_audit as ra

RA_SHA="3934d3daef663db8d09c0b8934f62f30705774ad439a8d21d70295643903a54c"
def req(v,m):
    if not v:raise RuntimeError(m)
def audit(path):
    req(hashlib.sha256(Path(ra.__file__).read_bytes()).hexdigest()==RA_SHA,"exact independent legacy receipt primitives")
    h=hashlib.sha256();by=Counter();rows={};panels={}
    for line in Path(path).open("rb"):
        h.update(line);x=json.loads(line);stage=x["stage"];by[stage]+=1
        if stage=="panel":
            k=(x["tag"],x["key"]);req(k not in panels,"duplicate panel");panels[k]=x
        else:rows.setdefault(stage,[]).append(x)
    req(len(rows.get("start",[]))==len(rows.get("terminal",[]))==1,"one actual start/terminal")
    start=rows["start"][0];terminal=rows["terminal"][0]
    if terminal["status"]!="COMPLETE":return dict(status="NOT_COMPLETE",raw_sha=h.hexdigest(),terminal=terminal,stages=by)
    req(start["seed"]==terminal["seed"]==2977 and start["arm"]==terminal["arm"]and terminal["train_ticks"]==120 and terminal["lesson_count"]==12 and not terminal["release_permitted"]and not terminal["B_started"],"fixed seed/arm/native dose")
    case={r["key"]:r for r in start["cases"]};sched=start["schedule"];held=start["held"];neg=start["negative"]
    req(len(case)==54 and len(sched)==3 and all(len(w)==4 for w in sched)and len(held)==4 and len(neg)==6,"frozen source panel")
    train=[k for w in sched for k in w];req(len(set(train))==8 and not (set(train)&set(held+neg)),"no held source training")
    for k in set(train)|set(held):
        c=case[k];req(c["response"] not in c["prompt"]and len(c["response_ids"])==1 and not set(c["response_ids"])&set(c["prompt_ids"]),"answer absent in source/BPE")
    ia=rows["initial_anchor"][0];req(hashlib.sha256(json.dumps(ia["body"],sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()==ia["sha256"]and ia["body"]["owner"]==start["owner"],"exact initial-only anchor")
    for k in held:
        a,b=panels["stock-initial",k],panels["stock-repeat",k]
        req(a["owner_after"]==b["owner_after"]==start["owner"]and all(a[f]==b[f]for f in("actual","ranks","receipts","events","owner_after"))and a["exact"]is False and a["ranks"][0]["eventful"],"pristine genuine eventful wrong")
    tr=rows["training"];req(len(tr)==3 and [r["lessons"]for r in tr]==sched and [r["physical_ticks"]for r in tr]==[40]*3 and [r["end_tick"]for r in tr]==[40,80,120]and all(r["expected_positions"]==8 and r["scored"]+r["eventless"]==8 for r in tr),"actual native teacher inventory")
    w=rows["writer"];req(len(w)==24 and sum(x["receipt"]["scored"]for x in w)==terminal["train_scored"]and 24-terminal["train_scored"]==terminal["train_eventless"],"native writer counts")
    for i,x in enumerate(w):
        r=x["receipt"];k=train[i//2];target=(case[k]["response_ids"]+[50256])[i%2]
        req(x["lesson_id"].endswith("-"+k)and r["position"]==i%2 and r["target"]==target,"actual teacher target/prefix inventory")
        if not r["scored"]:req(r["matrix_before"]==r["matrix_after"]and r["w_before"]==r["w_after"],"eventless writer changed")
    scoped=start["arm"]!="stock"
    if scoped:
        cw=rows["relation_ca3_write"];ct=rows["relation_native_trace"];nw=rows["ca3_write"]
        req(len(cw)==len(ct)==len(nw)==12 and [x["source"]for x in cw]==train and [x["source"]for x in ct]==train,"actual source/trace writer joins")
        for a,b,n in zip(cw,ct,nw,strict=True):
            c=case[a["source"]]
            req(a["row"]==b["row"]==n["selected"]and a["source"]==b["source"]==n["key"]and a["input_stimulus_ids"]==n["stimulus_ids"]and a["training_response_content_ids"]==n["response_content_ids"]==c["response_ids"]and b["actual_training_target_ids"]==c["response_ids"]+[50256]and a["q_sha"]==ra.typed(n["q"],64)and b["fact_status"]=="QUALIFIED","actual native writer/trace and teacher-only IDs")
            req(not set(c["response_ids"])&set(a["source_ids"]),"source versus target separation")
        for a,b in zip(cw,cw[1:]):req(a["bank_after"]==b["bank_before"]and a["side_after"]==b["side_before"],"actual bank chain")
        mt=rows["relation_token_transport"];ot=rows["relation_token_result"];ap=rows["relation_apical"]
        req(len(mt)==len(ot)==len(ap)==24,"actual training source-only physical token receipts")
        for i,(m,o,p,x)in enumerate(zip(mt,ot,ap,w,strict=True)):
            v=ra.check_mix(m,o);r=x["receipt"];k=train[i//2];pos=i%2
            req(m["source"]==k and m["pos"]==p["pos"]==pos and m["prefix"]==(case[k]["response_ids"]+[50256])[:pos]and p["trace_status"]!="unique"and o["physical_frame_ticks"]==r["ticks"],"actual training source-only phase")
            req(m["phase_transport"]==("onset"if start["arm"]=="context_onset"else"all"),"actual prescribed phase policy")
            if start["arm"]=="context_onset"and pos>0:req(not m["applied"]and m["native_mesh"]==m["transported_mesh"],"actual continuation release")
            req(not p["onset_target_injected"],"no onset target")
        req(terminal["final_owner"]["fact_counts"]["events"]==12 and terminal["final_owner"]["fact_counts"]["facts"]==4,"actual captured facts")
    else:req(not rows.get("relation_ca3_write")and not rows.get("relation_token_result"),"no scoped stock route")
    req(len(rows["wave_anchor"])==3 and rows["wave_anchor"][-1]["owner"]==terminal["final_owner"]["owner"],"actual post anchor")
    post=terminal["final_owner"]
    for r in rows["rewind"]:
        req(all(r[k]==v for k,v in post.items()),"same complete post owner, clock, scoped state")
    expected={"stock-initial":4,"stock-repeat":4}
    if not scoped:expected.update({"post-stock":8,"negative-stock":6})
    else:expected.update({"post-context-all":8,"post-context-onset":8,"post-fact-all":4,"post-fact-continuation":4,"post-phase-fact-continuation":4,"negative-phase-fact":6})
    req(Counter(k[0]for k in panels)==expected,"fixed complete actual panel inventory")
    summaries={};raw_vectors=0;read_ticks=0
    for (tag,k),r in panels.items():
        rr,rc=r["ranks"],r["receipts"]
        req(len(rr)==len(rc)>0 and len(rr)<=2,"actual free decision inventory")
        phy=ra.stages(r["events"],"physical")
        req(phy and len(phy)==r["actual"]["physical_ticks"]and [x["tick"]for x in phy]==list(range(phy[0]["before"]+1,phy[-1]["tick"]+1)),"actual physical clock")
        read_ticks+=len(phy)
        outputs=r["actual"]["decision_ids"]
        for rank,receipt in zip(rr,rc,strict=True):
            v=ra.score(rank);raw_vectors+=1
            req(rank["position"]==receipt["position"]and rank["prefix"]==receipt["prefix"]and rank["eventful"]==receipt["eventful"],"actual rank/decision")
            if rank["eventful"]:
                req(rank["winner"]==receipt["argmax"]==max(range(50257),key=v.__getitem__),"full-vocab actual argmax")
                if rank["target"]is not None:req(rank["rank"]==1+sum(x>v[rank["target"]]for x in v),"actual full rank")
        if tag.startswith("stock-"):req(r["owner_after"]==start["owner"],"stock baseline restoration")
        else:req(r["owner_after"]==post["owner"],"actual post read restoration")
        if r["scoped"]:
            mts=ra.stages(r["scoped"],"relation_token_transport");ots=ra.stages(r["scoped"],"relation_token_result");aps=ra.stages(r["scoped"],"relation_apical")
            dec=ra.stages(r["events"],"decoder_component")
            req(len(mts)==len(ots)==len(aps)==len(dec)==len(rr),"actual free phase receipt inventory")
            for m,o,p,rank,component in zip(mts,ots,aps,rr,dec,strict=True):
                ra.check_mix(m,o)
                req(o["score_f32_sha256"]==rank["score_f32_sha256"]and o["actual_presented"]==component["presented"]and m["prefix"]==p["prefix"]==rank["prefix"]and m["pos"]==p["pos"]==rank["position"],"actual free full score/prefix/input join")
                req(not p["onset_target_injected"],"no actual onset answer injection")
                if m["phase_transport"]=="onset"and m["pos"]>0:req(not m["applied"],"native post-onset input release")
                if r["mode"]!="fact"or(p["phase_fact"]=="continuation"and p["pos"]==0)or k in neg:req(p["trace_status"]!="unique","actual fact withholding")
        want=r["expected"]
        if want:
            eq=(outputs==want and r["actual"]["learned_eos"]and r["actual"]["eventless_decisions"]==0 and r["actual"]["observed_output"].strip()==case[k]["response"])
            req(r["exact"]==eq,"exact learned literal + real EOS scoring")
            if tag.startswith("post-"):
                summaries.setdefault(tag,{})[k]=eq
    for name,g in terminal["summaries"].items():
        tag="post-"+name.replace("_","-")
        req(tag in summaries,"terminal read mode")
        comp=summaries[tag];req(g["held_exact"]==sum(comp[k]for k in held if k in comp)and g["held_both_context_pairs"]==sum(bool(comp.get(held[i])and comp.get(held[i+1]))for i in(0,2)),"terminal held and context pair counts")
    return dict(status="COMPLETE_AUDITED",raw_sha=h.hexdigest(),arm=start["arm"],initial_anchor=ia["sha256"],train_ticks=120,read_ticks=read_ticks,full_free_vectors=raw_vectors,stages=by,terminal=terminal)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);a=p.parse_args();print(json.dumps(audit(a.raw),sort_keys=True,allow_nan=False))
