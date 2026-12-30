"""Independent native paired-route audit. Does not import candidate qualifier."""
import argparse,hashlib,importlib.util,json
from collections import Counter
from pathlib import Path
from ziwago.organism.trainer_handoff import data_sha256
from relation_audit import check_mix,typed

def load(relative,name):
    p=Path(__file__).resolve().parents[1]/relative
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
b=load("y08/audit.py","y25_raw_helpers")
q8=load("y24/audit.py","y25_independent_geometry")
req,st,score,check_nested=b.req,b.st,b.score,b.check_nested
FIELDS=("actual","ranks","receipts","events","scoped","owner_after","sidecar_after","clone_sha","exact")

def audit(path):
    digest=hashlib.sha256();rows=[]
    with open(path,"rb")as f:
        for line in f:digest.update(line);rows.append(json.loads(line))
    start,terminal=rows[0],rows[-1]
    req(start["stage"]=="start" and terminal["stage"]=="terminal"and terminal["status"]=="COMPLETE","complete native raw endpoints")
    seed=start["seed"];req(seed in (3371,3389) and terminal["seed"]==seed,"prospective seeds")
    q8.source_audit(start)
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    req(len(cases)==len(decl)==149 and terminal["train_ticks"]==720 and terminal["rows"]==terminal["captures"]["events"]==72 and not terminal["release_permitted"],"actual complete event rows")
    for k,c in cases.items():
        if c["response"] is not None:req(c["response"].encode()not in c["prompt"].encode() and not set(c["response_ids"])&set(c["prompt_ids"]),"teacher absent from input")
    train=st(rows,"training");anchors=st(rows,"wave_anchor");req(len(train)==len(anchors)==4,"four waves")
    schedule=[]
    for i,(r,a)in enumerate(zip(train,anchors),1):
        expected=q8.schedule(cases,decl,(i-1)*3+1);schedule.extend(expected)
        req(r["lessons"]==expected and r["wave"]==a["wave"]==i and r["native"]["hippocampal"]==18,"prospective native source and hippocampal acquisition")
        req(r["physical_ticks"]==180 and r["start_tick"]==180*(i-1)and r["end_tick"]==a["clock"]==180*i and r["expected_positions"]==36 and a["fact_counts"]["events"]==18*i,"equal native lesson budget")
    tr=st(rows,"relation_native_trace");wr=st(rows,"relation_ca3_write");nw=st(rows,"ca3_write")
    req(len(tr)==len(wr)==len(nw)==72 and [w["source"]for w in wr]==schedule,"actual native writes and traces")
    req(all(a["bank_after"]==b["bank_before"]and a["side_after"]==b["side_before"]for a,b in zip(wr,wr[1:])),"exact native bank mutation chain")
    captured={};row_ids=set()
    for t,w,n in zip(tr,wr,nw):
        k=w["source"];c=cases[k];d=decl[k]
        req(k==t["source"]==n["key"]and w["row"]==t["row"]==n["selected"]and w["key"]==q8.key(d,"q8")and w["stable_key"]==d["address"] and w["context"]==d["context"]["literal"],"current scoped Q8 row")
        req(typed(n["q"],64)==w["q_sha"]and w["input_stimulus_ids"]==n["stimulus_ids"]and w["training_response_content_ids"]==n["response_content_ids"]==c["response_ids"]and t["actual_training_target_ids"]==c["response_ids"]+[50256],"native trace lineage")
        req(t["fact_status"]=="QUALIFIED" and t["postwrite_source_score"]>=.25 and not t["bank_counts"]["quarantined"] and w["admission"]=="APPEND","actual distinct qualified trace")
        key=(tuple(w["key"]),w["context"],w["operation"]);req(key not in captured and w["row"]not in row_ids,"distinct contextual rows")
        captured[key]=(w["row"],t["actual_training_target_ids"]);row_ids.add(w["row"])
    anchor=anchors[-1];req(anchor["owner"]==terminal["final_owner"]and anchor["bank"]==wr[-1]["bank_after"]and anchor["fact_counts"]==terminal["captures"],"actual trained owner")
    tt=st(rows,"relation_token_transport");oo=st(rows,"relation_token_result");ww=st(rows,"writer");req(len(tt)==len(oo)==len(ww)==144,"actual native teacher inventory")
    for t,o,w in zip(tt,oo,ww):
        check_mix(t,o);req(t["mode"]=="context"and o["physical_frame_ticks"]==w["receipt"]["ticks"]and t["pos"]==w["receipt"]["position"],"original teacher clock join")
    held=[k for k,c in cases.items()if c["split"]=="held_wrapper"];neg=[k for k,c in cases.items()if c["split"]=="negative"]
    tags={f"held-{i+1}":held[i*18:(i+1)*18]for i in range(4)}
    tags.update({"negative":neg,"query-revoked":["held-6-0-giver","held-0-0-giver"],"stored-revoked":["held-7-1-giver","held-1-1-giver"],"fact-revoked":["held-1-2-giver","held-0-2-giver"]})
    panels={(r["tag"],r["key"]):r for r in st(rows,"panel")}
    expected={(tag+"-"+m,k)for tag,keys in tags.items()for k in keys for m in ("stock","adaptive")}
    req(set(panels)==expected and len(panels)==len(st(rows,"panel"))==166,"83 paired native cases")
    parity={r["tag"]:r for r in st(rows,"parity")};req(set(parity)==set(tags),"eight paired reports")
    for tag,keys in tags.items():
        a=parity[tag];req(a["keys"]==keys and a["comparisons"]==len(keys)*len(FIELDS)and not a["mismatches"],"exact reported comparison inventory")
        for k in keys:
            x,y=panels[tag+"-stock",k],panels[tag+"-adaptive",k]
            req(all(x[f]==y[f]for f in FIELDS),"exact full native receipt parity")
    count=Counter();held_exact=0
    denied={"negative":set(neg),"query-revoked":{"held-6-0-giver"},"stored-revoked":{"held-7-1-giver"},"fact-revoked":{"held-1-2-giver"}}
    for (tagarm,k),r in panels.items():
        tag,arm=tagarm.rsplit("-",1);actual=r["actual"]
        req(r["owner_after"]==anchor["owner"]and r["sidecar_after"]==anchor["sidecar"],"exact owner/sidecar restoration")
        phys=st(r["events"],"physical");req(len(phys)==actual["physical_ticks"]and [p["tick"]for p in phys]==list(range(721,721+len(phys))),"actual physical clock")
        req(len(r["ranks"])==len(r["receipts"])==actual["decision_count"],"actual free positions")
        for q,rc,d in zip(r["ranks"],r["receipts"],actual["raw_decisions"]):
            v=score(q);pred=int(v.argmax());req(q["eventful"]==rc["eventful"]==d["eventful"],"native eventful")
            if q["eventful"]:req(q["winner"]==rc["argmax"]==d["argmax"]==pred,"actual native full score argmax")
        sc=r["scoped"];sel=[x for x in st(sc,"relation_selected")if x["authority"]]
        tx=st(sc,"relation_token_transport");out=st(sc,"relation_token_result");ap=st(sc,"relation_apical")
        req(len(tx)==len(out)==len(ap),"source scoped token inventory")
        for t,o,a in zip(tx,out,ap):
            check_mix(t,o);rc=r["receipts"][o["pos"]]
            req(o["physical_frame_ticks"]==rc["physical_frame_ticks"]and o["decoder_frame_ticks"]==rc["frame_ticks"]and o["window_receipts"]==rc["windows"],"actual physical/native frame join")
            if a["trace_status"]=="unique":
                d=decl[k];fact=(tuple(q8.key(d,"q8")),d["context"]["literal"],d["operation"]);req(fact in captured and sel and a["row"]==sel[0]["row"]==captured[fact][0] and a["trace_sha"]==data_sha256(captured[fact][1])and a["prefix"]==captured[fact][1][:a["pos"]],"actual scoped trace lineage")
                req(k not in denied.get(tag,set()),"no stale trace authority")
                count["unique_onset"if a["pos"]==0 else"unique_continuation"]+=1
        if k in denied.get(tag,set()):
            req(not any(a["trace_status"]=="unique"for a in ap),"negative/revoked trace blocked")
            if tag!="fact-revoked":req(not sel,"negative/revoked row blocked")
        else:req(sel and any(a["trace_status"]=="unique"and a["pos"]==0 for a in ap),"actual scoped row and trace")
        if tag.startswith("held-")and arm=="stock":held_exact+=bool(r["exact"])
    # Independent Q8 matrix application on each actual writer/read cleanup.
    geom=0
    for r in rows:
        seq=[r]if r["stage"]=="relation_cleanup"else st(r["scoped"],"relation_cleanup")if r["stage"]=="panel"else []
        for e in seq:
            f=e["event_leaf"]
            if not e["source_proposal"]:continue
            d=decl[e["source"]];a=q8.base.arr(f["anchor"]);q=q8.base.arr(f["geometry"])
            req(q.tobytes()==q8.action(a,q8.CONTEXTS.index(d["context"]["literal"])).tobytes(),"independent actual Q8 signed permutation");geom+=1
    return dict(status="INDEPENDENT_Y25_NATIVE_PARITY_PASS",seed=seed,raw_sha256=digest.hexdigest(),raw_bytes=Path(path).stat().st_size,typed_arrays=sum(check_nested(r)for r in rows),score_vectors=144+sum(len(r["ranks"])for r in panels.values()),train_ticks=720,eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels.values()),captured_events=72,matched_cases=83,actual_receipt_field_comparisons=83*len(FIELDS),held_exact=held_exact,geometry_checks=geom,counts=dict(count),paired_wall_seconds={k:{m:v[m+"_seconds"]for m in ("stock","adaptive")}for k,v in parity.items()},index_probes=terminal["index_probes"],index_examined=terminal["index_examined"],index_rebuilds=terminal["index_rebuilds"],execution_permitted=False,release_permitted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();result=audit(a.raw)
    with a.out.open("x")as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()
