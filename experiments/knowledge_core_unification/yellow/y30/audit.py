"""Independent repeated acquisition lineage and direct current W risk audit."""
import argparse,hashlib,importlib.util,json,math
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y30_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr

def auc(values,errors):
    bad=[x for x,e in zip(values,errors)if e];good=[x for x,e in zip(values,errors)if not e]
    if not bad or not good:return None
    return sum(1 if a>b else .5 if a==b else 0 for a in bad for b in good)/(len(bad)*len(good))

def audit(path):
    digest=hashlib.sha256();rows=[]
    with open(path,"rb")as f:
        for l in f:digest.update(l);rows.append(json.loads(l))
    start,t=rows[0],rows[-1];req(start["stage"]=="start"and t["stage"]=="terminal"and t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3557,3581),"complete repeated native seed")
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    req(len(cases)==len(decl)==72 and len(start["fact_declaration"])==72 and t["train_ticks"]==1080 and t["rows"]==36 and t["captures"]["events"]==108,"actual four-context acquisition")
    wr,tr,credit=st(rows,"relation_ca3_write"),st(rows,"relation_native_trace"),st(rows,"native_pair_credit")
    req(len(wr)==len(tr)==len(credit)==108 and len(st(rows,"wave_anchor"))==6 and len(st(rows,"training"))==6,"actual repeated capture inventory")
    by={};events=set();source_rows={}
    for i,(w,r,c)in enumerate(zip(wr,tr,credit)):
        sid=w["source"];wave=i//18+1;index=i%18
        req(w["index"]==r["index"]==index and sid==r["source"]and c["wave"]==wave and c["lesson_id"]==f"wave{wave}-{index}-{sid}" and w["row"]==r["row"]and w["key"]==q.key(decl[sid],"q8")and w["stable_key"]==decl[sid]["address"],"actual repeated source/capture/pair order")
        target=cases[sid]["response_ids"]+[50256];req(r["actual_training_target_ids"]==target and w["training_response_content_ids"]+[50256]==target and r["fact_status"]=="QUALIFIED","original native trace")
        req(all(x["pair_id"]==c["pair_id"]and x["target_position"]==j and x["target_token_id"]==target[j]and x["prefix_ids"]==target[:j]for j,x in enumerate(c["actual"])),"exact actual pair receipt")
        req(c["pair_id"]not in by and r["event_id"]not in events,"unique actual capture/pair identities")
        if sid in source_rows:req(source_rows[sid]==w["row"]and w["admission"]=="MERGE","same contextual source native row reuse")
        else:req(w["row"]not in source_rows.values()and w["admission"]=="APPEND","new unique contextual row");source_rows[sid]=w["row"]
        events.add(r["event_id"]);by[c["pair_id"]]=dict(source=sid,pair_id=c["pair_id"],native_key=":".join(str(v)for v in (*w["source_ids"],-1,*target)),event_id=r["event_id"],row=w["row"],target=target,credit_json=json.dumps(c["actual"][-1],sort_keys=True,separators=(",",":"),allow_nan=False))
    req(len(source_rows)==36,"36 exact distinct source rows")
    archived=[a for r in st(rows,"wave_anchor")for a in r["acquisitions"]];req(len(archived)==108 and all(a==by[a["pair_id"]]for a in archived),"independent exact repeated ledger")
    payloads=st(rows,"payload");req(len(payloads)==t["native_episodes"] and len({r["episode_index"]for r in payloads})==len(payloads),"actual current episode inventory")
    current=set();same=exact=0;qualified=0
    for p in payloads:
        if p["status"]!="pinned_actual_payload":continue
        a=by[p["credit"]["pair_id"]]
        req(p["source"]==a["source"]and p["row"]==a["row"]and p["actual_target"]==a["target"]and p["episode_key"]==a["native_key"]and p["event_id"]==a["event_id"]and json.dumps(p["credit"],sort_keys=True,separators=(",",":"),allow_nan=False)==a["credit_json"],"actual exact repeated payload join")
        v=arr(p["query"]);w=arr(p["row_vector"]);req(v.shape==w.shape==(64,)and data_sha256(torch.from_numpy(v.copy()))==p["query_sha"]and data_sha256(torch.from_numpy(w.copy()))==p["row_sha"],"actual payload and row geometry")
        req(p["query_row_exact"]==(w.tobytes()==v.tobytes())and p["same_row"]==(p["native_resolved"]==p["row"]),"actual resolver observations")
        same+=p["same_row"];exact+=p["query_row_exact"]
        if p["qualification"]=="qualified_current_source":current.add(p["source"]);qualified+=1
    riskrec=st(rows,"training_risk");req(len(riskrec)==1,"one frozen pre-held risk calculation");riskrec=riskrec[0]
    risk=riskrec["risk"];cand=[x["token"]for x in riskrec["candidate_columns"]];M=np.stack([arr(x["weight"]).astype(np.float64)for x in riskrec["candidate_columns"]],axis=1)
    req(M.shape==(516,len(cand))and len(set(cand))==len(cand)and 50256 in cand,"actual bounded projector columns")
    last={};score_latest=None
    cpair={r["lesson_id"]:r for r in credit}
    for r in rows:
        if r["stage"]=="relation_token_result":score_latest=r
        elif r["stage"]=="margin_guard"and r["role"]=="ONSET":
            g=r;pair=cpair[g["lesson_id"]];sid=g["lesson_id"].split("-",2)[2];feature=arr(g["feature"])
            req(score_latest["source"]==sid and score_latest["pos"]==0 and score_latest["eventful"] and pair["actual"][0]["target_token_id"]==g["target"],"actual last scored local ONSET feature")
            full=b.score(score_latest);last[sid]=(feature,pair["pair_id"],g["target"],g["feature"]["sha256"],full)
        elif r["stage"]=="training_risk":break
    req(set(cand)=={x[2]for x in last.values()}|{50256},"candidate IDs only actual scored training")
    req(set(risk)==set(last)&current and riskrec["feature_bytes"]==len(last)*516*4,"actual bounded source risk inventory")
    initial={}
    for sid,r in risk.items():
        feature,pid,y,feature_sha,full=last[sid];scores=feature.astype(np.float64)@M;col=cand.index(y);margin=float(scores[col]-np.delete(scores,col).max())
        req(r["target"]==y and r["pair_id"]==pid and r["feature_sha"]==feature_sha and abs(r["margin"]-margin)<1e-10 and abs(r["risk"]-float(np.logaddexp(0.,-margin)))<1e-10,"independent direct actual current W frozen margin")
        initial[sid]=float(full[y]-max(full[j]for j in cand if j!=y))
    panels=st(rows,"panel");req(len(panels)==36 and all(r["tag"]=="held"for r in panels),"held scored only after risk")
    req(next(i for i,r in enumerate(rows)if r["stage"]=="training_risk")<next(i for i,r in enumerate(rows)if r["stage"]=="panel"),"prospective held separation")
    records=[];held_exact=0
    for r in panels:
        k=r["key"];actual=r["actual"];want=cases[k]["response_ids"]+[50256]
        val=actual["decision_ids"]==want and actual["learned_eos"]and actual["eventless_decisions"]==0 and actual["observed_output"].strip()==cases[k]["response"]
        req(val==r["exact"],"actual independent complete native speech")
        held_exact+=val
        for rk,rc,d in zip(r["ranks"],r["receipts"],actual["raw_decisions"]):
            s=b.score(rk);req(rk["eventful"]==rc["eventful"]==d["eventful"],"native event")
            if rk["eventful"]:req(int(s.argmax())==rk["winner"]==rc["argmax"]==d["argmax"],"independent full vocabulary winner")
        train=[sid for sid in source_rows if "held-"+sid.split("-",1)[1].rsplit("-",1)[0]==k]
        req(len(train)==1,"actual source held pairing")
        sid=train[0]
        if sid in risk:records.append(dict(source=sid,exact=val,risk=risk[sid]["risk"],initial_risk=-initial[sid]))
    req(held_exact==t["held_exact"],"actual held summary")
    repayloads=st(rows,"repin_payload");before={r["credit"]["pair_id"]:{k:v for k,v in r.items()if k not in ("stage","status","episode_index","qualification")}for r in payloads if r["status"]=="pinned_actual_payload"};after={r["credit"]["pair_id"]:{k:v for k,v in r.items()if k!="stage"}for r in repayloads}
    req(before==after and len(after)==len(repayloads),"independent exact native payload receipt restoration")
    rep=st(rows,"trusted_evaluation_repin");req(len(rep)==1 and rep[0]["exact_restored_payloads"]==rep[0]["prior_pinned"]==t["pinned"] and rep[0]["scope_sealed"],"actual trusted owner rebind")
    rev=st(rows,"revocation")
    if rev:
        v=rev[0];req(len(rev)==1 and v["stale"]==["stale_event_row"]*v["source_live_payloads"] and v["sibling_status"]==["qualified_current_source"]*v["sibling_live_payloads"] and v["source_capture_current"]==[False]*3 and v["sibling_capture_current"]==[True]*3,"one source revoke denies all repeated native captures")
        req(set(v["source_events"])=={a["event_id"]for a in by.values()if a["source"]==v["source"]}and set(v["sibling_events"])=={a["event_id"]for a in by.values()if a["source"]==v["sibling"]},"exact original repeated capture event IDs")
    error=[not r["exact"]for r in records];top=sorted(records,key=lambda x:-x["risk"])[:8]
    return dict(status="INDEPENDENT_Y30_NATIVE_RISK_AUDIT_PASS",seed=t["seed"],actual_captures=108,actual_stored_episodes=t["native_episodes"],pinned=t["pinned"],qualified=qualified,native_resolver_same=same,exact_payload_row=exact,current_sources=len(current),risk_count=len(risk),held_exact=held_exact,training_ticks=t["train_ticks"],held_eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels),risk_auc=auc([r["risk"]for r in records],error),last_observed_margin_auc=auc([r["initial_risk"]for r in records],error),top8_wrong=sum(not r["exact"]for r in top),risk_wrong=sum(error),risk_held_cases=len(records),repeated_revocation_checked=bool(rev),typed_arrays=sum(b.check_nested(r)for r in rows),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
