"""Independent actual risk selection, equal-dose rehearsal and held output."""
import argparse,hashlib,importlib.util,json,random
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y31_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr
ARMS=("risk_old","random_old","new_dose")
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def audit(path):
    digest=hashlib.sha256();rows=[]
    with open(path,"rb")as f:
        for l in f:digest.update(l);rows.append(json.loads(l))
    start,t=rows[0],rows[-1];req(start["stage"]=="start"and t["stage"]=="terminal"and t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3607,3613),"complete matched fresh seed")
    arm=start["arm"];req(arm==t["arm"]in ARMS,"prospective matched arm")
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    req(len(cases)==len(decl)==72 and len(start["fact_declaration"])==72 and t["train_ticks"]==1200 and t["rows"]==36 and t["captures"]["events"]==120,"equal actual physical training and contextual slots")
    wr,tr,credit=st(rows,"relation_ca3_write"),st(rows,"relation_native_trace"),st(rows,"native_pair_credit")
    waves=st(rows,"training");anchors=st(rows,"wave_anchor");req(len(wr)==len(tr)==len(credit)==120 and len(waves)==len(anchors)==7,"actual repeated capture inventory")
    for i,(w,a)in enumerate(zip(waves,anchors),1):
        dose=18 if i<7 else 12;req(w["wave"]==a["wave"]==i and w["physical_ticks"]==10*dose and w["end_tick"]==a["clock"]==(180*i if i<7 else 1200)and w["expected_positions"]==2*dose,"actual fixed source clock")
        if i<7:req(w["lessons"]==q.schedule(cases,decl,i),"prospective native acquisition source order")
    by={};events=set();source_rows={}
    for i,(w,r,c)in enumerate(zip(wr,tr,credit)):
        sid=w["source"];wave=min(i//18+1,7);index=i%18 if i<108 else i-108
        req(w["index"]==r["index"]==index and sid==r["source"]and c["wave"]==wave and c["lesson_id"]==f"wave{wave}-{index}-{sid}" and w["row"]==r["row"]and w["key"]==q.key(decl[sid],"q8")and w["stable_key"]==decl[sid]["address"],"actual repeated source/capture/pair order")
        target=cases[sid]["response_ids"]+[50256];req(r["actual_training_target_ids"]==target and w["training_response_content_ids"]+[50256]==target and r["fact_status"]=="QUALIFIED","original native trace")
        req(all(x["pair_id"]==c["pair_id"]and x["target_position"]==j and x["target_token_id"]==target[j]and x["prefix_ids"]==target[:j]for j,x in enumerate(c["actual"])),"exact actual pair receipt")
        req(c["pair_id"]not in by and r["event_id"]not in events,"unique actual capture/pair identities")
        if sid in source_rows:req(source_rows[sid]==w["row"]and w["admission"]=="MERGE","same contextual source native row reuse")
        else:req(w["row"]not in source_rows.values()and w["admission"]=="APPEND","new unique contextual row");source_rows[sid]=w["row"]
        events.add(r["event_id"]);by[c["pair_id"]]=dict(source=sid,pair_id=c["pair_id"],native_key=":".join(str(v)for v in (*w["source_ids"],-1,*target)),event_id=r["event_id"],row=w["row"],target=target,credit_json=json.dumps(c["actual"][-1],sort_keys=True,separators=(",",":"),allow_nan=False))
    req(len(source_rows)==36,"36 exact distinct source rows")
    archived=[a for r in anchors for a in r["acquisitions"]];req(len(archived)==120 and all(a==by[a["pair_id"]]for a in archived),"independent exact repeated ledger")
    riskrec=st(rows,"risk_snapshot");req(len(riskrec)==1,"one frozen pre-B-held risk calculation");riskrec=riskrec[0]
    risk=riskrec["risk"];cand=[x["token"]for x in riskrec["candidate_columns"]];M=np.stack([arr(x["weight"]).astype(np.float64)for x in riskrec["candidate_columns"]],axis=1)
    req(M.shape==(516,len(cand))and len(set(cand))==len(cand)and 50256 in cand,"actual bounded projector columns")
    last={};score_latest=None;cpair={r["lesson_id"]:r for r in credit}
    for r in rows:
        if r["stage"]=="relation_token_result":score_latest=r
        elif r["stage"]=="margin_guard"and r["role"]=="ONSET":
            g=r;pair=cpair[g["lesson_id"]];sid=g["lesson_id"].split("-",2)[2];feature=arr(g["feature"])
            req(score_latest["source"]==sid and score_latest["pos"]==0 and score_latest["eventful"] and pair["actual"][0]["target_token_id"]==g["target"],"actual last scored local ONSET feature")
            last[sid]=(feature,pair["pair_id"],g["target"],g["feature"]["sha256"])
        elif r["stage"]=="risk_snapshot":break
    req(set(cand)=={x[2]for x in last.values()}|{50256},"candidate IDs only actual scored training")
    req(set(risk)==set(last)==set(source_rows)and riskrec["feature_bytes"]==len(last)*516*4,"actual bounded source risk inventory")
    for sid,r in risk.items():
        feature,pid,y,feature_sha=last[sid];scores=feature.astype(np.float64)@M;col=cand.index(y);margin=float(scores[col]-np.delete(scores,col).max())
        req(r["target"]==y and r["pair_id"]==pid and r["feature_sha"]==feature_sha and abs(r["margin"]-margin)<1e-10 and abs(r["risk"]-float(np.logaddexp(0.,-margin)))<1e-10,"independent direct actual current W frozen margin")
    sel=st(rows,"selection");req(len(sel)==1 and sel[0]["selection_preheld"]and sel[0]["arm"]==arm,"actual prospectively selected rehearsal")
    rng=random.Random(start["seed"]+7241);seq=[]
    for c in (range(2,4)if arm=="new_dose"else range(2)):
        pool=sorted(sid for sid in risk if int(sid.split("-")[1])==c);req(len(pool)==9,"actual balanced pool")
        seq.append(sorted(pool,key=lambda sid:(-risk[sid]["risk"],sid))[:6]if arm=="risk_old"else rng.sample(pool,6))
    chosen=[sid for pair in zip(*seq)for sid in pair]
    req(chosen==sel[0]["chosen"]==t["chosen"]==waves[-1]["lessons"]==[w["source"]for w in wr[-12:]],"exact independent actual selection and rehearsal schedule")
    panels=st(rows,"panel");p={(r["tag"],r["key"]):r for r in panels}
    old=[k for k,c in cases.items()if c["split"]=="held_wrapper"and int(k.split("-")[1])<2];new=[k for k,c in cases.items()if c["split"]=="held_wrapper"and int(k.split("-")[1])>=2]
    expected={("A",k)for k in old}|{(tag,k)for tag in ("B","rehearsal")for k in old+new}
    req(set(p)==expected and len(p)==len(panels)==90,"actual held panel inventory")
    req(next(i for i,r in enumerate(rows)if r["stage"]=="selection")<next(i for i,r in enumerate(rows)if r["stage"]=="panel"and r["tag"]=="B"),"no held B selection")
    exact={};baseline=hashlib.sha256()
    for r in anchors[:6]:baseline.update(canon({k:r[k]for k in ("wave","bank","sidecar","fact_counts","projector_sha")}))
    for (tag,k),r in p.items():
        actual=r["actual"];want=cases[k]["response_ids"]+[50256]
        val=actual["decision_ids"]==want and actual["learned_eos"]and actual["eventless_decisions"]==0 and actual["observed_output"].strip()==cases[k]["response"]
        req(val==r["exact"],"actual independent complete native speech");exact[tag,k]=bool(val)
        for rk,rc,d in zip(r["ranks"],r["receipts"],actual["raw_decisions"]):
            s=b.score(rk);req(rk["eventful"]==rc["eventful"]==d["eventful"],"native event")
            if rk["eventful"]:req(int(s.argmax())==rk["winner"]==rc["argmax"]==d["argmax"],"independent full vocabulary winner")
        if tag in ("A","B"):baseline.update(canon({k:r[k]for k in ("tag","key","actual","ranks","events","receipts","scoped","sidecar_after")}))
    baseline.update(canon(riskrec["risk"]))
    def stats(tag):
        return dict(old=sum(exact[tag,k]for k in old),new=sum(exact[tag,k]for k in new),all=sum(exact[tag,k]for k in old+new),retained_A=sum(exact["A",k]and exact[tag,k]for k in old),retained_B_old=sum(exact["B",k]and exact[tag,k]for k in old),retained_B_new=sum(exact["B",k]and exact[tag,k]for k in new),old_recovered_from_B=sum(not exact["B",k]and exact[tag,k]for k in old),new_recovered_from_B=sum(not exact["B",k]and exact[tag,k]for k in new),eventful=sum(bool(p[tag,k]["ranks"]and p[tag,k]["ranks"][0]["eventful"])for k in old+new),learned_EOS=sum(bool(p[tag,k]["actual"]["learned_eos"])for k in old+new))
    req(sum(exact["A",k]for k in old)==t["A_exact"]and stats("B")==t["B"]and stats("rehearsal")==t["final"],"actual independent retained and new held metrics")
    selected_held=["held-"+sid.split("-",1)[1].rsplit("-",1)[0]for sid in chosen]
    return dict(status="INDEPENDENT_Y31_REHEARSAL_AUDIT_PASS",seed=t["seed"],arm=arm,actual_acquisitions=120,actual_rehearsals=12,selected_B_wrong=sum(not exact["B",k]for k in selected_held),A_exact=t["A_exact"],B=t["B"],final=t["final"],chosen=chosen,baseline_evidence_sha=baseline.hexdigest(),training_ticks=t["train_ticks"],held_eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels),typed_arrays=sum(b.check_nested(r)for r in rows),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
