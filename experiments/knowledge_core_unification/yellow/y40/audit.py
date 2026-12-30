"""Independent actual risk selection, equal-dose rehearsal and held output."""
import argparse,hashlib,importlib.util,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y31_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr
ARMS=("population_read",)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def audit(path):
    digest=hashlib.sha256();rows=[]
    with open(path,"rb")as f:
        for l in f:digest.update(l);rows.append(json.loads(l))
    start,t=rows[0],rows[-1];req(start["stage"]=="start"and t["stage"]=="terminal"and t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3719,3749),"complete matched fresh seed")
    arm=start["arm"];req(arm==t["arm"]in ARMS,"prospective matched arm")
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    req(len(cases)==len(decl)>=72 and len(start["fact_declaration"])==72 and t["train_ticks"]==1080 and t["rows"]==36 and t["captures"]["events"]==108,"equal actual physical training and contextual slots")
    wr,tr,credit=st(rows,"relation_ca3_write"),st(rows,"relation_native_trace"),st(rows,"native_pair_credit")
    waves=st(rows,"training");anchors=st(rows,"wave_anchor");req(len(wr)==len(tr)==len(credit)==108 and len(waves)==len(anchors)==6,"actual repeated capture inventory")
    for i,(w,a)in enumerate(zip(waves,anchors),1):
        dose=18;req(w["wave"]==a["wave"]==i and w["physical_ticks"]==10*dose and w["end_tick"]==a["clock"]==180*i and w["expected_positions"]==2*dose,"actual fixed source clock")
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
    archived=[a for r in anchors for a in r["acquisitions"]];req(len(archived)==108 and all(a==by[a["pair_id"]]for a in archived),"independent exact repeated ledger")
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
    fit=st(rows,"population_calibration");req(len(fit)==1,"one actual earlier-source fit");fit=fit[0]
    old=sorted(sid for sid in last if int(sid.split("-")[1])<2);req(fit["sources"]==old and len(old)==18 and fit["source_feature_sha"]==[last[sid][3]for sid in old],"actual training-only geometry fit")
    c=sum(last[s][0][384:512].astype(np.float64)for s in old);c/=np.linalg.norm(c);sh=np.roll(c,1);sh-=float(c@sh)*c;sh/=np.linalg.norm(sh)
    req(np.max(np.abs(c-arr(fit["common"])))<1e-12 and np.max(np.abs(sh-arr(fit["sham"])))<1e-12,"independent actual common mode and sham")
    panels=st(rows,"panel");p={(r["tag"],r["key"]):r for r in panels}
    held=[k for k,c0 in cases.items()if c0["split"]=="held_wrapper"];neg=[k for k,c0 in cases.items()if c0["split"]=="negative"]
    oldheld=[k for k in held if int(k.split("-")[1])<2];rev=st(rows,"revocation");req(len(rev)==1,"one explicit query context revocation")
    modes=("B","remove_common","uniform_energy","orthogonal_sham","remove_common_unit","zero_pop","stock_repeat")
    expected={("A",k)for k in oldheld}|{(mode,k)for mode in modes for k in held}|{("negative",k)for k in neg}|{("revoked",rev[0]["source"])}
    req(set(p)==expected and len(p)==len(panels),"actual same-owner held and negative inventory")
    req(next(i for i,r in enumerate(rows)if r["stage"]=="population_calibration")<next(i for i,r in enumerate(rows)if r["stage"]=="panel"and r["tag"]=="B"),"fit before held B")
    read=st(rows,"population_read");applied=0;blocked=0;feature_receipts={}
    for r in read:
        x=arr(r["actual_before"]);z=arr(r["actual_after"]);mode=r["mode"];req(x.shape==z.shape==(516,) and not r["target_input"] and not r["execution_permitted"],"actual complete native feature, no target")
        req(x[:384].tobytes()==z[:384].tobytes() and x[512:].tobytes()==z[512:].tobytes(),"all nonpopulation coordinates bit-exact")
        feature_receipts.setdefault((mode,r["source"]),set()).add(data_sha256(torch.from_numpy(z.copy())))
        if not r["eligible"]:
            req(x.tobytes()==z.tobytes(),"no authority/nononset cannot modify");blocked+=1;continue
        req(r["onset"] and r["row"] is not None and r["source"] is not None,"native current source onset")
        pop=x[384:512].astype(np.float64);res=pop-(pop@c)*c;pn=np.linalg.norm(pop);rn=np.linalg.norm(res)
        if pn<=1e-12:value=pop
        elif mode=="remove_common":value=res
        elif mode=="uniform_energy":value=pop*rn/pn
        elif mode=="orthogonal_sham":
            v=pop-(pop@sh)*sh;value=v*rn/np.linalg.norm(v)if np.linalg.norm(v)>1e-12 else np.zeros_like(v)
        elif mode=="remove_common_unit":value=res*pn/rn if rn>1e-12 else np.zeros_like(res)
        elif mode=="zero_pop":value=np.zeros_like(pop)
        elif mode=="stock_repeat":value=pop
        else:raise RuntimeError("unrecognized mode")
        req(np.max(np.abs(z[384:512]-value.astype(np.float32)))<5e-7,"independent actual native feature transform")
        applied+=1
    # Match transformed feature hash to actual logged native decoder feature SHA when eventful.
    # Panel receipts may include multiple feature calls for scoring, which remain individually accounted for.
    exact={};baseline=hashlib.sha256();feature_joins=0
    for r in anchors:baseline.update(canon({k:r[k]for k in ("wave","bank","sidecar","fact_counts","projector_sha")}))
    for (tag,k),r in p.items():
        a=r["actual"];want=cases[k]["response_ids"]+[50256]
        val=(a["decision_ids"]==want and a["learned_eos"]and a["eventless_decisions"]==0 and a["observed_output"].strip()==cases[k]["response"])if cases[k]["response"]is not None else None
        req(val==r["exact"],"actual independent complete native speech");exact[tag,k]=bool(val)
        for rk,rc,d in zip(r["ranks"],r["receipts"],a["raw_decisions"]):
            s=b.score(rk);req(rk["eventful"]==rc["eventful"]==d["eventful"],"native event")
            if rk["eventful"]:
                req(int(s.argmax())==rk["winner"]==rc["argmax"]==d["argmax"],"independent full vocabulary winner")
                if tag not in ("A","B") and tag not in ("negative","revoked"):
                    req(rk["feature_sha256"]in feature_receipts[(tag,k)],"actual native decoder feature receipt join")
                    feature_joins+=1
        if tag in ("A","B"):baseline.update(canon({k:r[k]for k in ("tag","key","actual","ranks","events","receipts","scoped","sidecar_after")}))
        if tag in ("negative","revoked"):req(not any(e["stage"]=="relation_selected"and e["authority"]for e in r["scoped"]),"no invalid native authority")
    fields=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
    req(all(all(p["B",k][f]==p["stock_repeat",k][f]for f in fields)for k in held),"exact native stock repeat")
    metrics={}
    for mode in modes:
        metrics[mode]=dict(exact=sum(exact[mode,k]for k in held),old=sum(exact[mode,k]for k in oldheld),new=sum(exact[mode,k]for k in held if k not in oldheld),eventful=sum(bool(p[mode,k]["ranks"]and p[mode,k]["ranks"][0]["eventful"])for k in held),retained=sum(exact["B",k]and exact[mode,k]for k in held))
    req(metrics==t["metrics"],"independent actual native mode metrics")
    return dict(status="INDEPENDENT_Y40_POPULATION_READ_PASS",seed=t["seed"],actual_transforms=applied,unchanged_gated=blocked,actual_decoder_feature_joins=feature_joins,metrics=metrics,baseline_evidence_sha=baseline.hexdigest(),training_ticks=1080,held_eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels),typed_arrays=sum(b.check_nested(r)for r in rows),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
