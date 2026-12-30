"""Independent actual risk selection, equal-dose rehearsal and held output."""
import argparse,hashlib,importlib.util,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y31_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr
ARMS=("stock","gain0")
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def audit(path):
    digest=hashlib.sha256();rows=[]
    with open(path,"rb")as f:
        for l in f:digest.update(l);rows.append(json.loads(l))
    req(rows[0]["stage"]=="gain_protocol" and len(st(rows,"start"))==1,"explicit prospective gain protocol before native start")
    start,t=rows[1],rows[-1];req(start["stage"]=="start"and t["stage"]=="terminal"and t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3781,),"complete matched fresh seed")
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
    gain={"stock":1.,"gain25":.25,"gain50":.5,"gain0":0.}[arm];proto=st(rows,"gain_protocol");req(len(proto)==1 and proto[0]["gain"]==t["gain"]==gain,"exact fixed native gain")
    feature_receipts={};active_features=0;active_transpose=0;blocked=0;latest={}
    for r in rows:
        stage=r["stage"]
        if stage=="population_gain":
            x=arr(r["before"]);v=arr(r["after"]);sid=r["source"]
            req(x.shape==v.shape==(516,)and not r["target_input"] and not r["execution_permitted"],"actual complete native decoder feature/credit")
            req(x[:384].tobytes()==v[:384].tobytes()and x[512:].tobytes()==v[512:].tobytes(),"all nonpopulation coordinates byte-exact")
            expect=x.copy()
            if r["authorized"]:
                req(r["onset"]and sid is not None and r["gain"]==gain,"actual authorized ONSET source only")
                expect[384:512]*=gain
                if r["kind"]=="feature":active_features+=1
                else:active_transpose+=1
            else:
                req(r["gain"]==1.,"no gain on unsupported/eventless/STOP")
                blocked+=1
            req(expect.tobytes()==v.tobytes(),"exact symmetric actual gain transformation")
            if r["kind"]=="feature":
                feature_receipts.setdefault((bool(r["training"]),sid),set()).add(data_sha256(torch.from_numpy(v.copy())))
                if r["training"]:latest[sid]=(r["after"]["sha256"],r["authorized"],r["onset"])
        elif stage=="margin_guard":
            sid=r["lesson_id"].split("-",2)[2];req(sid in latest,"actual training decoder feature receipt")
            h,auth,onset=latest[sid]
            req(h==r["feature"]["sha256"]and onset==(r["role"]=="ONSET"),"actual transformed feature reaches represented native projector")
            if r["role"]=="ONSET":req(auth,"all actually scored current training ONSET sources authorized")
            else:req(not auth,"native STOP not attenuated")
    req(active_features>0 and active_transpose>0 and blocked>0,"actual forward, transpose and negative/STOP gate inventory")
    # Actual published guard receipts must join each native transform,
    # including explicit rowless true writer occurrence. No stale admission.
    gates=st(rows,"gain_revalidation");transforms=st(rows,"population_gain")
    req(len(gates)==len(transforms),"every exact actual transform revalidated")
    writer_rechecks=reader_rechecks=rowless=0
    for g0,r in zip(gates,transforms):
        req(g0["source"]==r["source"]and g0["kind"]==r["kind"] and not g0["execution_permitted"],"exact native revalidation join")
        if r["authorized"]:
            req(g0["status"]=="REVALIDATED_CURRENT" and g0["route"] in ("actual_writer_occurrence","current_read_row"),"actual authorized current proof")
            if r["training"]:
                req(g0["route"]=="actual_writer_occurrence","actual training occurrence proof");writer_rechecks+=1;rowless+=int(g0["row"]is None)
            else:
                req(g0["route"]=="current_read_row"and type(g0["row"])is int,"exact current row read proof");reader_rechecks+=1
        else:req(g0["status"]=="UNCHANGED_UNQUALIFIED","unqualified path stock")
    req(writer_rechecks>0 and reader_rechecks>0 and rowless>0,"actual writer-only before-row admission exercised")

    panels=st(rows,"panel");p={(r["tag"],r["key"]):r for r in panels}
    held=[k for k,v in cases.items()if v["split"]=="held_wrapper"];neg=[k for k,v in cases.items()if v["split"]=="negative"];oldheld=[k for k in held if int(k.split("-")[1])<2]
    rev=st(rows,"revocation");req(len(rev)==1,"one explicit current source revocation")
    expected={("A",k)for k in oldheld}|{("B",k)for k in held}|{("negative",k)for k in neg}|{("revoked",rev[0]["source"])}
    req(set(p)==expected and len(p)==len(panels),"actual held and negative inventory")
    exact={};joins=0
    for (tag,k),r in p.items():
        a=r["actual"];want=cases[k]["response_ids"]+[50256]
        val=(a["decision_ids"]==want and a["learned_eos"]and a["eventless_decisions"]==0 and a["observed_output"].strip()==cases[k]["response"])if cases[k]["response"]is not None else None
        req(val==r["exact"],"actual independent complete native speech");exact[tag,k]=bool(val)
        for rk,rc,d in zip(r["ranks"],r["receipts"],a["raw_decisions"]):
            s=b.score(rk);req(rk["eventful"]==rc["eventful"]==d["eventful"],"native event")
            if rk["eventful"]:
                req(int(s.argmax())==rk["winner"]==rc["argmax"]==d["argmax"],"independent full vocabulary winner")
                req(rk["feature_sha256"]in feature_receipts.get((False,k),set()),"actual native decoder feature receipt join")
                joins+=1
        if tag in ("negative","revoked"):req(not any(e["stage"]=="relation_selected"and e["authority"]for e in r["scoped"]),"negative and revoked native authority")
    metrics=dict(A=sum(exact["A",k]for k in oldheld),old=sum(exact["B",k]for k in oldheld),new=sum(exact["B",k]for k in held if k not in oldheld),all=sum(exact["B",k]for k in held),retained_A=sum(exact["A",k]and exact["B",k]for k in oldheld),eventful=sum(bool(p["B",k]["ranks"]and p["B",k]["ranks"][0]["eventful"])for k in held),learned_EOS=sum(bool(p["B",k]["actual"]["learned_eos"])for k in held))
    req(metrics==t["metrics"],"independent actual native training/read outcome")
    return dict(status="INDEPENDENT_Y66_GUARDED_GAIN_PASS",actual_writer_rechecks=writer_rechecks,actual_reader_rechecks=reader_rechecks,actual_rowless_writer_rechecks=rowless,seed=t["seed"],arm=arm,gain=gain,actual_forward_features=active_features,actual_transpose_or_other=active_transpose,unchanged_gated=blocked,actual_decoder_feature_joins=joins,metrics=metrics,initial_owner=start["owner"],training_ticks=1080,held_eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels),typed_arrays=sum(b.check_nested(r)for r in rows),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
