"""Independent actual risk selection, equal-dose rehearsal and held output."""
import argparse,hashlib,importlib.util,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y31_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr
ARMS=("stock","slab","ray","dose")
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def audit(path):
    digest=hashlib.sha256();rows=[]
    with open(path,"rb")as f:
        for l in f:digest.update(l);rows.append(json.loads(l))
    req(rows[0]["stage"]=="gain_protocol" and len(st(rows,"start"))==1,"explicit prospective gain protocol before native start")
    start,t=rows[1],rows[-1];req(start["stage"]=="start"and t["stage"]=="terminal"and t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3847,3851),"complete matched fresh seed")
    arm=start["arm"];req(arm==t["arm"]in ARMS,"prospective matched arm")
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    req(len(cases)==len(decl)>=144 and len(start["fact_declaration"])==144 and t["train_ticks"]==2160 and t["rows"]==72 and t["captures"]["events"]==216,"equal actual physical training and contextual slots")
    wr,tr,credit=st(rows,"relation_ca3_write"),st(rows,"relation_native_trace"),st(rows,"native_pair_credit")
    waves=st(rows,"training");anchors=st(rows,"wave_anchor");req(len(wr)==len(tr)==len(credit)==216 and len(waves)==len(anchors)==12,"actual repeated capture inventory")
    for i,(w,a)in enumerate(zip(waves,anchors),1):
        dose=18;req(w["wave"]==a["wave"]==i and w["physical_ticks"]==10*dose and w["end_tick"]==a["clock"]==180*i and w["expected_positions"]==2*dose,"actual fixed source clock")
        if i<=12:req(w["lessons"]==q.schedule(cases,decl,i),"prospective native acquisition source order")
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
    req(len(source_rows)==72,"72 exact distinct source rows")
    archived=[a for r in anchors for a in r["acquisitions"]];req(len(archived)==216 and all(a==by[a["pair_id"]]for a in archived),"independent exact repeated ledger")
    gain=1.;proto=st(rows,"gain_protocol");req(len(proto)==1 and proto[0]["gain"]==t["gain"]==gain,"exact fixed native gain")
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
    panels=[r for r in st(rows,"panel")if not r["tag"].startswith("training_probe-")];p={(r["tag"],r["key"]):r for r in panels}
    held=[k for k,v in cases.items()if v["split"]=="held_wrapper"];neg=[k for k,v in cases.items()if v["split"]=="negative"];oldheld=[k for k in held if int(k.split("-")[1])<2]
    rev=st(rows,"revocation");req(len(rev)==1,"one explicit current source revocation")
    expected={(f"phase-{n}",k)for n in range(1,5)for k in held if int(k.split("-")[1])<2*n}|{("negative",k)for k in neg}|{("revoked",rev[0]["source"])}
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
    phases=[];acquired={}
    for n in range(1,5):
        old=[k for k in held if int(k.split("-")[1])<2*(n-1)]
        new=[k for k in held if 2*(n-1)<=int(k.split("-")[1])<2*n];tag=f"phase-{n}"
        acquired.update({k:exact[tag,k]for k in new})
        phases.append(dict(phase=n,exact=sum(exact[tag,k]for k in old+new),old=sum(exact[tag,k]for k in old),new=sum(exact[tag,k]for k in new),retained_prior=sum(exact[f"phase-{n-1}",k]and exact[tag,k]for k in old),original_acquired=sum(acquired.values()),original_retained=sum(acquired[k]and exact[tag,k]for k in old+new),eventful=sum(bool(p[tag,k]["ranks"]and p[tag,k]["ranks"][0]["eventful"])for k in old+new),learned_EOS=sum(bool(p[tag,k]["actual"]["learned_eos"])for k in old+new)))
    req(phases==t["phases"]and phases[-1]==t["metrics"],"independent sequential retention metrics")
    negative=sum(bool(p[tag,k]["actual"]["decision_ids"]==[50256]and p[tag,k]["actual"]["learned_eos"]and p[tag,k]["actual"]["eventless_decisions"]==0 and not p[tag,k]["actual"]["observed_output"].strip())for tag,k in p if tag in ("negative","revoked"))
    metrics=phases[-1]
    return dict(status="INDEPENDENT_Y72_RECEIPT_PASS",phases=phases,negative_blank_eos=negative,seed=t["seed"],arm=arm,gain=gain,actual_forward_features=active_features,actual_transpose_or_other=active_transpose,unchanged_gated=blocked,actual_decoder_feature_joins=joins,metrics=metrics,initial_owner=start["owner"],training_ticks=2160,held_eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels),typed_arrays=sum(b.check_nested(r)for r in rows),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
