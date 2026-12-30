"""Independent sequential actual Q8 rehearsal and exact source evidence audit."""
import argparse,base64,hashlib,importlib.util,json,random
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y43_q8_ref",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def audit(path):
    digest=hashlib.sha256();rows=[]
    with path.open("rb")as f:
        for l in f:digest.update(l);rows.append(json.loads(l))
    start,t=rows[0],rows[-1];req(t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3761,3779)and start["arm"]==t["arm"]in ("benefit_old","risk_old","random_old"),"complete prospective actual native owner")
    arm=start["arm"];cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    req(len(cases)==len(decl)==144 and len(start["fact_declaration"])==144 and t["train_ticks"]==2520 and t["rows"]==72 and t["captures"]["events"]==252,"actual physical/capture inventory")
    wr,tr,credit=st(rows,"relation_ca3_write"),st(rows,"relation_native_trace"),st(rows,"native_pair_credit")
    waves=st(rows,"training");anchors=st(rows,"wave_anchor");req(len(wr)==len(tr)==len(credit)==252 and len(waves)==len(anchors)==15,"actual repeated captures")
    source_rows={};by={};event_ids=set();offset=0;clock=0;cursor=0
    rehearsal_waves={7,11,15}
    for i,(w,a)in enumerate(zip(waves,anchors),1):
        dose=12 if i in rehearsal_waves else 18;clock+=10*dose
        req(w["wave"]==a["wave"]==i and w["physical_ticks"]==10*dose and w["end_tick"]==a["clock"]==clock and w["expected_positions"]==2*dose,"actual fixed source clock")
        if i not in rehearsal_waves:
            cursor+=1;req(w["lessons"]==q.schedule(cases,decl,cursor),"fixed prospective acquisition order")
        for j,(write,r,c)in enumerate(zip(wr[offset:offset+dose],tr[offset:offset+dose],credit[offset:offset+dose])):
            sid=write["source"];req(sid==w["lessons"][j]==r["source"]and write["index"]==r["index"]==j and c["wave"]==i and c["lesson_id"]==f"wave{i}-{j}-{sid}" and write["row"]==r["row"]and write["key"]==q.key(decl[sid],"q8")and write["stable_key"]==decl[sid]["address"],"actual source/capture/pair order")
            target=cases[sid]["response_ids"]+[50256];req(r["actual_training_target_ids"]==target and write["training_response_content_ids"]+[50256]==target and r["fact_status"]=="QUALIFIED","original native trace")
            req(all(x["pair_id"]==c["pair_id"]and x["target_position"]==k and x["target_token_id"]==target[k]and x["prefix_ids"]==target[:k]for k,x in enumerate(c["actual"])),"exact actual pair receipt")
            req(c["pair_id"]not in by and r["event_id"]not in event_ids,"unique actual capture/pair identities")
            if sid in source_rows:req(source_rows[sid]==write["row"]and write["admission"]=="MERGE","same contextual source native row reuse")
            else:req(write["row"]not in source_rows.values()and write["admission"]=="APPEND","new unique contextual row");source_rows[sid]=write["row"]
            event_ids.add(r["event_id"]);by[c["pair_id"]]=dict(source=sid,pair_id=c["pair_id"],native_key=":".join(str(v)for v in (*write["source_ids"],-1,*target)),event_id=r["event_id"],row=write["row"],target=target,credit_json=json.dumps(c["actual"][-1],sort_keys=True,separators=(",",":"),allow_nan=False))
        offset+=dose
    req(clock==2520 and len(source_rows)==72 and offset==252,"exact distinct contextual source inventory")
    archived=[a for r in anchors for a in r["acquisitions"]];req(len(archived)==252 and all(a==by[a["pair_id"]]for a in archived),"independent exact repeated ledger")
    # Sequential independent reconstruction; selections may use only historical
    # actual training observations at the preceding risk snapshot.
    hist={};onsets={};latest=None;snapshot=None;proposals={};selections={};cpair={r["lesson_id"]:r for r in credit}
    def reference(r):
        risk=r["risk"];cand=[x["token"]for x in r["candidate_columns"]];M=np.stack([arr(x["weight"]).astype(np.float64)for x in r["candidate_columns"]],axis=1)
        phase=r["phase"];sources=sorted(risk);req(len(sources)==18*phase and set(sources)==set(hist)==set(onsets)and r["feature_bytes"]==len(sources)*516*4,"actual bounded current native source inventory")
        req(set(cand)=={x[2]for x in onsets.values()}|{50256},"actual observed content candidate columns")
        X=np.stack([onsets[s][0].astype(np.float64)for s in sources]);y=np.array([cand.index(onsets[s][2])for s in sources]);S=X@M
        def margins(z):return np.array([v[k]-max(v[j]for j in range(len(v))if j!=k)for v,k in zip(z,y)])
        m=margins(S);floor=np.clip(m,0.,.05)
        for i,sid in enumerate(sources):
            x,pid,target,fs=onsets[sid];v=risk[sid]
            req(v["pair_id"]==pid and v["target"]==target and v["feature_sha"]==fs and abs(v["margin"]-m[i])<1e-10 and abs(v["risk"]-float(np.logaddexp(0.,-m[i])))<1e-10,"independent actual W margin")
        def utility(z):
            v=margins(z);return -sum(float(np.logaddexp(0.,-a))for a in v)-4*sum(max(float(f-a),0.)for a,f,d in zip(v,floor,m)if d>0)
        complete={sid for sid in sources if set(hist[sid])=={0,1}}
        req(all(0 in hist[sid]for sid in sources),"actual prior ONSET feature inventory")
        perturb=[]
        for sid in sources:
            d=np.zeros_like(S)
            for pos in sorted(hist[sid]):
                z,g,e=hist[sid][pos]
                for i,x in enumerate(X):d[i]+=float(x@z)*g*e[cand]
            perturb.append(d)
        prior=range(2*(phase-1));quota=12//len(prior);idx=[];vals=S.copy();gains=[]
        for _ in range(quota):
            for c in prior:
                pool=[i for i,sid in enumerate(sources)if int(sid.split("-")[1])==c and i not in idx and sid in complete]
                i=min(pool,key=lambda i:(-utility(vals+perturb[i]),sources[i]));u0=utility(vals);vals=vals+perturb[i];idx.append(i);gains.append(utility(vals)-u0)
        chosen=[sources[i]for i in idx]
        return dict(chosen=chosen,gains=gains,before=m,after=margins(vals),objective=utility(vals)-utility(S),risk=risk,quota=quota,prior=tuple(prior),complete=complete)
    for ix,r in enumerate(rows):
        if r["stage"]=="relation_token_result":latest=r
        elif r["stage"]=="margin_guard":
            sid=r["lesson_id"].split("-",2)[2];pos=0 if r["role"]=="ONSET"else 1
            req(latest["source"]==sid and latest["pos"]==pos and latest["eventful"],"actual scored source position")
            data=base64.b64decode(latest["score_f32_b64"],validate=True);req(len(data)==50257*4 and hashlib.sha256(data).hexdigest()==latest["score_f32_sha256"],"actual full native score bytes")
            e=-torch.softmax(torch.tensor(np.frombuffer(data,dtype=np.float32).copy()),dim=0);e[r["target"]]+=1.
            req(hashlib.sha256(e.numpy().tobytes()).hexdigest()==r["native_error_sha"],"independent exact CE error")
            z=arr(r["projected"]).astype(np.float64);gain=r["gain"];ev=e.numpy().astype(np.float64);req(abs(gain*np.linalg.norm(z)*np.linalg.norm(ev)-r["native_update_norm"])<3e-6,"native update norm")
            hist.setdefault(sid,{})[pos]=(z,gain,ev)
            if pos==0:onsets[sid]=(arr(r["feature"]),cpair[r["lesson_id"]]["pair_id"],r["target"],r["feature"]["sha256"])
        elif r["stage"]=="risk_snapshot":
            snapshot=reference(r);proposals[r["phase"]]=snapshot
        elif r["stage"]=="position_inventory":
            x=proposals[r["phase"]];req(set(r["complete"])==x["complete"]and set(r["missing_STOP"])==set(x["risk"])-x["complete"],"independent exact scored-position inventory")
        elif r["stage"]=="benefit_snapshot":
            x=proposals[r["phase"]];v=r["proposal"]
            req(x["chosen"]==v["chosen"]and np.max(np.abs(x["before"]-v["before"]))<1e-10 and np.max(np.abs(x["after"]-v["after"]))<1e-10 and abs(x["objective"]-v["objective"])<1e-10 and max(abs(g-h["utility_gain"])for g,h in zip(x["gains"],v["receipts"]))<1e-10,"independent greedy utility selection")
        elif r["stage"]=="selection":
            phase=r["phase"];x=proposals[phase];rng=random.Random(start["seed"]+7241+phase-2);seq=[]
            for c in x["prior"]:
                pool=sorted(sid for sid in x["risk"]if int(sid.split("-")[1])==c and sid in x["complete"]);req(len(pool)>=x["quota"],"actual balanced complete-position pool")
                seq.append(sorted(pool,key=lambda sid:(-x["risk"][sid]["risk"],sid))[:x["quota"]]if arm=="risk_old"else rng.sample(pool,x["quota"]))
            chosen=x["chosen"]if arm=="benefit_old"else [sid for group in zip(*seq)for sid in group]
            req(chosen==r["chosen"]==waves[{2:7,3:11,4:15}[phase]-1]["lessons"] and r["context_counts"]=={str(c):x["quota"]for c in x["prior"]} and r["selection_preheld"]and set(r.get("eligible_sources",x["risk"]))==x["complete"],"actual selected sources and rehearsal order")
            req(ix<next(i for i,v in enumerate(rows)if v["stage"]=="panel"and v["tag"]==f"phase-{phase}-pre"),"selection before current held")
            selections[phase]=chosen
    req(set(selections)=={2,3,4},"three complete prospective rehearsal selections")
    panels=st(rows,"panel");p={(r["tag"],r["key"]):r for r in panels}
    def keys(n):return [k for k,v in cases.items()if v["split"]=="held_wrapper"and int(k.split("-")[1])<2*n]
    expected={("phase-1",k)for k in keys(1)}|{(f"phase-{n}-{tag}",k)for n in (2,3,4)for tag in ("pre","post")for k in keys(n)}
    req(set(p)==expected and len(p)==len(panels)==342,"actual held phase inventory")
    exact={};baseline=hashlib.sha256()
    for r in anchors[:3]:baseline.update(canon({k:r[k]for k in ("wave","bank","sidecar","fact_counts","projector_sha")}))
    for (tag,k),r in p.items():
        a=r["actual"];want=cases[k]["response_ids"]+[50256]
        val=a["decision_ids"]==want and a["learned_eos"]and a["eventless_decisions"]==0 and a["observed_output"].strip()==cases[k]["response"]
        req(val==r["exact"],"actual independent complete native speech");exact[tag,k]=bool(val)
        for rk,rc,d in zip(r["ranks"],r["receipts"],a["raw_decisions"]):
            s=b.score(rk);req(rk["eventful"]==rc["eventful"]==d["eventful"],"native event")
            if rk["eventful"]:req(int(s.argmax())==rk["winner"]==rc["argmax"]==d["argmax"],"independent full vocabulary winner")
        if tag=="phase-1":baseline.update(canon({k:r[k]for k in ("tag","key","actual","ranks","events","receipts","scoped","sidecar_after")}))
    phases=[];acquired={}
    for n in range(1,5):
        old=keys(n-1);new=[k for k in keys(n)if k not in old];pre="phase-1"if n==1 else f"phase-{n}-pre";post="phase-1"if n==1 else f"phase-{n}-post";prev="phase-1"if n==2 else f"phase-{n-1}-post"
        acquired.update({k:exact[post,k]for k in new})
        phases.append(dict(phase=n,pre_exact=sum(exact[pre,k]for k in old+new),post_exact=sum(exact[post,k]for k in old+new),old_before=sum(exact[pre,k]for k in old),old_after=sum(exact[post,k]for k in old),new_before=sum(exact[pre,k]for k in new),new_after=sum(exact[post,k]for k in new),retained_prior=sum(exact[prev,k]and exact[post,k]for k in old),retained_pre_old=sum(exact[pre,k]and exact[post,k]for k in old),retained_pre_new=sum(exact[pre,k]and exact[post,k]for k in new),original_retained=sum(acquired[k]and exact[post,k]for k in old+new)))
    req(phases==t["phases"]and sum(acquired.values())==t["original_acquired_exact"]and phases[-1]["original_retained"]==t["original_retained"]and phases[-1]["post_exact"]==t["final_exact"],"independent sequential retention metrics")
    return dict(status="INDEPENDENT_Y43_SEQUENTIAL_REHEARSAL_PASS",seed=t["seed"],arm=arm,training_ticks=2520,actual_acquisitions=252,actual_rehearsals=36,phases=phases,original_acquired_exact=t["original_acquired_exact"],original_retained=t["original_retained"],final_exact=t["final_exact"],eventful=t["eventful"],learned_EOS=t["learned_EOS"],selections=selections,initial_baseline_sha=baseline.hexdigest(),held_eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels),typed_arrays=sum(b.check_nested(r)for r in rows),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
