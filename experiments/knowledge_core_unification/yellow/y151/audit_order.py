"""Independent actual risk selection, equal-dose rehearsal and held output."""
import argparse,base64,hashlib,importlib.util,json,random,itertools,math
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
torch.set_num_threads(1)
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y31_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr
ARMS=("historical_sorted","optimal_replaced","historical_reverse")
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def audit(path):
    digest=hashlib.sha256();rows=[]
    with open(path,"rb")as f:
        for l in f:digest.update(l);rows.append(json.loads(l))
    start,t=rows[0],rows[-1];req(start["stage"]=="start"and t["stage"]=="terminal"and t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3803,3809),"complete matched fresh seed")
    arm=start["arm"];req(arm==t["arm"]in ARMS,"prospective matched arm");quota=6;dose7=2*quota;captures=108+dose7;teacher_ticks=10*captures
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    req(len(cases)==len(decl)==72 and len(start["fact_declaration"])==72 and t["train_ticks"]==teacher_ticks and t["physical_ticks"]==1200 and t["sensory_padding_ticks"]==120-10*dose7 and t["rows"]==36 and t["captures"]["events"]==captures,"equal actual physical training and contextual slots")
    wr,tr,credit=st(rows,"relation_ca3_write"),st(rows,"relation_native_trace"),st(rows,"native_pair_credit")
    waves=st(rows,"training");anchors=st(rows,"wave_anchor");req(len(wr)==len(tr)==len(credit)==captures and len(waves)==len(anchors)==7,"actual repeated capture inventory")
    for i,(w,a)in enumerate(zip(waves,anchors),1):
        dose=18 if i<7 else dose7;req(w["wave"]==a["wave"]==i and w["physical_ticks"]==10*dose and w["end_tick"]==a["clock"]==(180*i if i<7 else teacher_ticks)and w["expected_positions"]==2*dose,"actual fixed source clock")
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
    archived=[a for r in anchors for a in r["acquisitions"]];req(len(archived)==captures and all(a==by[a["pair_id"]]for a in archived),"independent exact repeated ledger")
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
    # Independent reference, no import of the candidate selector.
    # Reconstruct the native full-float32 CE error and actual projected local feature.
    hist={};full_history={};actual_delta=[];latest=None
    for r in rows:
        if r["stage"]=="relation_token_result":latest=r
        elif r["stage"]=="margin_guard":
            sid=r["lesson_id"].split("-",2)[2];wave=int(r["lesson_id"].split("-")[0][4:]);pos=0 if r["role"]=="ONSET"else 1
            req(latest["source"]==sid and latest["pos"]==pos and latest["eventful"],"actual scored source position")
            data=base64.b64decode(latest["score_f32_b64"],validate=True)
            req(len(data)==50257*4 and hashlib.sha256(data).hexdigest()==latest["score_f32_sha256"],"full actual native score bytes")
            e=-torch.softmax(torch.tensor(np.frombuffer(data,dtype=np.float32).copy()),dim=0);e[r["target"]]+=1.
            req(hashlib.sha256(e.numpy().tobytes()).hexdigest()==r["native_error_sha"],"independent native teacher error SHA")
            z=arr(r["projected"]).astype(np.float64);gain=r["gain"];ev=e.numpy().astype(np.float64)
            req(abs(gain*np.linalg.norm(z)*np.linalg.norm(ev)-r["native_update_norm"])<3e-6,"actual native local update norm")
            item=(z,gain,ev[cand])
            if wave<=6:full_history.setdefault(sid,{})[pos]=(z,gain,ev)
            if wave<=6:hist.setdefault(sid,{})[pos]=item
            else:actual_delta.append(item)
    sources=sorted(last);req(set(hist)==set(sources)and all(set(v)=={0,1}for v in hist.values()),"all actual sources have two prior native gradients")
    X=np.stack([last[s][0].astype(np.float64)for s in sources]);y=np.array([cand.index(last[s][2])for s in sources])
    S=X@M
    def margins(val):
        return np.array([row[k]-max(row[j]for j in range(len(row))if j!=k)for row,k in zip(val,y)])
    m=margins(S);floor=np.minimum(.05,np.maximum(m,0.))
    def utility(val):
        v=margins(val)
        return -sum(float(np.logaddexp(0.,-x)) for x in v)-4*sum(max(float(f-x),0.)for x,f,b0 in zip(v,floor,m)if b0>0)
    # Separate sequential rank-one reference vs candidate's array reduction.
    perturb=[]
    for sid in sources:
        matrix=np.zeros_like(S)
        for pos in (0,1):
            z,g,e=hist[sid][pos]
            for i,xi in enumerate(X):matrix[i]+=float(xi@z)*g*e
        perturb.append(matrix)
    proposal_rec=st(rows,"benefit_snapshot");req(len(proposal_rec)==1,"one pre-held hypothetical utility proposal")
    proposal_rec=proposal_rec[0];proposal=proposal_rec["proposal"]
    idx=[];vals=S.copy()
    for _ in range(6):
        for c in (0,1):
            pool=[i for i,sid in enumerate(sources)if int(sid.split("-")[1])==c and i not in idx]
            i=min(pool,key=lambda i:(-utility(vals+perturb[i]),sources[i]))
            u0=utility(vals);vals=vals+perturb[i];j=len(idx);idx.append(i)
            req(proposal["receipts"][j]["source"]==sources[i]and abs(proposal["receipts"][j]["utility_gain"]-(utility(vals)-u0))<1e-10,"independent greedy utility selection")
    reference=[sources[i]for i in idx]
    req(reference==proposal["chosen"]and np.max(np.abs(m-np.array(proposal["before"])))<1e-10 and np.max(np.abs(margins(vals)-proposal["after"]))<1e-10 and abs(utility(vals)-utility(S)-proposal["objective"])<1e-10,"independent complete hypothetical score result")
    req(next(i for i,r in enumerate(rows)if r["stage"]=="benefit_snapshot")<next(i for i,r in enumerate(rows)if r["stage"]=="selection"),"hypothetical selection preheld")
    realized=S.copy()
    for z,g,e in actual_delta:
        for i,xi in enumerate(X):realized[i]+=float(xi@z)*g*e
    realized_m=margins(realized);predicted=S.copy()
    for sid in t["chosen"]:predicted+=perturb[sources.index(sid)]
    pred_m=margins(predicted)
    def metrics(v):
        return dict(positive=int((v>0).sum()),lost_positive=int(((m>0)&(v<=0)).sum()),recovered=int(((m<=0)&(v>0)).sum()),mean=float(v.mean()))
    reference_metrics=dict(baseline=metrics(m),predicted=metrics(pred_m),realized=metrics(realized_m),hypothetical_benefit=metrics(margins(vals)),delta_mae=float(np.mean(np.abs(pred_m-realized_m))),delta_corr=float(np.corrcoef(pred_m-m,realized_m-m)[0,1]),actual_rank_one_updates=len(actual_delta))
    sel=st(rows,"selection");req(len(sel)==1 and sel[0]["selection_preheld"]and sel[0]["arm"]==arm,"actual prospectively selected rehearsal")
    rng=random.Random(start["seed"]+7241);seq=[]
    for c in (range(2,4)if arm=="new_dose"else range(2)):
        pool=sorted(sid for sid in risk if int(sid.split("-")[1])==c);req(len(pool)==9,"actual balanced pool")
        seq.append(sorted(pool,key=lambda sid:(-risk[sid]["risk"],sid))[:6]if arm=="risk_old"else rng.sample(pool,6))
    # Independent reconstruct of the actual full projector and exhaustive
    # FP64 blockwise rival scan (no import of the candidate algorithm).
    chunks=st(rows,"full_projector_chunk");req(len(chunks)==13,"all full native projector chunks")
    W=np.empty((516,50257),np.float32);end=0
    for ch in chunks:
        req(ch["left"]==end and ch["right"]==min(end+4096,50257),"contiguous complete vocabulary")
        W[:,end:ch["right"]]=arr(ch["weight"]);end=ch["right"]
    req(end==50257 and data_sha256(torch.from_numpy(W))==riskrec["projector_sha"],"exact whole actual native projector digest")
    Sfull=np.empty((len(sources),50257),np.float64)
    for begin in range(0,50257,4096):Sfull[:,begin:begin+4096]=X@W[:,begin:begin+4096].astype(np.float64)
    req(np.max(np.abs(Sfull[:,cand]-S))<1e-10,"independent common-time shortlist parity")
    probes={r["source"]:r for r in st(rows,"all_rival_probe")}
    req(len(probes)==36 and set(probes)==set(sources)and all(r["kind"]=="actual_current_training_probe"and r["target"]==last[sid][2]for sid,r in probes.items()),"all independently actual current source ONSET")
    Xcur=np.stack([arr(probes[s]["feature"]).astype(np.float64)for s in sources])
    Scur=np.empty((len(sources),50257),np.float64)
    for begin in range(0,50257,4096):Scur[:,begin:begin+4096]=Xcur@W[:,begin:begin+4096].astype(np.float64)
    del W
    yf=np.array([last[s][2]for s in sources]);I=np.arange(len(yf));Pfull=[];Efull=[]
    for sid in sources:
        Pfull.append(np.stack([np.sum(X*full_history[sid][pos][0],axis=1)*full_history[sid][pos][1]for pos in (0,1)],axis=1))
        Efull.append(np.stack([full_history[sid][pos][2]for pos in (0,1)]))
    def fm(j=None):
        target=Sfull[I,yf].copy();rivals=np.full(len(yf),-np.inf)
        if j is not None:target+=np.sum(Pfull[j]*Efull[j][:,yf].T,axis=1)
        for start in range(0,50257,4096):
            end=min(start+4096,50257);v=Sfull[:,start:end].copy()
            if j is not None:v+=Pfull[j]@Efull[j][:,start:end]
            own=(yf>=start)&(yf<end);v[I[own],yf[own]-start]=-np.inf
            rivals=np.maximum(rivals,v.max(axis=1))
        return target-rivals
    mf=fm();f_floor=np.minimum(.05,np.maximum(mf,0.))
    def fu(v):return -sum(float(np.logaddexp(0.,-x))for x in v)-4*sum(max(float(f-x),0.)for x,f,b0 in zip(v,f_floor,mf)if b0>0)
    full_rec=st(rows,"full_benefit_snapshot");req(len(full_rec)==1 and full_rec[0]["projector_sha"]==riskrec["projector_sha"],"actual full current W proposal")
    full=full_rec[0]["proposal"];fi=[];evaluated=0;fbase=fu(mf)
    for _ in range(6):
        for c in (0,1):
            pool=[i for i,sid in enumerate(sources)if int(sid.split("-")[1])==c and i not in fi]
            vals={j:fu(fm(j))for j in pool};evaluated+=len(pool)
            j=min(pool,key=lambda i:(-vals[i],sources[i]));fi.append(j);Sfull+=Pfull[j]@Efull[j]
            req(full["receipts"][len(fi)-1]["source"]==sources[j] and abs(full["receipts"][len(fi)-1]["utility"]-vals[j])<1e-10,"independent full greedy choice")
    full_reference=[sources[i]for i in fi];req(full_reference==full["chosen"] and np.max(np.abs(mf-full["before"]))<1e-10 and np.max(np.abs(fm()-full["after"]))<1e-10 and abs(fu(fm())-fbase-full["objective"])<1e-10,"independent full vocabulary utility")
    del Sfull,Pfull,Efull
    g=st(rows,"current_global_snapshot");req(len(g)==1,"one preheld complete current global candidate");g=g[0]
    req(g["quota"]==quota and g["projector_sha"]==riskrec["projector_sha"]and g["source_feature_sha"]=={s:probes[s]["feature"]["sha256"]for s in sources},"exact physical current source selection basis")
    # Independent global certificate: use a fixed real outside-shortlist rival
    # as a lower bound on max rival, yielding an upper bound on margin utility.
    # Only contenders whose upper bound exceeds the exact selected utility need full scores.
    C=np.stack([np.stack([np.sum(Xcur*full_history[s][pos][0],axis=1)*full_history[s][pos][1]for pos in (0,1)],axis=1)for s in sources])
    E=np.stack([np.stack([full_history[s][pos][2]for pos in (0,1)])for s in sources])
    I=np.arange(len(sources));short=np.array(sorted(cand));outside=np.setdiff1d(np.arange(50257),short);ylocal=np.searchsorted(short,yf)
    def fullmargin(v):
        a=v.copy();target=a[I,yf].copy();a[I,yf]=-np.inf;return target-a.max(axis=1)
    base=fullmargin(Scur);prior_floor=np.clip(base,0.,.05)
    def util(m):
        return -float(np.logaddexp(0.,-m).sum())-4.*float(np.where(base>0,np.maximum(prior_floor-m,0.),0.).sum())
    baseu=util(base)
    def exact(ids):
        a=Scur.copy()
        for j in ids:a+=C[j]@E[j]
        m=fullmargin(a);return util(m),m
    opt=g["optimum"];ids=tuple(sorted(sources.index(s)for s in opt["optimum"]))
    req(len(ids)==dose7 and len(set(ids))==dose7 and opt["quota"]==quota,"exact reported global subset cardinality")
    value,mm=exact(ids);metrics=opt["optimum_metrics"]
    req(abs(value-baseu-metrics["utility_gain"])<1e-8 and int((mm>0).sum())==metrics["final_positive"]and int(((base>0)&(mm<=0)).sum())==metrics["positive_crossings"]and int(((base>0)&(mm<prior_floor-1e-8)).sum())==metrics["floor_losses"],"independent exact chosen full-vocabulary objective")
    witness=outside[Scur[:,outside].argmax(axis=1)]
    sw=Scur[:,short];rw=Scur[I,witness]
    dshort={j:C[j]@E[j][:,short]for j in range(len(sources))}
    dwit={j:np.sum(C[j]*E[j][:,witness].T,axis=1)for j in range(len(sources))}
    pools=[[i for i,sid in enumerate(sources)if int(sid.split("-")[1])==c]for c in (0,1)]
    req(list(map(len,pools))==[9,9]and all(sum(i in pool for i in ids)==quota for pool in pools),"balanced exact source contexts")
    # conservative numerical allowance for both reduction orders, not a heuristic screen.
    tol=1e-8;checked=0;contenders=0;max_other=-float("inf")
    for a,b0 in itertools.product(*(itertools.combinations(pool,quota)for pool in pools)):
        subset=a+b0;checked+=1
        if subset==ids:continue
        v=sw+sum(dshort[j]for j in subset);target=v[I,ylocal].copy();v[I,ylocal]=-np.inf
        upper=util(target-np.maximum(v.max(axis=1),rw+sum(dwit[j]for j in subset)))+tol
        if upper>=value:
            contenders+=1;alt,_=exact(subset)
            req(alt<=value+tol,"independently found superior full-vocabulary subset")
            if abs(alt-value)<=tol:req(tuple(sources[j]for j in ids)<=tuple(sources[j]for j in subset),"stable tie order")
            max_other=max(max_other,alt)
        else:max_other=max(max_other,upper)
    req(checked==math.comb(9,quota)**2==opt["subsets"],"complete independent balanced search")
    global_ref=dict(subsets=checked,alternative_full_evals=contenders,objective_gain=value-baseu,max_other_upper_gain=max_other-baseu,chosen=opt["optimum"],metrics=metrics)
    optimum_set={sources[j]for j in ids};historical=list(full_reference);req(t["seed"]==3803 and arm=="historical_sorted" or len(optimum_set&set(historical))==11,"same predeclared one-source distinction")
    if arm in ("historical_sorted","historical_reverse"):
        chosen=[s for pair in zip(*[sorted((s for s in historical if int(s.split("-")[1])==c),reverse=arm=="historical_reverse")for c in (0,1)])for s in pair]
    else:
        new=iter(sorted(optimum_set-set(historical)));chosen=[s if s in optimum_set else next(new)for s in historical]
        req(set(chosen)==optimum_set and all(s.split("-")[1]==k.split("-")[1]for s,k in zip(chosen,historical)),"preserved historical slots with exact replacement")
    req(sel[0]["original_order"]==historical and set(sel[0]["optimum_subset"])==optimum_set and sel[0]["order_rule"]==arm,"independent actual physical order receipt")
    actual_value,actual_mm=exact(tuple(sources.index(s)for s in chosen));global_ref["actual_schedule_utility_gain"]=actual_value-baseu

    pad=st(rows,"dose_padding");req(len(pad)==1,"one actual physical dose padding receipt");pad=pad[0]
    omitted=[min(sources[i]for i in pool if i not in ids)for pool in pools]if quota==5 else []
    req(sel[0]["padding"]==omitted==[r["source"]for r in pad["records"]]and pad["teacher_ticks"]==10*dose7 and pad["sensory_ticks"]==120-10*dose7 and pad["clock"]==1200 and pad["projector_sha"]==anchors[-1]["projector_sha"]and pad["fact_counts"]==anchors[-1]["fact_counts"]and pad["sidecar"]==anchors[-1]["sidecar"],"exact teacher vs input-only sensory budget")
    for ix,r in enumerate(pad["records"]):
        req(r["start"]==teacher_ticks+10*ix+1 and r["end"]==teacher_ticks+10*(ix+1)and tuple(arr(r["input"]).shape)==(64,),"actual sensory input vector and physical clock")

    req(chosen==sel[0]["chosen"]==t["chosen"]==waves[-1]["lessons"]==[w["source"]for w in wr[-dose7:]],"exact independent actual selection and rehearsal schedule")
    panels=[r for r in st(rows,"panel")if not r["tag"].startswith("training_probe-")];p={(r["tag"],r["key"]):r for r in panels}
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
    baseline.update(canon(riskrec["risk"]));baseline.update(canon(proposal));baseline.update(canon(full))
    def stats(tag):
        return dict(old=sum(exact[tag,k]for k in old),new=sum(exact[tag,k]for k in new),all=sum(exact[tag,k]for k in old+new),retained_A=sum(exact["A",k]and exact[tag,k]for k in old),retained_B_old=sum(exact["B",k]and exact[tag,k]for k in old),retained_B_new=sum(exact["B",k]and exact[tag,k]for k in new),old_recovered_from_B=sum(not exact["B",k]and exact[tag,k]for k in old),new_recovered_from_B=sum(not exact["B",k]and exact[tag,k]for k in new),eventful=sum(bool(p[tag,k]["ranks"]and p[tag,k]["ranks"][0]["eventful"])for k in old+new),learned_EOS=sum(bool(p[tag,k]["actual"]["learned_eos"])for k in old+new))
    req(sum(exact["A",k]for k in old)==t["A_exact"]and stats("B")==t["B"]and stats("rehearsal")==t["final"],"actual independent retained and new held metrics")
    selected_held=["held-"+sid.split("-",1)[1].rsplit("-",1)[0]for sid in chosen]
    return dict(status="INDEPENDENT_Y151_GLOBAL_ORDER_REHEARSAL_AUDIT_PASS",full_reference=full_reference,shortlist_reference=reference,full_evaluated=evaluated,full_screened=full["screened"],full_w_sha=riskrec["projector_sha"],seed=t["seed"],arm=arm,actual_acquisitions=captures,actual_rehearsals=dose7,global_reference=global_ref,physical_ticks=1200,sensory_ticks=120-10*dose7,independent_utility=reference_metrics,selected_B_wrong=sum(not exact["B",k]for k in selected_held),A_exact=t["A_exact"],B=t["B"],final=t["final"],chosen=chosen,baseline_evidence_sha=baseline.hexdigest(),training_ticks=t["train_ticks"],held_eval_ticks=sum(r["actual"]["physical_ticks"]for r in panels),typed_arrays=sum(b.check_nested(r)for r in rows),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
