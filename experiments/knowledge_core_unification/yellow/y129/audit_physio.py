"""Independent actual natural SWR window selection and matched awake debt audit."""
import argparse,base64,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
torch.set_num_threads(1)
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y45_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr
def audit(path,allow_partial=False):
    H=hashlib.sha256();rows=[]
    with path.open("rb")as f:
        for l in f:H.update(l);rows.append(json.loads(l))
    start,t=rows[0],rows[-1];req(t["status"]=="COMPLETE"and start["seed"]==t["seed"] in (3491,3511) and start["arm"]==t["arm"]=="apical_sensory","actual known natural readiness owner")
    mode=start["arm"];sleep_ticks=t["physical_ticks"];wake=180+sleep_ticks;debt_ticks=t["postwake_train_ticks"];debt_status=t["debt_status"];partial=False
    req(0<sleep_ticks<=18432 and t["phase"]=="awake" and t["train_ticks"]==180 and t["postwake_physical_ticks"]==40 and t["clock"]==wake+40 and t["wake_ready_tick"]==wake and not t["natural_sleep_requested"]and t["apical_write_permitted"]and t["apical_updates"]==8,"actual matched postwake physical dose")
    wobs=st(rows,"wake_gate_observation");ready=st(rows,"wake_ready");g=st(rows,"postwake_gate")
    req(len(ready)==len(g)==1 and len(wobs)>0 and all(x["f_mod"]<=0 for x in wobs[:-1]) and wobs[-1]["f_mod"]>0 and wobs[-1]["tick"]==wake and ready[0]["tick"]==wake and ready[0]["f_mod"]==wobs[-1]["f_mod"] and g[0]["f_mod"]>0 and g[0]["clock"]==wake and g[0]["awake"] and g[0]["owner"]==st(rows,"postwake_debt")[0]["owner"],"first actual gate-positive awake tick and restored ownership")
    req(t["natural_wake"]==ready[0]["natural_wake"]==wobs[0]["natural_wake"],"actual natural wake connection")
    fore=st(rows,"wake_debt_forecast");req(len(fore)==1 and fore[0]["clock"]==wake and fore[0]["arm"]==mode,"one actual current full source forecast")
    gainfore=st(rows,"current_wake_gain_forecast");req(len(gainfore)==1 and gainfore[0]["clock"]==wake and gainfore[0]["arm"]==mode and gainfore[0]["f_mod"]==g[0]["f_mod"],"actual current wake gain forecast")
    selected=gainfore[0]["decision"]if mode=="current_guard"else fore[0]["decision"]
    req(selected==gainfore[0]["selected_decision"],"fixed selected forecast")
    paid=mode=="debt" or mode in ("historical_guard","current_guard")and selected["status"]=="PROPOSE_CURRENT_VALIDATION"
    req(debt_ticks==(40 if paid else 0)and debt_status==("APPLIED"if paid else "FORECAST_DEFERRED_SENSORY"if mode in ("historical_guard","current_guard")else "SENSORY_CONTROL"),"actual matched native teacher or sensory")
    z=st(rows,"sensory_control")
    if paid:req(not z,"no sensory in admitted debt")
    else:req(len(z)==1 and z[0]["start"]==wake+1 and z[0]["end"]==wake+40 and [x[0]for x in z[0]["values"]]==list(range(wake+1,wake+41)),"actual 40 sensory ticks")
    selection_mode="risk"
    cal=st(rows,"calibration_applied");req(len(cal)==1 and cal[0]["chemistry_state_unchanged"]and cal[0]["chemistry_before"]==cal[0]["chemistry_after"],"no chemistry state injection")
    before,after=cal[0]["previous"],cal[0]["current"];req([k for k in before if before[k]!=after[k]]==["sleep_recovery_multiplier"],"explicit known calibration only")
    blocks=st(rows,"physical_receipt");vals=np.concatenate([arr(r["values"])for r in blocks])
    req(len(blocks)==(sleep_ticks+127)//128 and vals.shape==(sleep_ticks,13)and np.array_equal(vals[:,0],np.arange(181,wake+1)),"complete same physical clock")
    for i,r in enumerate(blocks):req(r["start"]==181+128*i and r["end"]==min(wake,180+128*(i+1)),"actual contiguous block range")
    phase=vals[:,1];pc={k:int((phase==i).sum())for i,k in enumerate(("awake","nrem","rem"))}
    overlap=(phase==1)&(vals[:,3]>=.35)&(vals[:,4]<=.4)
    if not partial:req(pc==t["phase_ticks"]and overlap.sum()==t["actual_nrem_mean_zone_overlap"]and np.allclose(vals[:,9:].mean(0),t["mean_effective_load"],atol=1e-12,rtol=1e-12),"independent physical phase/gate/load")
    prev=0;changes=[]
    for v in vals:
        cur=int(v[1])
        if prev!=cur:changes.append(dict(stage="phase_transition",elapsed=int(v[0])-180,tick=int(v[0]),old=("awake","nrem","rem")[prev],new=("awake","nrem","rem")[cur]));prev=cur
    req(changes==st(rows,"phase_transition") and changes==t["phase_transitions"] and prev==0 and changes[-1]["new"]=="awake" and changes[-1]["tick"]==t["natural_wake"],"actual natural transitions")
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    wr,tr,credit=st(rows,"relation_ca3_write"),st(rows,"relation_native_trace"),st(rows,"native_pair_credit")
    training=st(rows,"training");req(len(training)==1+int(debt_ticks>0) and len(wr)==len(tr)==len(credit)==18+debt_ticks//10 and training[0]["physical_ticks"]==180 and (debt_ticks==0 or training[1]["physical_ticks"]==40 and training[1]["lessons"]==t["debt"]),"actual initial plus admitted awake source lessons")
    source_rows={};pair_ids=set();event_ids=set()
    for i,(w,r,c)in enumerate(zip(wr,tr,credit)):
        sid=w["source"];target=cases[sid]["response_ids"]+[50256]
        req(sid==r["source"]==c["lesson_id"].split("-",2)[2]and w["row"]==r["row"]and w["key"]==q.key(decl[sid],"q8")and r["actual_training_target_ids"]==target and r["fact_status"]=="QUALIFIED","original native source and trace")
        req(c["pair_id"]not in pair_ids and r["event_id"]not in event_ids and all(x["pair_id"]==c["pair_id"]and x["target_token_id"]==target[j]and x["prefix_ids"]==target[:j]for j,x in enumerate(c["actual"])),"actual source pair/capture unique")
        pair_ids.add(c["pair_id"]);event_ids.add(r["event_id"])
        if i<18:req(sid not in source_rows and w["admission"]=="APPEND","new acquired source row");source_rows[sid]=w["row"]
        else:req(sid in source_rows and w["row"]==source_rows[sid]and w["admission"]=="MERGE","postwake rehearsal source row unchanged")
    payloads=st(rows,"payload");req(len(payloads)==18 and set(p["source"]for p in payloads)==set(source_rows)and all(p["row"]==source_rows[p["source"]]and p["status"]=="pinned_actual_payload"for p in payloads),"actual source payload provenance")
    original_credit={c["lesson_id"].split("-",2)[2]:c for c in credit[:18]}
    for p in payloads:
        req(p["credit"]==original_credit[p["source"]]["actual"][-1]and data_sha256(torch.from_numpy(arr(p["query"]).copy()))==p["query_sha"],"actual native original source payload content")
    repin=st(rows,"trusted_evaluation_repin");req(len(repin)==1 and repin[0]["exact_restored_payloads"]==18,"trusted pre-sleep restore")
    # Independent reconstruct actual training-local utility before held pre.
    hist={};latest=None
    for r in rows:
        if r["stage"]=="utility_frozen":frozen=r;break
        if r["stage"]=="relation_token_result":latest=r
        elif r["stage"]=="margin_guard":
            sid=r["lesson_id"].split("-",2)[2];pos=0 if r["role"]=="ONSET"else 1
            req(latest["source"]==sid and latest["pos"]==pos and latest["eventful"],"actual scored source position")
            data=base64.b64decode(latest["score_f32_b64"],validate=True);req(len(data)==50257*4 and hashlib.sha256(data).hexdigest()==latest["score_f32_sha256"],"actual full native score bytes")
            e=-torch.softmax(torch.tensor(np.frombuffer(data,dtype=np.float32).copy()),dim=0);e[r["target"]]+=1.
            req(hashlib.sha256(e.numpy().tobytes()).hexdigest()==r["native_error_sha"],"independent exact native CE error")
            hist.setdefault(sid,{})[pos]=(arr(r["feature"]).astype(np.float64),arr(r["projected"]).astype(np.float64),r["gain"],e.numpy().astype(np.float64),r["target"])
    sources=sorted(hist);req(sources==frozen["sources"]and len(sources)==18 and all(0 in hist[s]and set(hist[s])<={0,1}for s in sources),"actual 18 source gradient pairs")
    missing=[]
    for sid in sources:
        for pos in (0,1):
            if pos not in hist[sid]:
                c=original_credit[sid];r=c["actual"][pos]
                req(pos==1 and r["loss_status"]=="eventless" and not r["mesh_event_available"],"actual absent scored STOP")
                missing.append(dict(source=sid,position=pos,pair_id=c["pair_id"],loss_status=r["loss_status"],mesh_event_available=r["mesh_event_available"]))
    inv=st(rows,"historical_position_inventory")
    req(len(inv)==1 and inv[0]["missing"]==missing and inv[0]["scored_positions"]==sum(len(v)for v in hist.values())and inv[0]["source_count"]==18,"exact partial history inventory")
    cand=[x["token"]for x in frozen["candidate_columns"]];M=np.stack([arr(x["weight"]).astype(np.float64)for x in frozen["candidate_columns"]],axis=1)
    X=np.stack([hist[s][0][0]for s in sources]);y=np.array([cand.index(hist[s][0][4])for s in sources]);S=X@M
    def margins(z):return np.array([v[k]-max(v[j]for j in range(len(v))if j!=k)for v,k in zip(z,y)])
    m=margins(S);floor=np.clip(m,0.,.05);R=np.logaddexp(0.,-m)
    req(np.max(np.abs(R-frozen["risk"]))<1e-10,"independent actual W risk")
    def utility(z):
        v=margins(z);return -sum(float(np.logaddexp(0.,-x))for x in v)-4*sum(max(float(f-x),0.)for x,f,b0 in zip(v,floor,m)if b0>0)
    perturb={};baseline=utility(S)
    for sid in sources:
        matrix=np.zeros_like(S)
        for pos in sorted(hist[sid]):
            _,z,g,e,_=hist[sid][pos]
            for i,xi in enumerate(X):matrix[i]+=float(xi@z)*g*e[cand]
        perturb[sid]=matrix
    window=st(rows,"native_window_selection");req(len(window)==1,"one actual native SWR window opportunity")
    w=window[0];req(w["phase"]=="nrem"and overlap[w["tick"]-181]and w["mode"]==selection_mode and w["k"]==4,"natural actual window gate")
    native=arr(w["native"]).astype(np.float64);native/=native.sum();errs=arr(w["errs"]);bindings=w["bindings"];k=w["k"];n=len(bindings);req(n==18 and set(bindings)==set(sources),"actual qualified full window inventory")
    # Independent forward/reverse index calculation using native float32 mean.
    windows=[]
    for seed in range(n):
        rev=w["direction"]=="reverse"or(w["direction"]=="auto"and seed>=k-1 and float(errs[seed])>1.25*float(torch.from_numpy(errs.copy()).mean()))
        windows.append([max(seed,min(n-1,k-1))-j for j in range(k)]if rev else [min(seed,max(0,n-k))+j for j in range(k)])
    req(windows==w["windows"],"independent native contiguous window geometry")
    vals0=[]
    for ix in windows:
        if selection_mode=="risk":v=sum(float(R[sources.index(bindings[i])])for i in ix)/k
        else:v=utility(S+sum((perturb[bindings[i]]for i in ix),np.zeros_like(S)))-baseline
        vals0.append(v)
    # Native window identity ties may be very close floating differences.
    v=np.asarray(w["proposal"]["utilities"]);req(np.max(np.abs(v-vals0))<1e-10,"independent native window utility")
    rank=np.array([1.+sum(r<u for r in v)+.5*(sum(r==u for r in v)-1)for u in v])
    weights=native*rank;used=.5*native+.5*weights/weights.sum();got=arr(w["used"])
    req(np.max(np.abs(got-used))<5e-8 and np.all(got>0),"native support-preserving priority mixture")
    state=torch.from_numpy(np.concatenate([arr(x)for x in w["rng_before_values"]]).copy())
    req(data_sha256(state)==w["rng_before"],"actual native RNG before one draw")
    gen=torch.Generator();gen.set_state(state);seed=int(torch.multinomial(torch.from_numpy(got.copy()),1,generator=gen))
    req(windows[seed]==w["selected"]and data_sha256(gen.get_state())==w["rng_after"],"independent exact native RNG draw and actual selected window")
    cb=st(rows,"actual_swr_callback");debt=[bindings[i]for i in w["selected"]]
    req(len(cb)==4 and debt==w["callbacks"]==[x["source"]for x in cb] and (partial or debt==t["debt"])and all(x["source_eligible"]and x["apical_write_permitted"]and x["apical_updates"]==2 and x["w_before"]!=x["w_after"]and x["trace_before"]==x["trace_after"]and x["native_resolved"]==x["row"]and x["registrations"]==[x["row"]]and x["resonance"]>=x["min_resonance"]for x in cb),"actual source callback and actual source-qualified native apical replay")
    rep=st(rows,"postwake_debt");req(len(rep)==1 and rep[0]["sources"]==debt and rep[0]["qualified_sources"]==18 and rep[0]["clock"]==wake,"trusted actual current postwake debt")
    p={(r["tag"],r["key"]):r for r in st(rows,"panel")if not r["tag"].startswith("training_probe-")};held=[k for k,v in cases.items()if v["split"]=="held_wrapper"]
    tags=("pre","post","debt");req(set(p)=={(tag,k)for tag in tags for k in held}and len(p)==len(tags)*18,"complete independent held inventory")
    exact={}
    for (tag,k),r in p.items():
        a=r["actual"];want=cases[k]["response_ids"]+[50256];v=a["decision_ids"]==want and a["learned_eos"]and a["eventless_decisions"]==0 and a["observed_output"].strip()==cases[k]["response"];req(v==r["exact"],"actual complete learned speech");exact[tag,k]=bool(v)
        for rk,rc,d in zip(r["ranks"],r["receipts"],a["raw_decisions"]):
            s=b.score(rk);req(rk["eventful"]==rc["eventful"]==d["eventful"],"native event")
            if rk["eventful"]:req(int(s.argmax())==rk["winner"]==rc["argmax"]==d["argmax"],"independent actual full vocab winner")
    result={tag:sum(exact[tag,k]for k in held)for tag in tags}
    req(result=={tag:t[tag+"_exact"]for tag in result}and sum(exact["pre",k]and exact["debt",k]for k in held)==t["retained"],"independent actual held outcome")
    return dict(status="INDEPENDENT_Y129_PHYSIOLOGY_PASS",debt_status=debt_status,seed=t["seed"],arm=mode,result=result,debt=debt,selected_native_seed=seed,actual_replay_tick=w["tick"],native_window_size=w["k"],qualified_sources=n,debt_train_ticks=debt_ticks,physical_ticks=sleep_ticks,postwake_physical_ticks=40,wake_ready_tick=wake,source_windows=len(windows),phase_ticks=pc,transitions=changes,raw_sha256=H.hexdigest(),raw_bytes=Path(path).stat().st_size,typed_arrays=sum(b.check_nested(r)for r in rows),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--allow-partial",action="store_true");a=p.parse_args();d=audit(a.raw,a.allow_partial)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
