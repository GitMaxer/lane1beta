"""Independent natural replay and same-owner source-scoped read isolation audit."""
import argparse,hashlib,importlib.util,json,math
from collections import Counter
from pathlib import Path
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
import torch
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y28_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,st,arr=b.req,b.st,b.arr
ARMS=("recovery_guarded",)

def audit(path):
    digest=hashlib.sha256();rows=[]
    with open(path,"rb")as f:
        for l in f:digest.update(l);rows.append(json.loads(l))
    start,t=rows[0],rows[-1];req(start["stage"]=="start"and t["stage"]=="terminal"and t["status"]=="COMPLETE"and start["seed"]==t["seed"]in (3461,3491,3511,3533),"complete physiological seed")
    arm=start["arm"];req(arm==t["arm"]in ARMS,"prospective matched arm")
    budget=start["physical_budget"];req(budget==t["physical_ticks"]==18432 and t["clock"]==180+budget and not t["natural_sleep_requested"],"actual fixed physical budget and no request")
    cal=st(rows,"calibration_applied");req(len(cal)==1 and cal[0]["tick"]==180 and cal[0]["chemistry_before"]==cal[0]["chemistry_after"] and cal[0]["chemistry_state_unchanged"],"exact unchanged chemistry state boundary")
    prior,current=cal[0]["previous"],cal[0]["current"];changed=[k for k in prior if prior[k]!=current[k]]
    req(changed==([]if arm=="default_observe"else["sleep_recovery_multiplier"])and current["sleep_recovery_multiplier"]==(start["calibration"]["default_recovery"]if arm=="default_observe"else start["calibration"]["calibrated_recovery"]),"single explicit parameter")
    wr,tr,credit=st(rows,"relation_ca3_write"),st(rows,"relation_native_trace"),st(rows,"native_pair_credit")
    req(len(wr)==len(tr)==len(credit)==18 and t["train_ticks"]==180 and t["rows_before"]==18,"actual Q8 acquisition")
    cases={r["key"]:r for r in start["cases"]};decl={d["source_id"]:d for d in start["source_declaration"]}
    by={}
    for w,r,c in zip(wr,tr,credit):
        sid=w["source"];req(sid==r["source"]==c["lesson_id"].split("-",2)[2]and w["row"]==r["row"]and w["key"]==q.key(decl[sid],"q8")and r["actual_training_target_ids"]==cases[sid]["response_ids"]+[50256],"native source/pair/trace")
        by[sid]=(w["row"],r["actual_training_target_ids"],c["actual"][-1],r["event_id"])
    payloads=st(rows,"payload");req(len(payloads)==18,"actual stored replay candidates")
    for p in payloads:
        row,target,cr,ev=by[p["source"]];req(p["row"]==row and p["status"]=="pinned_actual_payload"and p["actual_target"]==target and p["credit"]==cr and p["event_id"]==ev,"actual original acquired payload")
        v=arr(p["query"]);w=arr(p["row_vector"]);req(v.shape==w.shape==(64,)and data_sha256(torch.from_numpy(v.copy()))==p["query_sha"]and data_sha256(torch.from_numpy(w.copy()))==p["row_sha"],"actual row geometry bytes")
    stream=st(rows,"sensory_stream")[0];req(stream["cadence"]==5 and len(stream["sources"])==18 and [r["source"]for r in stream["sources"]]==[w["source"]for w in wr],"actual training-source sensory stream")
    for r in stream["sources"]:req(arr(r["vector"]).shape==(64,)and r["source"]in by,"native source only vector")
    blocks=st(rows,"physical_receipt");req(len(blocks)==144,"actual 128-tick native receipts")
    vals=np.concatenate([arr(r["values"])for r in blocks])
    req(vals.shape==(budget,13) and np.array_equal(vals[:,0],np.arange(181,181+budget)),"actual physical every-tick inventory")
    for i,r in enumerate(blocks):req(r["start"]==181+128*i and r["end"]==180+128*(i+1),"actual contiguous block range")
    phases=vals[:,1];req(np.all(np.isin(phases,(0,1,2)))and np.all((vals[:,2:9]>=0)&(vals[:,2:9]<=1))and np.all(vals[:,9:]>=0),"actual bounded physical scalar evidence")
    pc={name:int((phases==i).sum())for i,name in enumerate(("awake","nrem","rem"))}
    overlap=(phases==1)&(vals[:,3]>=.35)&(vals[:,4]<=.4)
    req(pc==t["phase_ticks"]and int(overlap.sum())==t["actual_nrem_mean_zone_overlap"],"independent native phase/gate tally")
    req(np.allclose(vals[:,9:].mean(0),t["mean_effective_load"],atol=1e-12,rtol=1e-12)and np.allclose(vals[-1024:,9:].mean(0),t["last1024_effective_load"],atol=1e-12,rtol=1e-12),"actual per-tick load means")
    maxpressure=float(vals[:,2].max());req(t["max_process_s"]>=maxpressure and t["max_process_s"]-maxpressure<1e-9,"actual maximum pressure")
    ps=st(rows,"physiology");req(ps[0]["elapsed"]==0 and ps[-1]["elapsed"]==budget and ps[-1]["tick"]==t["clock"] and ps[-1]["phase"]==t["phase"],"physical sample endpoint")
    req(all(r["tick"]==180+r["elapsed"] for r in ps) and all(a["elapsed"]<z["elapsed"]for a,z in zip(ps,ps[1:])), "actual sampled physical clock")
    for r in ps[1:]:
        v=vals[r["elapsed"]-1];req(v[0]==r["tick"]and v[1]==("awake","nrem","rem").index(r["phase"])and v[2]==r["process_s"]and v[4]==r["ach"],"sample and exact physical receipt join")
    observed_trans=st(rows,"phase_transition");computed=[]
    prev=("awake","nrem","rem").index(ps[0]["phase"])
    for v in vals:
        curr=int(v[1])
        if curr!=prev:
            computed.append(dict(stage="phase_transition",elapsed=int(v[0])-180,tick=int(v[0]),old=("awake","nrem","rem")[prev],new=("awake","nrem","rem")[curr]));prev=curr
    req(observed_trans==computed==t["phase_transitions"],"actual independent phase transition reconstruction")
    callbacks=st(rows,"actual_swr_callback");req(len(callbacks)==t["actual_swr_callbacks"] and Counter(r["status"]for r in callbacks)==t["callback_counts"],"actual callback receipts")
    repin=st(rows,"trusted_evaluation_repin")
    if repin:req(len(repin)==1 and repin[0]["exact_restored_payloads"]==18 and 0<=repin[0]["old_identity_matches"]<=18 and repin[0]["scope_sealed"],"actual trusted evaluation repin receipt")
    rev=st(rows,"revocation");req(len(rev)==int(arm=="recovery_revoked"),"explicit source revocation control")
    blocked=0;written=0
    for r in callbacks:
        v=vals[r["tick"]-181];req(r["phase"]=="nrem"and v[1]==1 and overlap[r["tick"]-181],"actual native mean-zone gate")
        if r["source"] in by:req(r["row"]==by[r["source"]][0]and r["trace_payload"]==by[r["source"]][1],"native source/current row identity")
        allowed=arm in ("recovery_guarded","recovery_revoked")and r["status"]=="qualified_current_source"and r["native_resolved"]==r["row"]
        req(allowed==r["apical_write_permitted"]and r["trace_before"]==r["trace_after"],"actual scoped language replay and unchanged native trace")
        if allowed:
            req(all(x==r["row"]for x in r["registrations"]),"exact native registration row")
            if r["apical_updates"]>0:req(r["w_before"]!=r["w_after"],"actual updated SWR weights")
            written+=r["apical_updates"]
        else:
            req(r["w_before"]==r["w_after"]and not r["registrations"]and r["apical_updates"]==0,"blocked replay has no language write")
        if rev and r["source"]==rev[0]["source"]:req(not allowed and r["status"]=="stale_event_row","revoked native source callback denied");blocked+=1
    req(written==t["apical_updates"],"actual native apical write count")
    panel={(r["tag"],r["key"]):r for r in st(rows,"panel")};held=[k for k,v in cases.items()if v["split"]=="held_wrapper"]
    tags=["pre","post","fallback_all","scoped_apical","source_only","source_sham","bounded_source","bounded_sham","bounded_opposite","full_swr_ablation","stock_repeat"] if t["post_exact"]is not None else ["pre"]
    req(set(panel)=={(tag,k)for tag in tags for k in held}and len(panel)==len(st(rows,"panel")),"actual held panel inventory")
    exact={}
    for (tag,k),r in panel.items():
        actual=r["actual"];want=cases[k]["response_ids"]+[50256]
        val=actual["decision_ids"]==want and actual["learned_eos"]and actual["eventless_decisions"]==0 and actual["observed_output"].strip()==cases[k]["response"]
        req(r["exact"]==val,"independent actual complete output")
        exact[tag,k]=val
        for rk,rc,d in zip(r["ranks"],r["receipts"],actual["raw_decisions"]):
            s=b.score(rk);req(rk["eventful"]==rc["eventful"]==d["eventful"],"actual native event")
            if rk["eventful"]:req(int(s.argmax())==rk["winner"]==rc["argmax"]==d["argmax"],"independent full vocabulary winner")
    req(sum(exact["pre",k]for k in held)==t["pre_exact"],"actual baseline exact")
    if "post"in tags:req(t["phase"]=="awake"and sum(exact["post",k]for k in held)==t["post_exact"]and sum(exact["pre",k]and exact["post",k]for k in held)==t["retained"],"actual naturally awake output and retention")
    req("post"in tags,"actual natural wake required for same-owner isolation")
    marker=st(rows,"read_isolation_anchor");req(len(marker)==1 and marker[0]["clock"]==t["clock"]and marker[0]["owner"]==t["owner_after"],"same actual native postwake owner")
    replayed={r["row"]:r["source"]for r in callbacks if r["apical_updates"]>0};req(len(replayed)==4 and marker[0]["replayed"]=={str(k):v for k,v in replayed.items()},"actual native successful replay marker only")
    base=st(rows,"apical_delta_base");req(len(base)==1,"actual apical initial weight receipt");base=base[0]
    shape=tuple(base["shape"]);req(len(shape)==2 and shape[0]==8192 and 0<shape[1]<=4096 and 0<len(base["vocab"])<=shape[1],"bounded actual native apical shape")
    def chunks(v,ncols):
        return np.concatenate([arr(x)for x in v],axis=0)if v else np.empty((0,ncols),np.float32)
    def h(v):return data_sha256(torch.from_numpy(np.ascontiguousarray(v)))
    initial=np.zeros(shape,np.float32);ix=np.array(base["rows"],dtype=int)
    req(len(ix)==len(set(ix))and np.all((0<=ix)&(ix<shape[0])),"unique actual base rows")
    initial[ix]=chunks(base["values"],shape[1]);req(h(initial)==base["weight_sha"],"independent exact native initial W")
    W=initial.copy();delta={}
    receipts=st(rows,"apical_delta_capture")
    written_callbacks=[r for r in callbacks if r["apical_write_permitted"]]
    req(len(receipts)==len(written_callbacks),"actual native callback/delta join")
    for d,cb in zip(receipts,written_callbacks):
        req((d["tick"],d["source"],d["row"],d["w_before"],d["w_after"])==(cb["tick"],cb["source"],cb["row"],cb["w_before"],cb["w_after"])and h(W)==d["w_before"],"exact whole native matrix before actual callback")
        ix=np.array(d["rows"],dtype=int);req(len(ix)==len(set(ix))and np.all((0<=ix)&(ix<shape[0])),"unique actual changed matrix rows")
        before=chunks(d["before"],shape[1]);after=chunks(d["after"],shape[1]);req(np.array_equal(W[ix],before)and before.shape==after.shape==(len(ix),shape[1])and np.all((before!=after).any(axis=1)),"actual represented sparse local before/after")
        W[ix]=after;req(h(W)==d["w_after"],"independent exact whole native matrix after actual callback")
        if len(ix):delta.setdefault(d["row"],np.zeros(shape,np.float64))[ix]+=after.astype(np.float64)-before.astype(np.float64)
    fin=st(rows,"apical_delta_final");req(len(fin)==1,"actual final attribution receipt");fin=fin[0]
    req(set(delta)==set(replayed)and np.array_equal((initial.astype(np.float64)+sum(delta.values())).astype(np.float32),W)and h(W)==marker[0]["weight_sha"]==fin["global_sha"],"independent exact global FP32 telescoping reconstruction")
    norms={r:float(np.linalg.norm(d))for r,d in delta.items()};order=sorted(replayed);sham={r:order[(i+1)%len(order)]for i,r in enumerate(order)}
    req(fin["sham"]=={str(k):v for k,v in sham.items()}and all(abs(norms[int(k)]-v)<1e-10 for k,v in fin["row_norms"].items()),"independent source sham and source delta norms")
    checks=0
    for r in st(rows,"read_isolation_gate"):
        req(r["mode"]in ("fallback_all","scoped_apical","source_only","source_sham","bounded_source","bounded_sham","bounded_opposite")and not r["target_input"] and r["learned_context_allowed"]==(r["mode"]in ("scoped_apical","source_only","source_sham","bounded_source","bounded_sham","bounded_opposite")and r["eligible"])and (not r["eligible"]or r["row"]in replayed),"source-current replay marker gating")
        if not r["learned_context_allowed"]:req(not r["actual_result_nonempty"],"native trace fallback used")
        if r["mode"] in ("source_only","source_sham","bounded_source","bounded_sham","bounded_opposite")and r["eligible"]:
            row=r["row"];donor=sham[row]if r["mode"]=="source_sham"else row;scale=norms[row]/norms[donor]if r["mode"]=="source_sham"else 1.
            req(donor==r["donor"]and abs(scale-r["scale"])<1e-12,"source attribution donor identity and equal dose control")
            # Matrix FP32 multiply with exact recorded norm scale; use independent sum of row contributions.
            derived=(initial.astype(np.float64)+r["scale"]*delta[donor]).astype(np.float32);req(h(derived)==r["matrix_sha"],"actual represented source-derived matrix")
            code=chunks(r["code"],1).reshape(-1);score=arr(r["score"]);nonzero=np.flatnonzero(code)
            pred=r["gain"]*(code[nonzero].astype(np.float64)@derived[nonzero,:len(base["vocab"])].astype(np.float64))
            req(score.shape==pred.shape and np.max(np.abs(pred-score))<2e-6,"independent actual learned context score")
            checks+=1
        else:req(r["donor"]is None and r["score"]is None and r["code"]is None,"no other source score injection")
    # Detached direct entropy/rotation check on actual native score/cue
    # receipts; do not re-use donor transport implementation.
    bounded=st(rows,"bounded_apical_transport");gated=[r for r in st(rows,"read_isolation_gate")if r["mode"].startswith("bounded_")and r["eligible"]]
    req(len(bounded)==len(gated)>0,"one actual learned replay score per bounded native transform")
    angles=[];geom_checks=0
    for r,g0 in zip(bounded,gated):
        req(r["mode"]==g0["mode"]and r["source"]==g0["source"]and r["row"]==g0["row"]and r["clock"]==g0["tick"]and r["actual_score"]["sha256"]==g0["score"]["sha256"]and not r["target_input"]and not r["execution_permitted"],"actual score context/source join")
        cue=arr(r["source_cue"]);unit=arr(r["unit_cue"]);v=arr(r["native_replay_context"]);out=arr(r["actual_output"]);score=arr(r["actual_score"]).astype(np.float64)
        act=panel[r["mode"],r["source"]];cues=[q["cue_sha"]for q in act["scoped"]if q["stage"]=="relation_apical_cue"and q["cue_sha"]is not None]
        req(data_sha256(torch.from_numpy(cue.copy()))in cues,"actual recorded native fallback cue join")

        req(np.max(np.abs(unit-cue/np.linalg.norm(cue)))<2e-6,"native original fallback cue normalization")
        if not np.linalg.norm(v):req(np.array_equal(out,v)and r["status"]=="native_flat_fallback","exact native flat fallback");continue
        p=np.exp(score-score.max());p/=p.sum();cf=0. if np.all(score==score[0])else float(np.clip(1+np.sum(p[p>0]*np.log(p[p>0]))/np.log(len(p)),0,1))
        x=unit.astype(float);n=np.linalg.norm(x);u=x/n;z=v.astype(float)/np.linalg.norm(v);dot=float(np.clip(u@z,-1,1));t=z-dot*u;nt=np.linalg.norm(t);theta=float(np.arctan2(nt,dot));budget=min(.35,cf*theta)
        if cf==0 or nt<=1e-12 or budget<=0:expected=unit
        else:
            t/=nt
            if r["mode"]=="bounded_opposite":t=-t
            elif r["mode"]=="bounded_sham":
                for i in np.argsort(np.abs(u),kind="stable"):
                    h=np.eye(64)[i];h=h-(h@u)*u-(h@t)*t;hn=np.linalg.norm(h)
                    if hn>1e-10:t=h/hn;break
            expected=(n*(np.cos(budget)*u+np.sin(budget)*t)).astype(unit.dtype)
        req(np.max(np.abs(expected-out))<2e-7 and abs(cf-r["confidence"])<1e-10 and r["actual_angle"]<=.350001,"bounded actual confidence geometry")
        angles.append(r["actual_angle"]);geom_checks+=1
    fields=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
    req(all(all(panel["post",k][f]==panel["stock_repeat",k][f]for f in fields)for k in held),"exact repeated stock")
    groups={}
    for k in held:
        selected=[e["row"]for e in panel["post",k]["scoped"]if e["stage"]=="relation_selected"and e["authority"]]
        groups[k]=bool(selected and selected[0]in replayed)
    result={}
    for tag in tags[1:]:
        result[tag]=dict(exact=sum(exact[tag,k]for k in held),replayed_exact=sum(exact[tag,k]for k in held if groups[k]),nonreplayed_exact=sum(exact[tag,k]for k in held if not groups[k]),eventful=sum(bool(panel[tag,k]["ranks"]and panel[tag,k]["ranks"][0]["eventful"])for k in held))
    nonreplayed=[k for k in held if not groups[k]]
    scope_parity=sum(all(panel["fallback_all",k][f]==panel["scoped_apical",k][f]for f in fields)for k in nonreplayed)
    source_parity={tag:sum(all(panel["fallback_all",k][f]==panel[tag,k][f]for f in fields)for k in nonreplayed)for tag in ("source_only","source_sham","bounded_source","bounded_sham","bounded_opposite")}
    req(all(n==len(nonreplayed)for n in source_parity.values()),"exact nonreplayed parity for both attribution arms")
    # Wave9 observed small raw directions may quantize to the same native
    # encoding. Report exact actual first transported/decoder/score
    # differences, not just geometric angle.
    def onset_transport(tag,k):
        v=[x for x in panel[tag,k]["scoped"]if x["stage"]=="relation_token_transport"and x["pos"]==0]
        req(len(v)==1,"one actual onset transport");return v[0]
    replay_keys=[k for k in held if groups[k]]
    physical_first={}
    for tag in ("source_only","bounded_source","bounded_sham","bounded_opposite"):
        pairs=[(onset_transport("fallback_all",k),onset_transport(tag,k))for k in replay_keys]
        physical_first[tag]=dict(n=len(pairs),native_mesh_diff=sum(a["native_mesh_sha"]!=b0["native_mesh_sha"]for a,b0 in pairs),transmitted_diff=sum(a["actual_transmitted_sha"]!=b0["actual_transmitted_sha"]for a,b0 in pairs),decoder_feature_diff=sum(panel["fallback_all",k]["ranks"][0]["feature_sha256"]!=panel[tag,k]["ranks"][0]["feature_sha256"]for k in replay_keys),score_diff=sum(panel["fallback_all",k]["ranks"][0]["score_f32_sha256"]!=panel[tag,k]["ranks"][0]["score_f32_sha256"]for k in replay_keys))
    paired_angles=[]
    for k in replay_keys:
        records={}
        for tag in ("bounded_source","bounded_sham","bounded_opposite"):
            clock0=onset_transport(tag,k)["clock_before"]
            z=[r for r in bounded if r["mode"]==tag and r["source"]==k and r["clock"]==clock0]
            if len(z)==1:records[tag]=z[0]
        if len(records)==3:
            a,b0,c=[records[tag]for tag in ("bounded_source","bounded_sham","bounded_opposite")]
            req(a["source_cue"]["sha256"]==b0["source_cue"]["sha256"]==c["source_cue"]["sha256"] and a["actual_score"]["sha256"]==b0["actual_score"]["sha256"]==c["actual_score"]["sha256"],"matched actual ONSET cue and learned scores")
            req(max(abs(a["actual_angle"]-b0["actual_angle"]),abs(a["actual_angle"]-c["actual_angle"]))<2e-6,"matched represented native angle")
            paired_angles.append(k)

    full_ablate_score_parity=sum(panel["fallback_all",k]["ranks"]==panel["full_swr_ablation",k]["ranks"]for k in held)
    return dict(status="INDEPENDENT_Y62_BOUNDED_APICAL_PASS",bounded_geometry_checks=geom_checks,bounded_angle_max=max(angles,default=0.),physical_first=physical_first,actual_matched_ONSET_angles=paired_angles,read_isolation=result,source_attribution_score_checks=checks,source_nonreplayed_parity=source_parity,actual_changed_rows=sum(len(d["rows"])for d in receipts),nonreplayed_scope_exact_pairs=scope_parity,nonreplayed_cases=len(nonreplayed),fallback_full_ablate_rank_pairs=full_ablate_score_parity,swr_poles=marker[0]["swr_poles"],seed=t["seed"],arm=arm,budget=budget,training_ticks=180,actual_callbacks=len(callbacks),apical_updates=written,revoked_callbacks_blocked=blocked,trusted_repin=bool(repin),phase_ticks=pc,transitions=observed_trans,final_phase=t["phase"],actual_gate_overlap=int(overlap.sum()),pre_exact=t["pre_exact"],post_exact=t["post_exact"],retained=t["retained"],final_mean_atp=float(vals[-1,5]),min_sleep_mean_atp=float(vals[phases==1,5].min())if pc["nrem"]else None,max_allostatic_drive=float(vals[:,8].max()),row_bank_exact=stream["row_digest"]==t["row_digest_after"],trace_exact=stream["trace_digest"]==t["trace_digest_after"],typed_arrays=sum(b.check_nested(r)for r in rows),raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=audit(a.raw)
    with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
