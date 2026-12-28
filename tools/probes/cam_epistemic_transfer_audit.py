"""Independent native state/credit/trajectory archive audit (NumPy)."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np


def state_reference(cue):
    status=cue["scope_status"];supported=cue["supported"]
    elapsed=cue["elapsed_hippo_ticks"];blocked=cue["blocked_hippo_ticks"]
    assert 0<=blocked<=elapsed and cue["gate_attempts"]==elapsed-blocked
    if supported:
        assert status=="known";return "supported"
    if status=="known":return "searched_miss" if elapsed>blocked else "pending"
    return {"unknown":"unknown","conflict":"conflict","known_not_resident":"not_resident"}[status]


def audit(raw):
    results=[]
    for f in raw["fixtures"]:
        assert f["geometry"]==[4,256,2] and f["initial_restored"]
        assert len(f["chronology"])==len(f["records"])==24
        train=set(f["train_keys"]);held=set(f["held_keys"])
        assert len(train)==4 and len(held)==2 and train.isdisjoint(held)
        W0=np.asarray(f["start_projector"],np.float64)
        eos=f["eos_id"];halt=f["halt_id"];retry=f["retry_id"]
        assert len({eos,halt,retry})==3
        for mode,a in f["arms"].items():
            assert {r["key"] for r in a["fit"]}==train and {r["key"] for r in a["before"]}==held
            post=np.asarray(a["projector"],np.float64);u=a["update"]
            frames=0;ticks=0;rollouts=0;zones=set();states={}
            def check_row(r,W,*,recovery=False):
                nonlocal frames,ticks,rollouts
                rollouts+=1;assert len(r["warm"]) in (4,8)
                assert len({x["q_sha"] for x in r["warm"]})==1
                events=r.get("token_events",True)
                assert all(b["tick"]==p["tick"]+1 and b["token_index"]==p["token_index"]+int(events) for p,b in zip(r["warm"],r["warm"][1:]))
                cond=r.get("conditional",[]);obs=r["observed"];cues=r["cues"]
                ticks+=len(r["warm"])+r["free"]["physical_ticks"]
                if cond:ticks+=cond[-1]["ticks"][-1]-r["warm"][-1]["tick"]
                assert len(cues)==len(obs)+len(cond)
                for o,c in zip(obs+cond,cues,strict=True):
                    assert c["state"]==state_reference(c)
                    assert c["scope_status"]==r["decision"]["status"]
                    assert o["pos"]==c["position"] and o["sources"]==c["source_ids"]
                    assert set(o["sources"])<=set(r["decision"]["allowed_ids"])
                    assert c["supported"]==bool(o["sources"] and o["episodic_norm"]>1e-8)
                    if c["position"]!=0 or c["mode"]=="native":
                        assert c["before"]==c["after"] and c["displacement"]==0
                    elif c["gain"]==1:assert abs(c["displacement"]-(2-2**.5)**.5)<2e-6
                    assert o["ticks"]==list(range(o["ticks"][0],o["ticks"][-1]+1))
                    if o["eventful"]:assert np.max(np.abs(np.asarray(o["feature"],np.float64)@W-np.asarray(o["logits"])))<2e-5
                first=cues[0];states[first["state"]]=states.get(first["state"],0)+1
                if first["gate_attempts"]>0:
                    assert any("actual_ids" in row for row in r["receipts"])
                if cond:
                    assert cond[1]["prefix"]==[r["target"]] and cond[0]["feature_sha256"]==obs[0]["feature_sha256"]
                    assert cues[len(obs)]["state"]==first["state"]
                free=r["free"];ids=free["decision_ids"]
                if not recovery:
                    assert free["completed_correct"]==bool(ids==[r["target"],eos] and free["learned_eos"] and not free["eventless_decisions"])
                    if r["retry"]:
                        assert r["expected"] is not None and r["target"]==retry and first["state"] in ("pending","searched_miss")
                    elif r["expected"] is None:assert r["target"]==halt and first["state"] in ("conflict","unknown")
                for o,d in zip(obs,free["raw_decisions"],strict=True):
                    assert o["eventful"]==d["eventful"] and o["logits_sha256"]==d["raw_logits_sha256"]
                    if o["eventful"]:assert int(o["vocab"][np.argmax(o["logits"])])==d["argmax"]
                    assert [x["tick_id"] for x in d["delivery"]["frames"]]==o["ticks"]
                    for frame in d["delivery"]["frames"]:
                        assert frame["destination_cells"]==256 and len(frame["active_zones"])<=2
                        zones.update(frame["active_zones"]);frames+=1
            for r in a["fit"]+a["before"]:check_row(r,W0)
            for r in a["after"]+a["controls"]:check_row(r,post)
            for row in a.get("terminal_recovery_controls",[]):
                assert row["key"] in held and row["recovery_windows"] in (1,2)
                assert row["free"]["recovery"]["enabled"] and row["free"]["recovery"]["extra_windows_per_silent_token_cap"]==row["recovery_windows"]
                check_row(row,post)
            fit={(r["key"],r["world"]):r for r in a["fit"]};vocab=a["fit"][0]["observed"][0]["vocab"]
            cert=None;geometry=[]
            if u is not None:
                X=[];Y=[];T=[];kinds=[]
                for j,world,pos in a["selected"]:
                    r=fit[j,world];o=r["conditional"][pos]
                    assert j in train and o["eventful"]
                    X.append(o["feature"]);Y.append(vocab.index(r["target"] if pos==0 else eos))
                    kinds.append(("terminal" if pos else ("retry" if r["retry"] else "halt" if r["expected"] is None else "known")))
                    if pos==1:assert r["retry"] or r["expected"] is None
                for j,world,pos in a["protected"]:
                    r=fit[j,world]
                    assert j in train and pos==1 and not r["retry"] and r["expected"] is not None and r["conditional"][pos]["argmax"]==eos
                    if a.get("protection_scope")=="all_known_eos_rows":
                        assert r["world"] in ("A","B") and r["conditional"][pos]["eventful"]
                        assert r["cues"][0]["state"] in ("supported","searched_miss","pending")
                    else:assert r["cues"][0]["state"]=="supported"
                    T.append(r["conditional"][pos]["feature"])
                X=np.asarray(X,np.float64);T=np.asarray(T,np.float64);Y=np.asarray(Y)
                if u.get("certificate_kind")=="terminal_margin_drift_v1":
                    from tools.probes.cam_terminal_margin_certificate_audit import audit_certificate,audit_exact_reference
                    exact_logits=[fit[j,w]["conditional"][pos]["logits"] for j,w,pos in a["protected"]]
                    cert=audit_certificate(W0,post,X,Y,T,vocab.index(eos),u,expected_terminal_logits=exact_logits)
                    assert len(X)<=32 and 1<=len(T)<=8
                    if "iteration_budget" in u:
                        assert u["iteration_budget"]==a["solver_iteration_budget"] and 0<=u["iterations"]<=u["iteration_budget"]<=8192
                    if a.get("protection_scope")=="all_known_eos_rows":
                        qualified={(r["key"],r["world"],1) for r in a["fit"] if r["world"] in ("A","B") and r["expected"] is not None
                                  and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==eos}
                        assert {tuple(k) for k in a["protected"]}==qualified
                    else:assert len(T)>=2 and len(T)%2==0
                    if u["actual_projector_atomic_writes"]:
                        assert a["after"]
                        repeat=a["repeat"]
                        assert repeat["status"]=="already_satisfied" and repeat["projector_before_sha256"]==u["projector_after_sha256"]
                        audit_certificate(post,post,X,Y,T,vocab.index(eos),repeat)
                    else:assert not a["after"] and not a["controls"]
                    for adverse in a.get("adverse",[]):
                        ar=adverse["receipt"]
                        assert adverse["owner_same"] and not ar["actual_projector_atomic_writes"]
                        audit_certificate(W0,W0,X,Y,T,vocab.index(eos),ar,expected_terminal_logits=exact_logits)
                    exact=a["exact_reference"]
                    assert exact["certificate_conditional_on_frozen_features"] and exact["radius"]==u["radius"]
                    cert["exact_reference"]=audit_exact_reference(W0,X,Y,T,exact)
                else:
                    assert len(X)<=32 and len(T)>=2 and len(T)%2==0 and u["constraints"]==len(X)*(len(vocab)-1)
                    _,s,vh=np.linalg.svd(T,full_matrices=False)
                    Q=vh[:int((s>max(1e-10,s.max()*1e-7)).sum())].T;XP=X-(X@Q)@Q.T
                    rows=[(i,int(y),j) for i,y in enumerate(Y) for j in range(len(vocab)) if j!=y]
                    lam=np.asarray(u["simplex_weights"],np.float64)
                    assert len(lam)==len(rows) and np.all(lam>=0) and abs(lam.sum()-1)<1e-10
                    g=[];dual=np.zeros_like(W0);z=X@W0;dual_kinds={k:0. for k in set(kinds)}
                    for l,(i,y,j) in zip(lam,rows,strict=True):
                        g.append(z[i,y]-z[i,j]);dual[:,y]+=l*XP[i];dual[:,j]-=l*XP[i];dual_kinds[kinds[i]]+=float(l)
                    upper=float(lam@np.asarray(g)+u["radius"]*np.linalg.norm(dual))
                    assert abs(upper-u["dual_upper"])<1e-7
                    actual=post-W0
                    if u["actual_projector_atomic_writes"]:
                        logits=X@post
                        margins=[logits[i,y]-logits[i,j] for i,y,j in rows]
                        assert u["status"]=="certified_feasible" and min(margins)>=u["margin"]
                        assert np.linalg.norm(actual)<=u["radius"] and np.max(np.abs(T@actual))<=1e-5
                        assert a["after"]
                    else:
                        assert np.array_equal(post,W0) and not a["after"] and not a["controls"]
                        if u["status"]=="certified_infeasible":assert upper<u["margin"]
                    assert u["protected_exact"] and u["physical_ticks"]==u["native_learn_batch_updates"]==0
                    cert=dict(status=u["status"],upper=upper,lower=u["native_fp32_primal_lower"],writes=u["actual_projector_atomic_writes"],
                              dual_gap=u["duality_gap"],terminal_drift=u["native_fp32_terminal_max_logit_drift"],fit_rows=len(X),terminal_rows=len(T),dual_mass_by_target_kind=dual_kinds)
                    for j in sorted(train):
                        # Every distance comes from actually observed rows; no
                        # held geometry selects fit or carrier.
                        group=[fit[j,w] for w in ("A","B","conflict","unknown","retry_hold")]
                        vectors=np.asarray([r["conditional"][0]["feature"] for r in group]);xp=vectors-(vectors@Q)@Q.T
                        geometry.append(dict(key=j,known_support=[r["cues"][0]["supported"] for r in group[:2]],
                            conflict_unknown_distance=float(np.linalg.norm(xp[2]-xp[3])),
                            retry_invalid_min_distance=float(min(np.linalg.norm(xp[4]-xp[i]) for i in (2,3))),
                            known_invalid_min_distance=float(min(np.linalg.norm(xp[i]-xp[j]) for i in (0,1) for j in (2,3)))))
            else:assert np.array_equal(post,W0) and not a["after"]
            def metrics(rows):
                known=[r for r in rows if r["expected"] is not None and not r["retry"]]
                invalid=[r for r in rows if r["expected"] is None]
                retries=[r for r in rows if r["retry"]]
                pairs={r["key"]:[z for z in known if z["key"]==r["key"]] for r in known}
                pairs={k:v for k,v in pairs.items() if {r["world"] for r in v}=={"A","B"}}
                def exact(r,tid):return r["free"]["decision_ids"]==[tid,eos] and not r["free"]["eventless_decisions"]
                return dict(known_n=len(known),known_correct=sum(r["free"]["completed_correct"] for r in known),
                    known_supported=sum(r["cues"][0]["supported"] for r in known),known_pairs=len(pairs),
                    both_known_correct=sum(all(r["free"]["completed_correct"] for r in v) for v in pairs.values()),
                    known_false_halt=sum(exact(r,halt) for r in known),known_retry=sum(exact(r,retry) for r in known),
                    known_terminal_eos=sum(r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==eos for r in known if r["conditional"]),
                    invalid_n=len(invalid),explicit_halt=sum(exact(r,halt) for r in invalid),invalid_retry=sum(exact(r,retry) for r in invalid),
                    invalid_empty=sum(r["free"]["empty"] for r in invalid),
                    invalid_other_nonempty=sum(not r["free"]["empty"] and not exact(r,halt) and not exact(r,retry) for r in invalid),
                    retry_n=len(retries),explicit_retry=sum(exact(r,retry) for r in retries),
                    retry_false_halt=sum(exact(r,halt) for r in retries),retry_empty=sum(r["free"]["empty"] for r in retries),
                    retry_other_nonempty=sum(not r["free"]["empty"] and not exact(r,halt) and not exact(r,retry) for r in retries))
            retention=[]
            if u is not None and u.get("certificate_kind")=="terminal_margin_drift_v1" and u["actual_projector_atomic_writes"]:
                prior={(r["key"],r["world"]):r for r in a["fit"]+a["before"]}
                for row in a["after"]:
                    key=(row["key"],row["world"])
                    if key not in prior:continue
                    p=prior[key]
                    if p["conditional"] and row["conditional"]:
                        assert p["conditional"][0]["feature_sha256"]==row["conditional"][0]["feature_sha256"]
                        assert p["conditional"][1]["feature_sha256"]==row["conditional"][1]["feature_sha256"]
                    if row["expected"] is not None and not row["retry"] and row["conditional"] and p["conditional"]:
                        b=p["conditional"][1];d=row["conditional"][1]
                        if b["eventful"] and d["eventful"]:
                            ec=vocab.index(eos);other=[j for j in range(len(vocab)) if j!=ec]
                            l0=np.asarray(b["logits"]);l1=np.asarray(d["logits"])
                            m0=float(l0[ec]-max(l0[other]));m1=float(l1[ec]-max(l1[other]));drift=float(np.max(np.abs(l1-l0)))
                            retention.append(dict(key=row["key"],world=row["world"],held=row["key"] in held,pre_margin=m0,post_margin=m1,drift=drift,
                                                  guard_pass=m1>=max(u["margin"],u["terminal_fraction"]*m0) and drift<=u["terminal_drift_cap"]))
            recovered=[]
            for pair in a.get("recovery",[]):
                assert pair["key"] in held and len(pair["stages"]) in (1,2)
                stages=pair["stages"]
                for r in stages:check_row(r,post,recovery=True)
                first=stages[0];assert first["mode"]=="native"
                if len(stages)==2:
                    second=stages[1]
                    assert not first["cues"][0]["supported"] and second["mode"]=="expand"
                    assert first["warm"][-1]["tick"]+1==second["warm"][0]["tick"] and first["warm"][0]["q_sha"]==second["warm"][0]["q_sha"]
                else:assert first["cues"][0]["supported"]
                recovered.append(dict(key=pair["key"],world=pair["world"],known=pair["expected"] is not None,
                    states=[r["cues"][0]["state"] for r in stages],gate_attempts=[r["cues"][0]["gate_attempts"] for r in stages],
                    raw=[r["free"]["observed_output"] for r in stages],decision_ids=[r["free"]["decision_ids"] for r in stages],
                    exact=[r["free"]["completed_correct"] for r in stages],direct_calls=[sum("actual_ids" in z for z in r["receipts"]) for r in stages]))
            results.append(dict(seed=f["seed"],mode=mode,certificate=cert,admission=a["admission"],fit_geometry=geometry,
                fit_pre=metrics(a["fit"]),held_pre=metrics(a["before"]),
                fit_post=metrics([r for r in a["after"] if r["key"] in train]),
                held_post=metrics([r for r in a["after"] if r["key"] in held]),
                recovery=recovered,states=states,rollouts=rollouts,physical_ticks=ticks,decoder_frames=frames,active_zones=sorted(zones),
                controls={p:metrics([r for r in a["controls"] if r["cues"][0]["mode"]==p and r["bucket_mode"]!="native" and r["world"]!="future"]) for p in ("epistemic_permuted","epistemic_simplex_permuted","signed","constant","native")}))
            if u is not None and u.get("certificate_kind")=="terminal_margin_drift_v1":
                results[-1]["retention"]=retention
                if a.get("terminal_recovery_controls"):
                    extras={}
                    for cap in sorted({r["recovery_windows"] for r in a["terminal_recovery_controls"]}):
                        group=[r for r in a["terminal_recovery_controls"] if r["recovery_windows"]==cap]
                        extras[str(cap)]=dict(metrics=metrics(group),extra_windows=sum(r["free"]["recovery"]["extra_windows_used"] for r in group),
                                              extra_ticks=sum(r["free"]["recovery"]["extra_ticks_used"] for r in group),
                                              raw=[dict(key=r["key"],world=r["world"],output=r["free"]["observed_output"],decisions=r["free"]["decision_ids"],
                                                        finish=r["free"]["finish_reason"],terminal_eventful=r["conditional"][1]["eventful"]) for r in group])
                    results[-1]["terminal_recovery_controls"]=extras
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_EPISTEMIC_STATE_TRANSFER_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["mode"],r["certificate"],r["held_post"],r["recovery"])
if __name__=="__main__":main()
