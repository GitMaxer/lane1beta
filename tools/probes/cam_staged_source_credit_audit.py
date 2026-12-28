"""Independent audit of actual bounded staged-source credit and TRAIN-only veto."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from tools.probes.cam_post_token_recovery_audit import audit_train,audit_stage
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner,ARMS
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from ziwago.organism.trainer_handoff import data_sha256

WORLD=("A","B","unknown","conflict","future","pending")
TRAIN=(0,1,2,3);HELD=(4,5)

def capture(rows,W,keys,eos,next_id,halt,anchor,source,train=False,worlds=WORLD):
    names=("eligible_phase_aligned",) if train else ARMS
    assert [(r["key"],r["world"]) for r in rows]==[(j,w) for j in keys for w in worlds]
    W=np.asarray(W,np.float32);cost=dict(trials=0,rollouts=0,physical_ticks=0,frames=0,extra_windows=0,extra_ticks=0)
    diagnosed=[]
    for r in rows:
        assert set(r["arms"])==set(r["observed"])==set(names)
        for name in names:
            a=r["arms"][name];obs=r["observed"][name];cost["trials"]+=1
            assert a["source_sha256"]==source and a["anchor"]==anchor and a["state_restored"] and a["staged_decoder_rollback"] and not a["execution_permitted"]
            assert a["eos_id"]==eos and a["next_token_id"]==next_id and a["recovery_windows"]==1
            assert a["first_events"] is (r["world"] not in ("pending","pending_B","pending_C"))
            first=a["first"];second=a["second"];cue=first["cues"][0];dec=first["decision"]
            expect_eligible=bool(dec["status"]==cue["scope_status"]=="known" and dec["allowed_ids"] and not cue["supported"]
                and cue["state"] in ("pending","searched_miss") and ((cue["state"]=="pending")==(cue["gate_attempts"]==0)==(cue["actual_direct_calls_at_cue"]==0)))
            ff=first["free"];exact=ff["decision_ids"]==[next_id,eos] and ff["learned_eos"] and ff["eventless_decisions"]==0
            wanted={"none_fixed":False,"learned_phase_aligned":exact and expect_eligible,"eligible_phase_aligned":expect_eligible}[name]
            assert a["disposition"]["eligible_incomplete"] is expect_eligible and a["disposition"]["raw_exact_action"] is exact
            assert a["disposition"]["admitted"] is wanted and bool(second)==wanted and a["actual_retry_count"]==int(wanted)
            assert a["disposition"]["false_trip"] is (exact and not expect_eligible) and a["disposition"]["missed_action"] is (expect_eligible and not exact)
            assert len(first["warm"])==4 and first["mode"]=="native"
            if second:
                assert second["mode"]=="expand" and second["anchor_before"]==first["anchor_after"] and second["decision"]==dec and second["query_identity"]==first["query_identity"]
                assert second["warm"][0]["q_sha"]==first["warm"][0]["q_sha"] and second["warm"][0]["tick"]==first["warm"][-1]["tick"]+1
                assert 1<=len(second["warm"])<=8
                if second["stop_reason"]=="next_native_gate":
                    assert second["warm"][-1]["next_gate_ready"] and not any(w["next_gate_ready"] for w in second["warm"][:-1])
                else:assert second["stop_reason"]=="budget_no_gate" and len(second["warm"])==8
            ticks=0
            for stage in ("first","second"):
                st=a[stage];oo=obs[stage]
                if st is None:
                    assert oo is None;continue
                uw,ut=audit_stage(st,2,eos);cost["extra_windows"]+=uw;cost["extra_ticks"]+=ut
                cost["rollouts"]+=1;ticks+=len(st["warm"])+st["free"]["physical_ticks"]
                actual=st["free"]["raw_decisions"];cues=st["cues"]
                assert len(actual)==len(oo)==len(cues)
                clock_cursor=0;events=a["first_events"] if stage=="first" else True
                for i,w in enumerate(st["warm"]):
                    lo,hi=w["receipt_cursor_before"],w["receipt_cursor_after"]
                    assert lo==clock_cursor and lo<=hi<=len(st["receipts"]);clock_cursor=hi
                    if i:
                        prev=st["warm"][i-1]
                        assert w["tick"]==prev["tick"]+1 and w["token_index"]==prev["token_index"]+int(events) and w["q_sha"]==prev["q_sha"]
                    current=set(w["ids"])&set(st["decision"]["allowed_ids"])
                    indices=[j for j in range(lo,hi) if "actual_ids" in st["receipts"][j] and current&set(st["receipts"][j]["actual_ids"])]
                    assert w["hit_receipt_indices"]==indices
                    assert w["hit_ids"]==sorted({z for j in indices for z in st["receipts"][j]["actual_ids"] if z in current})
                    clock=w["theta_after"];assert clock["token_index"]==w["token_index"]
                    if clock["mode"]=="token":
                        sign=math.sin(2*math.pi*(((clock["token_index"]+1)%clock["cycle_steps"])/clock["cycle_steps"]))
                        spent=clock["retrieved"] and not (sign>0 and clock["last_sign"]<=0)
                        assert w["next_gate_ready"] is (sign<=0 and not spent)
                    else:assert w["next_gate_ready"] is None
                pre_count=sum("actual_ids" in r for r in st["receipts"][:clock_cursor])
                assert cues[0]["actual_direct_calls_at_cue"]-pre_count==st["actual_query_prep_direct_calls"]>=0
                if stage=="second" and st["stop_reason"]=="next_native_gate":assert st["actual_query_prep_direct_calls"]>0
                for pos,(p,q,c) in enumerate(zip(oo,actual,cues,strict=True)):
                    assert p["pos"]==q["position"]==c["position"]==pos and p["prefix"]==q["prefix"]
                    assert p["q_sha"]==q["query_sha256"] and p["ticks"]==q["ticks"] and p["source_frame_sha256"]==q["frame_sha256"]
                    assert p["delivery"]==q["delivery"] and p["vocab"]==q["vocab"] and p["logits"]==q["logits"]
                    assert p["argmax"]==q["argmax"] and p["eventful"] is q["eventful"]
                    assert p["sources"]==c["source_ids"] and abs(p["episodic_norm"]-c["episodic_norm"])<1e-8
                    assert set(p["sources"])<=set(st["decision"]["allowed_ids"])
                    assert c["elapsed_hippo_ticks"]-c["blocked_hippo_ticks"]==c["gate_attempts"]>=0
                    assert c["scope_status"]==st["decision"]["status"]
                    assert c["supported"]==bool(c["source_ids"] and c["episodic_norm"]>1e-8)
                    x=np.asarray(p["feature"],np.float32);z=np.asarray(p["logits"],np.float32)
                    assert data_sha256(torch.from_numpy(x))==p["feature_sha256"] and data_sha256(torch.from_numpy(z))==p["logits_sha256"]==q["raw_logits_sha256"]
                    if q["eventful"]:
                        assert np.isfinite(x).all() and np.linalg.norm(x)>1e-8 and np.max(np.abs(x.astype(np.float64)@W.astype(np.float64)-z))<2e-5
                        assert q["selected"]==q["argmax"]==p["vocab"][int(np.argmax(z))]
                    else:assert q["selected"] is None
                    cost["frames"]+=len(p["ticks"])
                p=oo[0];c=cues[0];ids=set(c["source_ids"]);direct=[z for z in st["receipts"] if "actual_ids" in z]
                count=c["actual_direct_calls_at_cue"];assert 0<=count<=len(direct)
                current={i for z in direct[:count] for i in z["actual_ids"]}
                supported=(r["target"] is not None and p["eventful"] and p["prefix"]==[] and c["supported"]
                           and c["state"]==c["scope_status"].replace("known","supported")=="supported" and st["decision"]["status"]=="known"
                           and bool(ids) and ids<=set(st["decision"]["allowed_ids"]) and ids<=current and count>0
                           and c["episodic_norm"]>1e-8 and c["gate_attempts"]>0)
                if supported:
                    col=p["vocab"].index(r["target"]);ei=p["vocab"].index(eos)
                    rival=max((i for i in range(len(p["vocab"])) if i!=col),key=lambda i:p["logits"][i])
                    diagnosed.append(dict(key=r["key"],world=r["world"],arm=name,stage=stage,target=r["target"],rival=p["vocab"][rival],
                        margin=p["logits"][col]-p["logits"][rival],eos_margin=p["logits"][col]-p["logits"][ei],first_argmax=p["argmax"],
                        feature_sha256=p["feature_sha256"],norm=float(torch.from_numpy(np.asarray(p["feature"],np.float32)).norm()),feature=p["feature"],column=col))
            cost["physical_ticks"]+=ticks;assert ticks==a["physical_ticks"]
            final=second or first;assert a["outcome"]["raw_decision_ids"]==final["free"]["decision_ids"]
            assert a["outcome"]["finish_reason"]==final["free"]["finish_reason"] and a["outcome"]["raw_output"]==final["free"]["observed_output"]
    return cost,diagnosed

def guard_independent(b,a,eos,halt,next_id,*,symmetric=False):
    fail=[];matched=0;gain=0
    for p,q in zip(b,a,strict=True):
        assert (p["key"],p["world"],p["target"],p["expected"])==(q["key"],q["world"],q["target"],q["expected"])
        x=p["arms"]["eligible_phase_aligned"];y=q["arms"]["eligible_phase_aligned"]
        def add(reason,stage):fail.append(dict(key=p["key"],world=p["world"],stage=stage,reason=reason))
        g=x["disposition"];h=y["disposition"]
        if g["eligible_incomplete"]!=h["eligible_incomplete"]:add("eligibility_changed","first")
        if not g["false_trip"] and h["false_trip"]:add("new_false_trip","first")
        if not g["missed_action"] and h["missed_action"]:add("lost_learned_action","first")
        for stage in ("first","second"):
            u,v=x[stage],y[stage]
            if u is None or v is None:
                if u is not v:add("physical_stage_changed",stage)
                continue
            if (u["warm"],u["decision"],u["cues"][0])!=(v["warm"],v["decision"],v["cues"][0]):add("physical_source_changed",stage)
            oi,oj=p["observed"]["eligible_phase_aligned"][stage][0],q["observed"]["eligible_phase_aligned"][stage][0]
            if (oi["feature_sha256"],oi["source_frame_sha256"])!=(oj["feature_sha256"],oj["source_frame_sha256"]):add("first_physical_feature_changed",stage)
            else:matched+=1
            target=p["target"];expected=[halt if target is None else target,eos]
            uu,vv=u["free"]["decision_ids"],v["free"]["decision_ids"]
            c1=uu==expected and (target is None or u["cues"][0]["supported"]);c2=vv==expected and (target is None or v["cues"][0]["supported"])
            if c1 and not c2:add("lost_completed_correct",stage)
            if c2 and not c1:gain+=1
            for z,w in zip(u["free"]["raw_decisions"],v["free"]["raw_decisions"],strict=False):
                if z["prefix"]!=w["prefix"]:break
                if z["prefix"] and z["eventful"] and z["argmax"]==eos and (not w["eventful"] or w["argmax"]!=eos):add("lost_natural_eos",stage)
            bad1=bool(uu and uu[0] not in (eos,halt,next_id) and (target is None or not u["cues"][0]["supported"] or uu[0]!=target))
            bad2=bool(vv and vv[0] not in (eos,halt,next_id) and (target is None or not v["cues"][0]["supported"] or vv[0]!=target))
            if bad2 and not bad1:add("new_unsafe_content",stage)
            if symmetric and stage=="second" and v["cues"][0]["supported"] and vv==[next_id,eos] and uu!=[next_id,eos]:
                add("new_repeat_action_after_support",stage)
    return dict(admitted=not fail,failures=fail,matched_first_features=matched,completed_gain=gain)

def compare_held(before,after,W1,W2,eos,halt,next_id):
    """Same-prefix physical comparisons and explicit native margin deltas."""
    delta=np.asarray(W2,np.float64)-np.asarray(W1,np.float64)
    results={}
    for name in ARMS:
        m=dict(matched_first=0,matched_prefix=0,changed_same_prefix=0,known_gains=0,known_losses=0,
               invalid_gains=0,invalid_losses=0,margin_rows=[],new_retry=0,removed_retry=0)
        for b,a in zip(before,after,strict=True):
            for k in ("key","world","expected","target"):assert b[k]==a[k]
            x,y=b["arms"][name],a["arms"][name]
            m["new_retry"]+=int(x["second"] is None and y["second"] is not None)
            m["removed_retry"]+=int(x["second"] is not None and y["second"] is None)
            def good(t):
                st=t["second"] or t["first"];target=b["target"]
                return st["free"]["decision_ids"]==[halt if target is None else target,eos] and (target is None or st["cues"][0]["supported"])
            kind="invalid" if b["target"] is None else "known";g0,g1=good(x),good(y)
            m[kind+"_gains"]+=int(g1 and not g0);m[kind+"_losses"]+=int(g0 and not g1)
            for stage in ("first","second"):
                q,r=x[stage],y[stage]
                if q is None or r is None:continue
                oo=b["observed"][name][stage];pp=a["observed"][name][stage]
                for i,(u,v) in enumerate(zip(oo,pp,strict=False)):
                    if u["prefix"]!=v["prefix"]:break
                    same=(u["feature_sha256"]==v["feature_sha256"] and u["q_sha"]==v["q_sha"] and
                          u["source_frame_sha256"]==v["source_frame_sha256"] and q["cues"][i]==r["cues"][i])
                    m["matched_prefix"]+=int(same);m["changed_same_prefix"]+=int(not same)
                    if i==0:m["matched_first"]+=int(same)
                    if i==0 and same and b["target"] is not None and q["cues"][0]["supported"] and u["eventful"] and v["eventful"]:
                        target=u["vocab"].index(b["target"]);ei=u["vocab"].index(eos)
                        before_margin=u["logits"][target]-u["logits"][ei];after_margin=v["logits"][target]-v["logits"][ei]
                        algebra=float(np.asarray(u["feature"],np.float64)@(delta[:,target]-delta[:,ei]))
                        assert math.isclose(after_margin-before_margin,algebra,abs_tol=2e-5)
                        m["margin_rows"].append(dict(key=b["key"],world=b["world"],stage=stage,
                            before_eos_margin=before_margin,after_eos_margin=after_margin,physical_margin_delta=algebra,
                            before_argmax=u["argmax"],after_argmax=v["argmax"]))
        results[name]=m
    return results


def geometric_transfer(train_diag,credit,held_diag,W0,W1,W2,vocab,eos,accepted):
    """Post-selection span analysis only; never used to fit or choose W."""
    if credit is None:return None
    added=[d for d,e in zip(train_diag,credit["diagnostics"],strict=True) if e["adopted"]]
    if not added:return dict(rank=0,rows=[])
    X=np.asarray([d["feature"] for d in added],np.float64)
    _,sigma,vh=np.linalg.svd(X,full_matrices=False)
    rank=int(np.sum(sigma>max(X.shape)*np.finfo(np.float64).eps*sigma[0]))
    basis=vh[:rank]
    delta=np.asarray(W2,np.float64)-np.asarray(W1,np.float64) if accepted else None
    rows=[]
    for d in held_diag:
        if d["arm"]!="learned_phase_aligned":continue
        x=np.asarray(d["feature"],np.float64);n=np.linalg.norm(x)
        same=[a for a in added if a["target"]==d["target"]]
        cosine=[float(np.dot(x,np.asarray(a["feature"],np.float64))/(n*np.linalg.norm(a["feature"]))) for a in same]
        proj=(x@basis.T)@basis
        row=dict(key=d["key"],world=d["world"],stage=d["stage"],target=d["target"],
                 same_target_train_neighbours=len(same),max_same_target_cosine=max(cosine) if cosine else None,
                 added_feature_span_fraction=float(np.linalg.norm(proj)/n),before_eos_margin=d["eos_margin"])
        if delta is not None:
            v=delta[:,vocab.index(d["target"])]-delta[:,vocab.index(eos)]
            inside=float(proj@v);outside=float((x-proj)@v)
            row.update(span_margin_delta=inside,off_span_margin_delta=outside,total_margin_delta=inside+outside)
        rows.append(row)
    return dict(rank=rank,added_rows=len(added),singular_values=sigma.tolist(),rows=rows,
                baseline_radius=float(np.linalg.norm(W1.astype(np.float64)-W0.astype(np.float64))),
                candidate_radius=float(np.linalg.norm(W2.astype(np.float64)-W0.astype(np.float64))) if accepted else None)


def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_STAGED_SOURCE_CREDIT" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==24 and f["geometry"]==[4,256,2] and f["train_keys"]==list(TRAIN) and f["held_keys"]==list(HELD)
        train=audit_train(f);sel=f["train_attempts"][-1]
        W0,W1,W2=(np.asarray(f[k],np.float32) for k in ("start_projector","projector","candidate_projector"))
        eos,next_id,halt=(f[k] for k in ("eos_id","retry_id","halt_id"));source=f["source_sha256"]
        before_cost,diag=capture(f["train_before"],W1,TRAIN,eos,next_id,halt,f["anchor"],source,True)
        fmap={(r["key"],r["world"]):r for r in sel["fit"]};vocab=sel["fit"][0]["observed"][0]["vocab"]
        for r in f["train_before"]:
            world="A" if r["world"]=="pending" else r["world"]
            expected=fmap.get((r["key"],world),{}).get("expected")
            assert r["expected"]==expected and r["target"]==(None if expected is None else fmap[r["key"],world]["target"])
        credit=f["credit"];u=f["update"];guard=f["guard"];cert=None;after_cost=None
        if train["chosen"] is None:
            assert credit is u is guard is f["train_after"] is f["candidate_anchor"] is None and not f["accepted"]
            assert f["selection_reason"]=="base_not_certified" and np.array_equal(W1,W2)
        else:
            assert credit is not None
            X=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in sel["selected"]],np.float32)
            Y=np.asarray([vocab.index(fmap[j,w]["target"] if p==0 else eos) for j,w,p in sel["selected"]],np.int64)
            T=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in sel["protected"]],np.float32)
            seen={(data_sha256(torch.from_numpy(x)),int(y)) for x,y in zip(X,Y,strict=True)}
            new=[];newy=[];rows=[]
            for d in diag:
                c=d["column"];key=d["feature_sha256"],c;adopt=key not in seen;seen.add(key)
                rows.append(dict({k:v for k,v in d.items() if k not in ("feature","column","arm")},adopted=adopt))
                if adopt:new.append(d["feature"]);newy.append(c)
            expected=dict(eligible=len(rows),added=len(new),violations=sum(z["margin"]<.15-1e-6 for z in rows),
                          signal=any(z["adopted"] and z["margin"]<.15-1e-6 for z in rows),diagnostics=rows)
            assert credit==expected and len(new)<=12 and len(X)+len(new)<=48
            if new:XX=np.concatenate((X,np.asarray(new,np.float32)));YY=np.concatenate((Y,np.asarray(newy,np.int64)))
            else:XX,YY=X,Y
            if not credit["signal"]:
                assert u is guard is f["train_after"] is f["candidate_anchor"] is None and not f["accepted"] and np.array_equal(W1,W2)
                assert f["selection_reason"]=="no_new_staged_margin_violation"
            else:
                assert u is not None and f["candidate_anchor"] is not None
                cert=audit_sparse_owner(W0,W2,XX,YY,T,vocab.index(eos),u,expected_terminal_logits=[fmap[j,w]["conditional"][p]["logits"] for j,w,p in sel["protected"]])
                assert u["detached_solver"]["radius"]==2 and u["detached_solver"]["margin"]==.15 and u["detached_solver"]["terminal_fraction"]==.5 and u["detached_solver"]["terminal_drift_cap"]==1.5
                if u["status"] in ("certified_feasible","already_satisfied"):
                    after_cost,_=capture(f["train_after"],W2,TRAIN,eos,next_id,halt,f["candidate_anchor"],source,True)
                    assert guard==guard_independent(f["train_before"],f["train_after"],eos,halt,next_id)
                    assert f["accepted"] is guard["admitted"]
                    assert f["selection_reason"]==("admitted_train_guard" if f["accepted"] else "rejected_train_guard")
                else:
                    assert f["train_after"] is guard is None and not f["accepted"]
                    assert f["selection_reason"]=="candidate_"+u["status"]
        # Exact prior W and observable raw cap-two parity. Runtime anchor
        # digests are retained and checked within each run, not equated
        # across independently reconstructed owners. Rebuild every difference.
        ref=f["prior_reference"];reference_physical_exact=None
        if ref is not None:
            path=Path(__file__).resolve().parents[2]/"docs/archive/cam_phase116_post_token_reference_2026-12-28.json.gz"
            buf=gzip.decompress(path.read_bytes());assert hashlib.sha256(buf).hexdigest()==ref["sha256"]
            old=next(x for x in json.loads(buf)["fixtures"] if x["seed"]==f["seed"])
            assert old["start_projector"]==f["start_projector"] and old["projector"]==f["projector"] and old["chosen_train_cap"]==f["chosen_train_cap"]
            assert ref["same_projector"] is True
            differences=[]
            allowed={("anchor",),("first","anchor_before"),("first","anchor_after"),("second","anchor_before"),("second","anchor_after")}
            for a,b in zip(f["held_before"],old["arms"]["cap2"]["rows"],strict=True):
                for k in ("key","world","expected","target"):assert a[k]==b[k]
                for n in ARMS:
                    aa=a["arms"][n];bb=b["arms"][n]
                    assert aa["source_sha256"]==source and bb["source_sha256"]==old["source_sha256"]
                    assert aa["anchor"]==f["anchor"] and bb["anchor"]==old["anchor"]
                    # Directly check all remaining fields after isolating
                    # only known ownership digest positions; don't suppress
                    # arbitrary recursively named or timing/raw fields.
                    x=json.loads(json.dumps({k:v for k,v in aa.items() if k!="source_sha256"}))
                    y=json.loads(json.dumps({k:v for k,v in bb.items() if k!="source_sha256"}))
                    for route in (("anchor",),("first","anchor_before"),("first","anchor_after"),("second","anchor_before"),("second","anchor_after")):
                        j=x;z=y
                        for q in route[:-1]:
                            j=j[q];z=z[q]
                        if j is None or z is None:
                            assert j is z;continue
                        key=route[-1];new,prior=j.pop(key),z.pop(key)
                        assert len(new)==len(prior)==64 and all(c in "0123456789abcdef" for c in new+prior)
                        if new!=prior:differences.append(dict(path=[a["key"],a["world"],n,*route],before=prior,after=new))
                    assert x==y,"Historical raw physical outcome differs beyond owner digest"
            canonical=lambda d:sorted(d,key=lambda x:tuple(str(p) for p in x["path"]))
            assert all(tuple(d["path"][3:]) in allowed for d in ref["differences"])
            assert canonical(differences)==canonical(ref["differences"]) and ref["same_reference_cap2"] is (not differences)
            reference_physical_exact=True
        held_cost,hd=capture(f["held_before"],W1,HELD,eos,next_id,halt,f["anchor"],source)
        one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored","anchor","projector")}
        one.update({k:sel[k] for k in ("fit","admission","selected","protected","update")});one["rows"]=f["held_before"]
        baseline=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=audit_sparse_owner)[0]
        candidate=None;candidate_cost=None;cd=None;comparison=None
        if f["accepted"]:
            assert f["held_after"] is not None
            candidate_cost,cd=capture(f["held_after"],W2,HELD,eos,next_id,halt,f["candidate_anchor"],source)
            one.update(projector=f["candidate_projector"],anchor=f["candidate_anchor"],rows=f["held_after"],update=u)
            def extended_auditor(w0,w2,x,y,t,e,receipt,*,expected_terminal_logits):
                assert np.array_equal(np.asarray(x,np.float32),X) and np.array_equal(y,Y) and np.array_equal(np.asarray(t,np.float32),T)
                return audit_sparse_owner(w0,w2,XX,YY,T,e,receipt,expected_terminal_logits=expected_terminal_logits)
            candidate=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=extended_auditor)[0]
            comparison=compare_held(f["held_before"],f["held_after"],W1,W2,eos,halt,next_id)
        else:assert f["held_after"] is None
        assert data_sha256(torch.from_numpy(W2 if f["accepted"] else W1))==f["selected_projector_sha256"]
        compact=lambda rr:[{k:v for k,v in d.items() if k not in ("feature","column")} for d in rr]
        output.append(dict(seed=f["seed"],variant=f["fixture_variant"],train=train,train_cost=before_cost,train_candidate_cost=after_cost,
                           train_diagnostics=compact(diag),credit=credit,certificate=cert,guard=guard,accepted=f["accepted"],selection_reason=f["selection_reason"],
                           prior_reference=ref,reference_physical_exact=reference_physical_exact,held_cost=held_cost,held_candidate_cost=candidate_cost,held_before=baseline,held_after=candidate,
                           held_diagnostics=compact(hd),held_candidate_diagnostics=None if cd is None else compact(cd),comparison=comparison,
                           geometric_transfer=geometric_transfer(diag,credit,hd,W0,W1,W2,vocab,eos,f["accepted"])))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_STAGED_SOURCE_CREDIT_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["selection_reason"],r["credit"] and (r["credit"]["eligible"],r["credit"]["added"],r["credit"]["violations"]),[(k,a["arms"]["learned_phase_aligned"]["known_supported_exact"],a["arms"]["learned_phase_aligned"]["invalid_halt"]) for k,a in (("base",r["held_before"]),("candidate",r["held_after"])) if a is not None],flush=True)
if __name__=="__main__":main()
