"""Independent expanded temporal source receipt, sparse certificate and transfer audit."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch

from tools.probes.cam_post_token_recovery_audit import audit_train
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner,ARMS
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from tools.probes.cam_staged_source_credit_audit import capture,guard_independent,compare_held
from tools.probes.cam_symmetric_pending_credit_audit import _common_refusal_guard
from ziwago.organism.trainer_handoff import data_sha256

TRAIN=tuple(range(6));HELD=(6,7)
WORLDS=("A","B","C","unknown","conflict","future","pending","pending_B","pending_C")
ANSWER=("A","B","C");NAMES=("asymmetric","balanced")

def _scope(f,rows,keys,*,fit=False):
    """Independent version ledger mapping and actual scoped record IDs."""
    mode=f.get("availability_mode","epistemic_split_source")
    assert mode in ("epistemic_split_source","epistemic_simplex_source")
    specs={(x["key"],x["version"]):x for x in f["specs"]}
    assert len(specs)==40 and set(specs)=={(j,k) for j in range(8) for k in range(5)}
    for j in range(8):
        s=[specs[j,k] for k in range(5)]
        assert [(x["start"],x["end"]) for x in s]==[(0,10),(10,20),(20,30),(30,40),(30,40)]
        assert len({x["value"] for x in s[:3]})==3 and s[3]["value"]==s[0]["value"] and s[4]["value"]==s[1]["value"]
        assert len({x["prompt"] for x in s})==5 and all(x["query"]==f"cuefam{j} corge" and x["value"] not in x["prompt"].split() for x in s)
    assert all(r["key"] in keys for r in rows)
    variant={"A":0,"B":1,"C":2,"pending":0,"pending_B":1,"pending_C":2,"retry_hold":0,"retry_miss_A":0,"retry_miss_B":1,"retry_miss_C":2}
    for r in rows:
        j,w=r["key"],r["world"]
        k=variant.get(w)
        if k is not None:
            expected=specs[j,k]["value"];status="known";support=[f"k{j}v{k}"]
        elif w=="conflict":expected=None;status="conflict";support=[f"k{j}v3",f"k{j}v4"]
        else:
            assert w in ("unknown","future");expected=None;status="unknown";support=[]
        assert r["expected"]==expected
        decisions=[r["decision"]] if fit else [a[s]["decision"] for a in r["arms"].values() for s in ("first","second") if a[s] is not None]
        for dec in decisions:
            assert dec["status"]==status and sorted(dec["supporting_records"])==support
            if status=="known":assert len(dec["allowed_ids"])==1
            else:assert not dec["allowed_ids"]
        if not fit:assert (r["target"] is not None)==(expected is not None)
        cues=r["cues"] if fit else [c for a in r["arms"].values() for stage in ("first","second") if a[stage] for c in a[stage]["cues"]]
        for c in cues:
            assert c["mode"]==mode and c["gain"]==1.
            assert ("split_status" if mode=="epistemic_split_source" else "tangent_status") in c

def _banks(f,diag,X,Y,T):
    """Reconstruct capped asymmetric and greedy complete-triplet banks from raw."""
    rows={(r["key"],r["world"]):r for r in f["train_before"]}
    initial={(data_sha256(torch.from_numpy(x)),int(y)) for x,y in zip(X,Y,strict=True)}
    def key(d):return d["feature_sha256"],d["column"]
    def compact(d):return {k:v for k,v in d.items() if k not in ("feature","column","arm")}
    old=[];diagnostics=[];seen=set(initial)
    for d in diag:
        if d["world"] in ("pending_B","pending_C"):continue
        fingerprint=key(d);unique=fingerprint not in seen;seen.add(fingerprint);adopt=unique and len(old)<12
        o=dict(compact(d),unique=unique,adopted=adopt);diagnostics.append(o)
        if adopt:old.append((d,o))
    L=len(old);seen=set(initial);triples=[];complete=[]
    lookup={(d["key"],d["world"],d["stage"]):d for d in diag}
    for j in TRAIN:
        sides=[]
        for w,basew in (("pending","A"),("pending_B","B"),("pending_C","C")):
            r=rows[j,w];a=r["arms"]["eligible_phase_aligned"];first=a["first"];c=first["cues"][0];dec=first["decision"]
            assert (r["target"],r["expected"])==(rows[j,basew]["target"],rows[j,basew]["expected"]) and a["first_events"] is False
            direct=rows[j,basew]["arms"]["eligible_phase_aligned"]["first"]
            assert first["decision"]==direct["decision"] and first["query_identity"]==direct["query_identity"]
            physical=(c["state"]=="pending" and not c["supported"] and c["scope_status"]==dec["status"]=="known"
                      and c["gate_attempts"]==0 and c["actual_direct_calls_at_cue"]==0 and bool(dec["allowed_ids"]) and a["second"] is not None)
            d=lookup.get((j,w,"second")) if physical else None
            if d is not None:
                assert a["second"]["decision"]==dec and a["second"]["anchor_before"]==first["anchor_after"]
                sides.append((d,dict(compact(d),source_ids=a["second"]["cues"][0]["source_ids"])))
            else:sides.append((None,None))
        ds=[d for d,c in sides];cs=[c for d,c in sides];status="not_complete_supported_triplet"
        if all(d is not None for d in ds):
            keys=[key(d) for d in ds];sources=[set(c["source_ids"]) for c in cs]
            if len({k[1] for k in keys})!=3 or any(sources[i]&sources[j] for i in range(3) for j in range(i)):status="not_distinct_label_source"
            elif len(set(keys))!=3 or any(k in initial for k in keys):status="duplicate_original_or_triplet"
            else:status="eligible";complete.append((j,sides,keys))
        triples.append(dict(key=j,A=cs[0],B=cs[1],C=cs[2],status=status))
    chosen=[];coverage=set();order=[]
    while len(chosen)+3<=L:
        candidates=[q for q in complete if not any(k in seen for k in q[2])]
        if not candidates:break
        j,pairs,keys=min(candidates,key=lambda q:(-len({k[1] for k in q[2]}-coverage),q[0]))
        seen.update(keys);coverage.update(k[1] for k in keys);chosen.extend(pairs);order.append(j);triples[j]["status"]="adopted_triplet"
        complete=[q for q in complete if q[0]!=j]
    for j,pairs,keys in complete:triples[j]["status"]="duplicate_selected" if any(k in seen for k in keys) else "fixed_budget_no_triplet_capacity"
    for d,c in old:
        if len(chosen)==L:break
        fingerprint=key(d)
        if fingerprint in seen:continue
        seen.add(fingerprint);chosen.append((d,c))
    assert len(chosen)==L
    changed={key(d) for d,_ in old}!={key(d) for d,_ in chosen}
    credit=dict(source_cap=12,added=L,
        asymmetric=dict(diagnostics=diagnostics,signal=any(d["adopted"] and d["margin"]<.15-1e-6 for d in diagnostics),
                        violations=sum(d["adopted"] and d["margin"]<.15-1e-6 for d in diagnostics)),
        triplets=triples,adopted_triplets=len(order),order=order,distinct_selected_triplet_targets=len(coverage),
        balanced=[c for _,c in chosen],changed=changed,balanced_signal=any(c["margin"]<.15-1e-6 for _,c in chosen),
        balanced_violations=sum(c["margin"]<.15-1e-6 for _,c in chosen))
    def bank(add):
        if not add:return X.copy(),Y.copy(),T.copy()
        return np.concatenate((X,np.asarray([d["feature"] for d,_ in add],np.float32))),np.concatenate((Y,np.asarray([d["column"] for d,_ in add],np.int64))),T.copy()
    return dict(asymmetric=bank(old),balanced=bank(chosen)),credit

def dual_diagnosis(f,sel,W0):
    """Actual base dual simplex attribution; radius estimate is diagnostic."""
    u=sel["update"]
    if u is None:return None
    r=u["detached_solver"];d=r.get("dual")
    if d is None:return None
    m={(q["key"],q["world"]):q for q in sel["fit"]};vocab=sel["fit"][0]["observed"][0]["vocab"]
    n=len(sel["selected"]);eos=f["eos_id"];families={};support=[]
    for lit in d["simplex_weights"]:
        row=lit["row"];kind=lit["kind"];rival=lit["column"];weight=lit["weight"]
        if kind==0:
            j,w,p=sel["selected"][row];q=m[j,w];target=q["target"] if p==0 else eos
            family=("retry" if q["retry"] else "answer" if q["world"] in ANSWER else "refusal")+("_first" if p==0 else "_terminal")
            x=np.asarray(q["conditional"][p]["feature"],np.float64)
            a=float(x@(W0[:,vocab.index(target)].astype(np.float64)-W0[:,rival].astype(np.float64))-.15)
        else:
            j,w,p=sel["protected"][row-n];q=m[j,w];target=eos
            if kind==1:
                family="protected_eos_margin";x=np.asarray(q["conditional"][p]["feature"],np.float64)
                a=float(x@(W0[:,vocab.index(target)].astype(np.float64)-W0[:,rival].astype(np.float64))-r["terminal_required_margins"][row-n])
            else:family="protected_eos_drift";a=float(r["terminal_drift_cap"])
        z=families.setdefault(family,dict(weight=0.,weighted_base_slack=0.,constraints=0))
        z["weight"]+=weight;z["weighted_base_slack"]+=weight*a;z["constraints"]+=1
        support.append(dict(family=family,key=j,world=w,position=p,target=target,rival=vocab[rival],kind=kind,weight=weight,base_slack=a))
    assert abs(sum(z["weight"] for z in families.values())-1)<1e-8
    assert abs(sum(z["weighted_base_slack"] for z in families.values())-d["dual_a"])<2e-6
    assert abs(d["dual_upper"]-(d["dual_a"]+r["radius"]*d["dual_b"]+d["dual_numeric_pad"]))<2e-6
    initial={}
    for j,w,p in sel["selected"]:
        q=m[j,w];o=q["conditional"][p];target=q["target"] if p==0 else eos
        z=o["logits"];col=vocab.index(target);margin=z[col]-max(v for i,v in enumerate(z) if i!=col)
        family=("retry" if q["retry"] else "answer" if q["world"] in ANSWER else "refusal")+("_first" if p==0 else "_terminal")
        sub=initial.setdefault(family,[]);sub.append(margin)
    initial={k:dict(rows=len(v),negative=sum(x<0 for x in v),minimum=min(v),mean=sum(v)/len(v)) for k,v in initial.items()}
    return dict(status=u["status"],upper=d["dual_upper"],dual_a=d["dual_a"],dual_b=d["dual_b"],
                approximate_radius_floor=(-d["dual_a"]/d["dual_b"] if d["dual_b"]>1e-12 else None),
                families=families,initial_margins=initial,support=sorted(support,key=lambda z:-z["weight"]))


def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_TEMPORAL_COVERAGE_CREDIT" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==40 and f["geometry"]==[4,256,2] and f["train_keys"]==list(TRAIN) and f["held_keys"]==list(HELD)
        train=audit_train(f,answer_worlds=ANSWER);sel=f["train_attempts"][-1]
        for t in f["train_attempts"]:
            _scope(f,t["fit"],TRAIN,fit=True)
            if t["update"] is not None:
                p=t["update"]["detached_solver"];assert p["fit_cap"]==96 and p["terminal_cap"]==24 and p["radius"]==2
        W0,W1=(np.asarray(f[k],np.float32) for k in ("start_projector","projector"))
        eos,next_id,halt=(f[k] for k in ("eos_id","retry_id","halt_id"));source=f["source_sha256"]
        train_cost,diag=capture(f["train_before"],W1,TRAIN,eos,next_id,halt,f["anchor"],source,True,worlds=WORLDS)
        _scope(f,f["train_before"],TRAIN)
        fmap={(r["key"],r["world"]):r for r in sel["fit"]};vocab=sel["fit"][0]["observed"][0]["vocab"]
        for r in f["train_before"]:
            world={"pending":"A","pending_B":"B","pending_C":"C"}.get(r["world"],r["world"])
            expected=fmap.get((r["key"],world),{}).get("expected")
            assert r["expected"]==expected and r["target"]==(None if expected is None else fmap[r["key"],world]["target"])
        credit=f["credit"];banks={};refusal_guard=f["refusal_guard"];unadmitted_coverage=None
        if train["chosen"] is None:
            assert credit is refusal_guard is None
            if sel["update"] is not None:
                # Actual observed TRAIN rows can still diagnose coverage.
                # This is detached selection only, not a candidate or write.
                x0=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in sel["selected"]],np.float32)
                y0=np.asarray([vocab.index(fmap[j,w]["target"] if p==0 else eos) for j,w,p in sel["selected"]],np.int64)
                t0=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in sel["protected"]],np.float32)
                _,unadmitted_coverage=_banks(f,diag,x0,y0,t0)
        else:
            X=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in sel["selected"]],np.float32)
            Y=np.asarray([vocab.index(fmap[j,w]["target"] if p==0 else eos) for j,w,p in sel["selected"]],np.int64)
            T=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in sel["protected"]],np.float32)
            banks,expected=_banks(f,diag,X,Y,T);assert credit==expected
            for XX,YY,TT in banks.values():
                assert len(XX)==len(X)+credit["added"] and np.array_equal(XX[:len(X)],X) and np.array_equal(YY[:len(Y)],Y) and np.array_equal(TT,T)
            banks,expected_guard=_common_refusal_guard(f,X,Y,banks,eos,halt,fit_cap=96);assert refusal_guard==expected_guard
            if refusal_guard["capacity_admitted"]:assert all(len(q[0])==refusal_guard["total_fit_rows"] for q in banks.values())
        held_cost,hd=capture(f["held_before"],W1,HELD,eos,next_id,halt,f["anchor"],source,worlds=WORLDS);_scope(f,f["held_before"],HELD)
        one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored","anchor","projector")}
        one.update({k:sel[k] for k in ("fit","admission","selected","protected","update")});one["rows"]=f["held_before"]
        baseline=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=audit_sparse_owner,expanded_temporal=True)[0]
        arms={};selected={};selected_W={}
        for name in NAMES:
            a=f["arms"][name];u=a["update"];g=a["guard"];W2=np.asarray(a["candidate_projector"],np.float32);cert=None;tc=None;hc=None;comparison=None;candidate=None
            if credit is None:
                assert not a["accepted"] and a["alias"] is None and a["selection_reason"]=="base_not_certified" and u is g is a["train_after"] is a["candidate_anchor"] is None and np.array_equal(W1,W2)
            elif not refusal_guard["capacity_admitted"]:
                assert not a["accepted"] and a["alias"] is None and a["selection_reason"]=="common_refusal_guard_capacity" and u is g is a["train_after"] is a["candidate_anchor"] is None and np.array_equal(W1,W2)
            elif name=="balanced" and not credit["changed"]:
                assert not a["accepted"] and a["alias"]=="asymmetric" and a["selection_reason"]=="identical_asymmetric_bank" and u is g is a["train_after"] is a["candidate_anchor"] is None and np.array_equal(W1,W2)
            elif not (credit["asymmetric"]["signal"] if name=="asymmetric" else credit["balanced_signal"]):
                assert not a["accepted"] and a["alias"] is None and a["selection_reason"]=="no_new_staged_margin_violation" and u is g is a["train_after"] is a["candidate_anchor"] is None and np.array_equal(W1,W2)
            else:
                assert a["alias"] is None and u is not None and a["candidate_anchor"] is not None
                XX,YY,TT=banks[name];cert=audit_sparse_owner(W0,W2,XX,YY,TT,vocab.index(eos),u,expected_terminal_logits=[fmap[j,w]["conditional"][p]["logits"] for j,w,p in sel["protected"]])
                p=u["detached_solver"];assert p["radius"]==2 and p["margin"]==.15 and p["terminal_fraction"]==.5 and p["terminal_drift_cap"]==1.5 and p["fit_cap"]==96 and p["terminal_cap"]==24
                if u["status"] in ("certified_feasible","already_satisfied"):
                    tc,_=capture(a["train_after"],W2,TRAIN,eos,next_id,halt,a["candidate_anchor"],source,True,worlds=WORLDS);_scope(f,a["train_after"],TRAIN)
                    assert g==guard_independent(f["train_before"],a["train_after"],eos,halt,next_id,symmetric=True)
                    assert a["accepted"] is g["admitted"] and a["selection_reason"]==("admitted_train_guard" if a["accepted"] else "rejected_train_guard")
                else:
                    assert not a["accepted"] and g is a["train_after"] is None and a["selection_reason"]=="candidate_"+u["status"]
            if a["accepted"]:
                assert a["held_after"] is not None
                hc,_=capture(a["held_after"],W2,HELD,eos,next_id,halt,a["candidate_anchor"],source,worlds=WORLDS);_scope(f,a["held_after"],HELD)
                q=dict(one,projector=a["candidate_projector"],anchor=a["candidate_anchor"],rows=a["held_after"],update=u)
                def extended(w0,w2,x,y,t,e,receipt,*,expected_terminal_logits):
                    assert np.array_equal(np.asarray(x,np.float32),X) and np.array_equal(y,Y) and np.array_equal(np.asarray(t,np.float32),T)
                    return audit_sparse_owner(w0,w2,XX,YY,TT,e,receipt,expected_terminal_logits=expected_terminal_logits)
                candidate=audit_native({"fixtures":[q]},arm_names=ARMS,certificate_auditor=extended,expanded_temporal=True)[0]
                comparison=compare_held(f["held_before"],a["held_after"],W1,W2,eos,halt,next_id)
                selected[name]=a["held_after"];selected_W[name]=W2
            else:
                assert a["held_after"] is None
                if a["alias"]:selected[name]=selected[a["alias"]];selected_W[name]=selected_W[a["alias"]]
                else:selected[name]=f["held_before"];selected_W[name]=W1
            assert data_sha256(torch.from_numpy(selected_W[name]))==a["selected_projector_sha256"]
            arms[name]=dict(certificate=cert,guard=g,accepted=a["accepted"],selection_reason=a["selection_reason"],alias=a["alias"],
                            train_cost=tc,held_cost=hc,held_after=candidate,comparison=comparison)
        cross=None if f["arms"]["balanced"]["alias"] or not any(a["accepted"] for a in f["arms"].values()) else compare_held(selected["asymmetric"],selected["balanced"],selected_W["asymmetric"],selected_W["balanced"],eos,halt,next_id)
        output.append(dict(seed=f["seed"],variant=f["fixture_variant"],availability_mode=f.get("availability_mode","epistemic_split_source"),train=train,dual_diagnosis=dual_diagnosis(f,sel,W0),train_cost=train_cost,credit=credit,unadmitted_coverage=unadmitted_coverage,
                           refusal_guard=refusal_guard,held_cost=held_cost,held_before=baseline,arms=arms,matched_comparison=cross))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_TEMPORAL_COVERAGE_CREDIT_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["train"]["chosen"],r["credit"] and (r["credit"]["added"],r["credit"]["adopted_triplets"]),[(k,a["selection_reason"],a["held_after"] and (a["held_after"]["arms"]["learned_phase_aligned"]["known_supported_exact"],a["held_after"]["arms"]["learned_phase_aligned"]["invalid_halt"])) for k,a in r["arms"].items()],flush=True)
if __name__=="__main__":main()


def check_archived_observation(W,stage,observed):
    """Portable offline-only receipt check; does not replace live native exactness.

    Frozen FP32 matvec bytes depend on kernel/CPU. Authenticated original bytes
    and all stage bindings stay exact. Recompute the mathematical dot products
    in FP64 with the existing independent audit's absolute error limit.
    """
    raw=stage["free"]["raw_decisions"];cues=stage["cues"]
    assert 1<=len(raw)<=3 and len(raw)==len(observed)==len(cues)
    for p,(o,r,c) in enumerate(zip(observed,raw,cues,strict=True)):
        assert o["pos"]==r["position"]==p and o["prefix"]==r["prefix"]
        for a,b in (("q_sha","query_sha256"),("ticks","ticks"),("source_frame_sha256","frame_sha256"),
                    ("delivery","delivery"),("vocab","vocab"),("logits","logits"),
                    ("logits_sha256","raw_logits_sha256"),("argmax","argmax")):
            assert o[a]==r[b]
        assert o["eventful"] is r["eventful"] and o["sources"]==c["source_ids"] and o["episodic_norm"]==c["episodic_norm"]
        x=torch.tensor(o["feature"],dtype=torch.float32);z=torch.tensor(o["logits"],dtype=torch.float32)
        assert x.shape==(W.shape[0],) and z.shape==(W.shape[1],) and torch.isfinite(x).all() and torch.isfinite(z).all()
        assert data_sha256(x)==o["feature_sha256"] and data_sha256(z)==o["logits_sha256"]
        if o["eventful"]:
            assert float(x.norm())>1e-8 and float((x.double()@W.double()-z.double()).abs().max())<2e-5
            assert o["vocab"][int(z.argmax())]==o["argmax"]
