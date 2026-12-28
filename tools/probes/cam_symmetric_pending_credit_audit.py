"""Independent actual pending-pair admission, equal bank and native outcome audit."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch

from tools.probes.cam_post_token_recovery_audit import audit_train
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner,ARMS
from tools.probes.cam_native_retry_phase_audit import audit as audit_native
from tools.probes.cam_staged_source_credit_audit import capture,guard_independent,compare_held,WORLD,TRAIN,HELD
from ziwago.organism.trainer_handoff import data_sha256

WORLDS=WORLD+("pending_B",)
NAMES=("asymmetric","balanced")

def _old_and_balanced(f,diag,X,Y,T):
    """Reconstruct the two banks from raw observed features, no selector call."""
    rows={(r["key"],r["world"]):r for r in f["train_before"]}
    seen={(data_sha256(torch.from_numpy(x)),int(y)) for x,y in zip(X,Y,strict=True)}
    def key(d):return d["feature_sha256"],d["column"]
    def compact(d):return {k:v for k,v in d.items() if k not in ("feature","column","arm")}
    old=[];old_diag=[]
    for d in diag:
        if d["world"]=="pending_B":continue
        fingerprint=key(d);new=fingerprint not in seen;seen.add(fingerprint)
        old_diag.append(dict(compact(d),adopted=new))
        if new:old.append((d,old_diag[-1]))
    L=len(old);assert L<=12 and len(X)+L<=48
    asym=dict(eligible=len(old_diag),added=L,violations=sum(d["margin"]<.15-1e-6 for d in old_diag),
              signal=any(d["adopted"] and d["margin"]<.15-1e-6 for d in old_diag),diagnostics=old_diag)
    seen={(data_sha256(torch.from_numpy(x)),int(y)) for x,y in zip(X,Y,strict=True)}
    lookup={(d["key"],d["world"],d["stage"]):d for d in diag};chosen=[];pairs=[]
    for j in TRAIN:
        sides=[]
        for w,basew in (("pending","A"),("pending_B","B")):
            r=rows[j,w];a=r["arms"]["eligible_phase_aligned"];first=a["first"];c=first["cues"][0];dec=first["decision"]
            assert r["target"]==rows[j,basew]["target"] and r["expected"]==rows[j,basew]["expected"] and a["first_events"] is False
            direct=rows[j,basew]["arms"]["eligible_phase_aligned"]["first"]
            assert first["decision"]==direct["decision"] and first["query_identity"]==direct["query_identity"]
            physical=(c["state"]=="pending" and not c["supported"] and c["scope_status"]==dec["status"]=="known"
                      and c["gate_attempts"]==0 and c["actual_direct_calls_at_cue"]==0 and bool(dec["allowed_ids"]) and a["second"] is not None)
            d=lookup.get((j,w,"second")) if physical else None
            if d is not None:
                assert a["second"]["decision"]==dec and a["second"]["anchor_before"]==first["anchor_after"]
                sides.append((d,dict(compact(d),source_ids=a["second"]["cues"][0]["source_ids"])))
            else:sides.append((None,None))
        (da,ca),(db,cb)=sides;status="not_complete_supported_pair"
        if da is not None and db is not None:
            ka,kb=key(da),key(db)
            if da["column"]==db["column"] or set(ca["source_ids"])&set(cb["source_ids"]):status="not_distinct_label_source"
            elif ka==kb or ka in seen or kb in seen:status="duplicate_original_or_pair"
            elif len(chosen)+2>L:status="fixed_budget_no_pair_capacity"
            else:status="adopted_pair";seen.update((ka,kb));chosen.extend(((da,ca),(db,cb)))
        pairs.append(dict(key=j,A=ca,B=cb,status=status))
    for d,c in old:
        if len(chosen)==L:break
        fingerprint=key(d)
        if fingerprint in seen:continue
        seen.add(fingerprint);chosen.append((d,c))
    assert len(chosen)==L
    changed={key(d) for d,_ in old}!={key(d) for d,_ in chosen}
    credit=dict(asymmetric=asym,added=L,complete_pairs=sum(p["A"] is not None and p["B"] is not None for p in pairs),
                adopted_pairs=sum(p["status"]=="adopted_pair" for p in pairs),pairs=pairs,balanced=[c for _,c in chosen],changed=changed,
                balanced_violations=sum(c["margin"]<.15-1e-6 for _,c in chosen),
                balanced_signal=any(c["margin"]<.15-1e-6 for _,c in chosen))
    def bank(add):
        if not add:return X.copy(),Y.copy(),T.copy()
        return np.concatenate((X,np.asarray([d["feature"] for d,_ in add],np.float32))),np.concatenate((Y,np.asarray([d["column"] for d,_ in add],np.int64))),T.copy()
    return dict(asymmetric=bank(old),balanced=bank(chosen)),credit

def _verify_reference(f):
    ref=f["prior_reference"]
    if ref is None:return None
    path=Path(__file__).resolve().parents[2]/"docs/archive/cam_phase117_staged_source_reference_2026-12-28.json.gz"
    buf=gzip.decompress(path.read_bytes());assert hashlib.sha256(buf).hexdigest()==ref["sha256"]
    old=next(x for x in json.loads(buf)["fixtures"] if x["seed"]==f["seed"])
    assert old["start_projector"]==f["start_projector"] and old["projector"]==f["projector"] and old["chosen_train_cap"]==f["chosen_train_cap"]
    assert ref["same_projector"] is True
    differences=[]
    routes=(("anchor",),("first","anchor_before"),("first","anchor_after"),("second","anchor_before"),("second","anchor_after"))
    for a,b in zip(f["held_before"],old["held_before"],strict=True):
        for k in ("key","world","expected","target"):assert a[k]==b[k]
        for n in ARMS:
            aa=a["arms"][n];bb=b["arms"][n]
            assert aa["source_sha256"]==f["source_sha256"] and bb["source_sha256"]==old["source_sha256"]
            assert aa["anchor"]==f["anchor"] and bb["anchor"]==old["anchor"]
            x={k:v for k,v in json.loads(json.dumps(aa)).items() if k!="source_sha256"}
            y={k:v for k,v in json.loads(json.dumps(bb)).items() if k!="source_sha256"}
            for route in routes:
                j,z=x,y
                for q in route[:-1]:j,z=j[q],z[q]
                if j is None or z is None:assert j is z;continue
                k=route[-1];new,prior=j.pop(k),z.pop(k)
                assert len(new)==len(prior)==64 and all(c in "0123456789abcdef" for c in new+prior)
                if new!=prior:differences.append(dict(path=[a["key"],a["world"],n,*route],before=prior,after=new))
            assert x==y,"Historical raw physical outcome differs beyond owner digest"
    canonical=lambda z:sorted(z,key=lambda x:tuple(str(p) for p in x["path"]))
    assert all(tuple(x["path"][3:]) in routes for x in ref["differences"])
    assert canonical(differences)==canonical(ref["differences"]) and ref["same_reference_cap2"] is (not differences)
    if f.get("study","matched")=="matched":
        asym=f["arms"]["asymmetric"]
        assert asym["candidate_projector"]==old["candidate_projector"],"Asymmetric W2 not reproduced from same old bank"
        assert (asym["update"] is None)==(old["update"] is None)
        if asym["update"] is not None:assert asym["update"]["status"]==old["update"]["status"]
    return True

def _common_refusal_guard(f,X,Y,banks,eos,halt,*,fit_cap=48):
    seen={(data_sha256(torch.from_numpy(x)),int(y)) for x,y in zip(X,Y,strict=True)}
    xx=[];yy=[];ids=[]
    for r in f["train_before"]:
        if r["target"] is not None:continue
        st=r["arms"]["eligible_phase_aligned"]["first"];obs=r["observed"]["eligible_phase_aligned"]["first"];free=st["free"]
        if free["decision_ids"]!=[halt,eos] or not free["learned_eos"]:continue
        assert len(obs)==2 and st["decision"]["status"]!="known" and not st["decision"]["allowed_ids"] and not obs[0]["sources"] and not st["cues"][0]["supported"]
        for pos,target in enumerate((halt,eos)):
            o=obs[pos];assert o["eventful"] and o["prefix"]==([] if pos==0 else [halt]) and o["argmax"]==target
            x=np.asarray(o["feature"],np.float32);y=o["vocab"].index(target);digest=data_sha256(torch.from_numpy(x));key=digest,y
            if key in seen:continue
            seen.add(key);xx.append(x);yy.append(y);ids.append(dict(key=r["key"],world=r["world"],position=pos,target=target,feature_sha256=digest))
    total=len(banks["asymmetric"][0])+len(ids)
    receipt=dict(added=len(ids),total_fit_rows=total,capacity_admitted=total<=fit_cap,rows=ids)
    if total<=fit_cap and xx:
        for name,(a,b,t) in list(banks.items()):
            assert not ({(data_sha256(torch.from_numpy(x)),int(y)) for x,y in zip(a[len(X):],b[len(Y):],strict=True)}&{(data_sha256(torch.from_numpy(x)),y) for x,y in zip(xx,yy,strict=True)})
            banks[name]=(np.concatenate((a,np.asarray(xx,np.float32))),np.concatenate((b,np.asarray(yy,np.int64))),t)
    return banks,receipt


def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SYMMETRIC_PENDING_CREDIT" and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["record_count"]==24 and f["geometry"]==[4,256,2] and f["train_keys"]==list(TRAIN) and f["held_keys"]==list(HELD)
        train=audit_train(f);sel=f["train_attempts"][-1]
        W0,W1=(np.asarray(f[k],np.float32) for k in ("start_projector","projector"))
        eos,next_id,halt=(f[k] for k in ("eos_id","retry_id","halt_id"));source=f["source_sha256"]
        train_cost,diag=capture(f["train_before"],W1,TRAIN,eos,next_id,halt,f["anchor"],source,True,worlds=WORLDS)
        fmap={(r["key"],r["world"]):r for r in sel["fit"]};vocab=sel["fit"][0]["observed"][0]["vocab"]
        for r in f["train_before"]:
            world={"pending":"A","pending_B":"B"}.get(r["world"],r["world"])
            expected=fmap.get((r["key"],world),{}).get("expected")
            assert r["expected"]==expected and r["target"]==(None if expected is None else fmap[r["key"],world]["target"])
        credit=f["credit"];banks={};refusal_guard=f.get("refusal_guard");study=f.get("study","matched")
        assert study in ("matched","common_refusal_guard")
        if train["chosen"] is None:assert credit is refusal_guard is None
        else:
            X=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in sel["selected"]],np.float32)
            Y=np.asarray([vocab.index(fmap[j,w]["target"] if p==0 else eos) for j,w,p in sel["selected"]],np.int64)
            T=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in sel["protected"]],np.float32)
            banks,expected=_old_and_balanced(f,diag,X,Y,T)
            assert credit==expected
            for XX,YY,TT in banks.values():
                assert len(XX)==len(X)+credit["added"] and np.array_equal(XX[:len(X)],X) and np.array_equal(YY[:len(Y)],Y) and np.array_equal(TT,T)
            if study=="common_refusal_guard":
                banks,expected_guard=_common_refusal_guard(f,X,Y,banks,eos,halt)
                assert refusal_guard==expected_guard
                if refusal_guard["capacity_admitted"]:
                    assert all(len(q[0])==refusal_guard["total_fit_rows"] for q in banks.values())
            else:assert refusal_guard is None
        reference_exact=_verify_reference(f)
        held_cost,hd=capture(f["held_before"],W1,HELD,eos,next_id,halt,f["anchor"],source)
        one={k:f[k] for k in ("seed","geometry","record_count","train_keys","held_keys","source_sha256","start_projector","eos_id","halt_id","retry_id","initial_restored","anchor","projector")}
        one.update({k:sel[k] for k in ("fit","admission","selected","protected","update")});one["rows"]=f["held_before"]
        baseline=audit_native({"fixtures":[one]},arm_names=ARMS,certificate_auditor=audit_sparse_owner)[0]
        arms={};selected={};selected_W={}
        for name in NAMES:
            a=f["arms"][name];u=a["update"];g=a["guard"];W2=np.asarray(a["candidate_projector"],np.float32);cert=None;tc=None;hc=None;comparison=None;candidate=None
            if credit is None:
                assert not a["accepted"] and a["alias"] is None and a["selection_reason"]=="base_not_certified" and u is g is a["train_after"] is a["candidate_anchor"] is None and np.array_equal(W1,W2)
            elif refusal_guard is not None and not refusal_guard["capacity_admitted"]:
                assert not a["accepted"] and a["alias"] is None and a["selection_reason"]=="common_refusal_guard_capacity" and u is g is a["train_after"] is a["candidate_anchor"] is None and np.array_equal(W1,W2)
            elif name=="balanced" and not credit["changed"]:
                assert not a["accepted"] and a["alias"]=="asymmetric" and a["selection_reason"]=="identical_asymmetric_bank" and u is g is a["train_after"] is a["candidate_anchor"] is None and np.array_equal(W1,W2)
            elif not (credit["asymmetric"]["signal"] if name=="asymmetric" else credit["balanced_signal"]):
                assert not a["accepted"] and a["alias"] is None and a["selection_reason"]=="no_new_staged_margin_violation" and u is g is a["train_after"] is a["candidate_anchor"] is None and np.array_equal(W1,W2)
            else:
                assert a["alias"] is None and u is not None and a["candidate_anchor"] is not None
                XX,YY,TT=banks[name]
                cert=audit_sparse_owner(W0,W2,XX,YY,TT,vocab.index(eos),u,expected_terminal_logits=[fmap[j,w]["conditional"][p]["logits"] for j,w,p in sel["protected"]])
                assert u["detached_solver"]["radius"]==2 and u["detached_solver"]["margin"]==.15 and u["detached_solver"]["terminal_fraction"]==.5 and u["detached_solver"]["terminal_drift_cap"]==1.5
                if u["status"] in ("certified_feasible","already_satisfied"):
                    tc,_=capture(a["train_after"],W2,TRAIN,eos,next_id,halt,a["candidate_anchor"],source,True,worlds=WORLDS)
                    assert g==guard_independent(f["train_before"],a["train_after"],eos,halt,next_id,symmetric=True)
                    assert a["accepted"] is g["admitted"] and a["selection_reason"]==("admitted_train_guard" if a["accepted"] else "rejected_train_guard")
                else:
                    assert not a["accepted"] and g is a["train_after"] is None and a["selection_reason"]=="candidate_"+u["status"]
            if a["accepted"]:
                assert a["held_after"] is not None
                hc,_=capture(a["held_after"],W2,HELD,eos,next_id,halt,a["candidate_anchor"],source)
                q=dict(one,projector=a["candidate_projector"],anchor=a["candidate_anchor"],rows=a["held_after"],update=u)
                def extended(w0,w2,x,y,t,e,receipt,*,expected_terminal_logits):
                    assert np.array_equal(np.asarray(x,np.float32),X) and np.array_equal(y,Y) and np.array_equal(np.asarray(t,np.float32),T)
                    return audit_sparse_owner(w0,w2,XX,YY,TT,e,receipt,expected_terminal_logits=expected_terminal_logits)
                candidate=audit_native({"fixtures":[q]},arm_names=ARMS,certificate_auditor=extended)[0]
                comparison=compare_held(f["held_before"],a["held_after"],W1,W2,eos,halt,next_id)
                selected[name]=a["held_after"];selected_W[name]=W2
            else:
                assert a["held_after"] is None
                if a["alias"]:
                    selected[name]=selected[a["alias"]];selected_W[name]=selected_W[a["alias"]]
                else:selected[name]=f["held_before"];selected_W[name]=W1
            assert data_sha256(torch.from_numpy(selected_W[name]))==a["selected_projector_sha256"]
            arms[name]=dict(certificate=cert,guard=g,accepted=a["accepted"],selection_reason=a["selection_reason"],alias=a["alias"],
                            train_cost=tc,held_cost=hc,held_after=candidate,comparison=comparison)
        cross=None if f["arms"]["balanced"]["alias"] or not any(a["accepted"] for a in f["arms"].values()) else compare_held(selected["asymmetric"],selected["balanced"],selected_W["asymmetric"],selected_W["balanced"],eos,halt,next_id)
        output.append(dict(seed=f["seed"],variant=f["fixture_variant"],study=study,train=train,train_cost=train_cost,credit=credit,refusal_guard=refusal_guard,
                           prior_reference=f["prior_reference"],reference_physical_exact=reference_exact,held_cost=held_cost,held_before=baseline,arms=arms,matched_comparison=cross))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SYMMETRIC_PENDING_CREDIT_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["credit"] and (r["credit"]["added"],r["credit"]["adopted_pairs"]),[(k,a["selection_reason"],a["held_after"] and (a["held_after"]["arms"]["learned_phase_aligned"]["known_supported_exact"],a["held_after"]["arms"]["learned_phase_aligned"]["invalid_halt"])) for k,a in r["arms"].items()],flush=True)
if __name__=="__main__":main()
