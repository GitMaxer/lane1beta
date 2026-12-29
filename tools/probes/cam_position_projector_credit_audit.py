"""Independent native exposure, exact SGD reconstruction and outcome audit."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
import torch

from tools.probes.cam_temporal_coverage_credit_audit import _scope
from tools.probes.cam_post_token_recovery_audit import audit_delivery
from tools.probes.cam_sparse_terminal_native_audit import audit_sparse_owner,ARMS
from tools.probes.cam_staged_source_credit_audit import capture,guard_independent
from tools.probes.cam_terminal_capture_recovery_audit import expected_admission,summarize_cost
from ziwago.organism.trainer_handoff import data_sha256

TRAIN=tuple(range(6));HELD=(6,7)
WORLDS=("A","B","C","unknown","conflict","future","pending","pending_B","pending_C")
MODES=("projector_native","projector_half_eos","projector_uniform")

def training_audit(f,t,mode,*,portable=False):
    W=torch.tensor(f["initial_projector"],dtype=torch.float32)
    rows=t["physical"];p=f["pilot"]["physical"];v=f["vocab"];eos=f["eos_id"]
    assert len(rows)==len(p)==80 and t["ticks"]==f["pilot"]["ticks"]
    assert len(t["chronology"])==len(t["queries"])==40
    norms={k:dict(updates=0,raw=0.,applied=0.,gain=0.) for k in ("content","EOS")}
    first_changed=None;actual_hash=data_sha256(W);exact=True
    for i,(r,b) in enumerate(zip(rows,p,strict=True)):
        assert r["index"]==i and r["position"]==i%2 and r["target_token_id"]==b["target_token_id"]
        assert r["target_is_eos"] is (i%2==1)==(r["target_token_id"]==eos)
        assert r["frame_tick_ids"]==b["frame_tick_ids"] and r["window_ticks"]==b["window_ticks"]
        assert r["tick_before"]==b["tick_before"] and r["tick_after"]==b["tick_after"]
        assert r["learning_observed"] and not r["recovery_credit_held"] and r["updated"] is r["any_eventful"]
        assert r["effective_credit_gain"]==r["requested_credit_gain"]
        if first_changed is None and r["source_frame_sha256"]!=b["source_frame_sha256"]:first_changed=i
        if not r["updated"]:assert "projector_credit" not in r;continue
        d=r["projector_credit"];kind="EOS" if r["target_is_eos"] else "content"
        factor=(.5 if kind=="EOS" else 1.) if mode=="projector_half_eos" else (.75 if mode=="projector_uniform" else 1.)
        assert d["factor"]==factor and d["applied_gain"]==d["requested_gain"]*factor>0
        assert math.isclose(d["requested_gain"],.1*min(2.5,max(0.,r["requested_credit_gain"])),abs_tol=1e-12)
        assert actual_hash==d["before_sha256"]
        exact=exact and data_sha256(W)==actual_hash
        if not portable:assert exact
        x=torch.tensor(d["feature"],dtype=torch.float32);e=torch.tensor(d["error"],dtype=torch.float32)
        assert x.shape==(W.shape[0],) and e.shape==(W.shape[1],) and torch.isfinite(x).all() and torch.isfinite(e).all()
        expected=-torch.softmax(x@W,0);expected[v.index(r["target_token_id"])]+=1.
        assert torch.allclose(expected,e,atol=2e-6,rtol=2e-6)
        delta=torch.outer(x,e);before=W.clone()
        W.add_(delta,alpha=d["applied_gain"])
        actual_hash=d["after_sha256"];same=data_sha256(W)==actual_hash;exact=exact and same
        if not portable:assert same
        assert math.isclose(float(delta.norm())*d["applied_gain"],d["requested_update_norm"],abs_tol=1e-6)
        assert math.isclose(float((W-before).norm()),d["applied_delta_norm"],abs_tol=1e-6)
        n=norms[kind];n["updates"]+=1;n["raw"]+=d["requested_update_norm"];n["applied"]+=d["applied_delta_norm"];n["gain"]+=d["applied_gain"]
    actual=torch.tensor(t["W"],dtype=torch.float32)
    assert data_sha256(actual)==actual_hash and sum(n["updates"] for n in norms.values())==t["updates"]
    if portable:assert float((W-actual).abs().max())<2e-5
    else:assert torch.equal(W,actual) and exact
    if mode=="projector_native":assert first_changed is None and t["W"]==f["pilot"]["W"]
    for i,(r,q,b) in enumerate(zip(t["chronology"],t["queries"],f["pilot"]["chronology"],strict=True)):
        assert r["stored"] and r["pair_index"]==q["pair_index"]==i
        assert r["chronology"]==b["chronology"] and r["terminal_tick"]==b["terminal_tick"] and r["terminal_frames"]==b["terminal_frames"]
        assert r["query_sha256"]==q["actual_query_sha256"]
    return dict(norms=norms,first_frame_divergence=first_changed,projector_sha256=data_sha256(actual),exact_reconstruction=exact)

def margin_summary(f,rows):
    values={};margins={}
    for r in rows:
        for i,x in enumerate(r["conditional"]):
            audit_delivery(x,0)
            if not x["eventful"]:continue
            t=r["target"] if i==0 else f["eos_id"];z=x["logits"];col=x["vocab"].index(t)
            m=z[col]-max(a for k,a in enumerate(z) if k!=col)
            family=("retry" if r["retry"] else "answer" if r["world"] in ("A","B","C") else "refusal")+("_first" if i==0 else "_terminal")
            values.setdefault(family,[]).append(m);margins[(r["key"],r["world"],i)]=m
    return {k:dict(rows=len(v),mean=sum(v)/len(v),minimum=min(v),positive=sum(x>0 for x in v)) for k,v in values.items()},margins

def outcomes(rows,eos,halt,next_id):
    totals={}
    for name in ARMS:
        m=dict(known=0,known_supported_exact=0,invalid=0,invalid_halt=0,premature_eos=0,actual_retry=0,retry_to_correct=0,unsupported_or_wrong=0,physical_ticks=0)
        for row in rows:
            a=row["arms"][name];s=a["second"] or a["first"];ids=s["free"]["decision_ids"]
            expected=row["target"];m["physical_ticks"]+=a["physical_ticks"];m["actual_retry"]+=a["actual_retry_count"]
            m["premature_eos"]+=int(ids==[eos])
            if expected is not None:
                m["known"]+=1;good=ids==[expected,eos] and s["cues"][0]["supported"] and s["free"]["learned_eos"]
                m["known_supported_exact"]+=int(good);m["retry_to_correct"]+=int(good and a["second"] is not None)
                m["unsupported_or_wrong"]+=int(bool(ids and ids[0] not in (eos,halt,next_id) and (ids[0]!=expected or not s["cues"][0]["supported"])))
            else:
                m["invalid"]+=1;m["invalid_halt"]+=int(ids==[halt,eos] and s["free"]["learned_eos"])
                m["unsupported_or_wrong"]+=int(bool(ids and ids[0] not in (eos,halt,next_id)))
        totals[name]=m
    return totals

def audit(raw,*,portable=False,modes=MODES,training_checker=training_audit,raw_status="ACTUAL_NATIVE_POSITION_PROJECTOR_CREDIT",require_same_reference=True):
    assert raw["status"]==raw_status and not raw["G3_tested"] and not raw["release_permitted"]
    output=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["geometry"]==[4,256,2] and set(f["arms"])==set(modes)
        eos,halt,next_id=(f[k] for k in ("eos_id","halt_id","retry_id"));results={};base_protected=None;base_selected=None;base_margins=None
        for mode in modes:
            a=f["arms"][mode];t=a["training"];summary=training_checker(f,t,mode,portable=portable);assert t["W"]==a["start_projector"]
            assert len(a["bindings"])==40 and len({b["episode_id"] for b in a["bindings"]})==40
            for j,b in enumerate(a["bindings"]):
                assert b["record_id"]==f"k{j//5}v{j%5}" and b["chronology"]==t["chronology"][j]["chronology"]
            _scope(f,a["fit"],TRAIN,fit=True);ms,mm=margin_summary(f,a["fit"])
            adm,sel,prot=expected_admission(dict(f,train_keys=list(TRAIN)),a["fit"],answer_worlds=("A","B","C"))
            assert adm==a["admission"] and [list(x) for x in sel]==a["selected"] and [list(x) for x in prot]==a["protected"]
            if mode=="projector_native":base_protected=a["protected"];base_selected=a["selected"];base_margins=mm
            missing=[i for i in base_protected if i not in a["protected"]];full=a["selected"]==base_selected and len(a["selected"])==54 and len(a["protected"])==18 and not missing
            assert missing==a["missing_original_guards"] and full==a["complete_comparable_bank"]
            fmap={(r["key"],r["world"]):r for r in a["fit"]}
            missing_reasons=[]
            for j,w,pos in missing:
                o=fmap[j,w]["conditional"][pos]
                missing_reasons.append(dict(key=j,world=w,position=pos,eventful=o["eventful"],argmax=o["argmax"],margin=mm.get((j,w,pos))))
            W=np.asarray(a["start_projector"],np.float32);pre=None
            if a["train_before"] is not None:
                pre,_=capture(a["train_before"],W,TRAIN,eos,next_id,halt,a["anchor"],f["source_sha256"],True,worlds=WORLDS);_scope(f,a["train_before"],TRAIN)
            cert=None;post=None;cross_fail=[];status="missing_full_comparable_train_bank"
            if full:
                u=a["certificate"];assert u is not None
                r=u["detached_solver"];assert (r["radius"],r["margin"],r["terminal_fraction"],r["terminal_drift_cap"])==(2,.15,.5,1.5)
                fmap={(r["key"],r["world"]):r for r in a["fit"]};v=f["vocab"]
                X=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in a["selected"]],np.float32)
                Y=np.asarray([v.index(fmap[j,w]["target"] if p==0 else eos) for j,w,p in a["selected"]])
                T=np.asarray([fmap[j,w]["conditional"][p]["feature"] for j,w,p in a["protected"]],np.float32)
                W1=np.asarray(a["candidate_projector"],np.float32)
                cert=audit_sparse_owner(W,W1,X,Y,T,v.index(eos),u,expected_terminal_logits=[fmap[j,w]["conditional"][p]["logits"] for j,w,p in a["protected"]])
                status=u["status"]
                if status in ("certified_feasible","already_satisfied"):
                    ei=v.index(eos)
                    for i,x in zip(a["protected"],T,strict=True):
                        z=torch.from_numpy(x)@torch.from_numpy(W1);val=float(z[ei]-torch.cat((z[:ei],z[ei+1:])).max());floor=max(.15,.5*base_margins[tuple(i)])
                        if val<floor-1e-6:cross_fail.append(dict(row=i,margin=val,floor=floor))
                    if cross_fail:status="rejected_original_eos_floor"
                    else:
                        anchor=a["train_after"][0]["arms"]["eligible_phase_aligned"]["anchor"]
                        post,_=capture(a["train_after"],W1,TRAIN,eos,next_id,halt,anchor,f["source_sha256"],True,worlds=WORLDS)
                        assert pre is not None and a["guard"]==guard_independent(a["train_before"],a["train_after"],eos,halt,next_id,symmetric=True)
                        status="admitted_train_guard" if a["guard"]["admitted"] else "rejected_train_guard"
            else:assert a["certificate"] is a["candidate_projector"] is None
            assert a["original_floor_failures"]==cross_fail and a["status"]==status
            hc,_=capture(a["held_W0"],W,HELD,eos,next_id,halt,a["anchor"],f["source_sha256"],worlds=WORLDS);_scope(f,a["held_W0"],HELD)
            candidate=None;candidate_cost=None
            if status=="admitted_train_guard":
                assert a["held_candidate"] is not None
                candidate_cost,_=capture(a["held_candidate"],W1,HELD,eos,next_id,halt,anchor,f["source_sha256"],worlds=WORLDS);_scope(f,a["held_candidate"],HELD)
                candidate=outcomes(a["held_candidate"],eos,halt,next_id)
            else:assert a["held_candidate"] is None
            results[mode]=dict(training=summary,margins=ms,admission=adm,fit_rows=len(sel),natural_guards=len(prot),missing=missing,missing_reasons=missing_reasons,status=status,certificate=cert,
                fit_cost=summarize_cost(a["fit"]),train_cost=pre,train_after_cost=post,held_cost=hc,held=outcomes(a["held_W0"],eos,halt,next_id),candidate=candidate,candidate_cost=candidate_cost)
        reference=None
        if f["seed"] in (1597,1601,1607):
            p=Path(__file__).resolve().parents[2]/"docs/archive/cam_phase119_temporal_coverage_primary_2026-12-28.json.gz"
            buf=gzip.decompress(p.read_bytes());old=next(x for x in json.loads(buf)["fixtures"] if x["seed"]==f["seed"])
            reference=dict(archive_sha256=hashlib.sha256(buf).hexdigest(),
                same_W0=old["start_projector"]==f["arms"]["projector_native"]["start_projector"],
                same_ticks=old["train_ticks"]==f["pilot"]["ticks"])
            assert reference["same_ticks"]
            if require_same_reference:assert reference["same_W0"]
        output.append(dict(seed=f["seed"],variant=f["variant"],source_sha256=f["source_sha256"],training_ticks=f["pilot"]["ticks"],arms=results,prior_reference=reference))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());r=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_POSITION_CREDIT_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=r),f,indent=2,allow_nan=False)
    for s in r:
        for k,m in s["arms"].items():print(s["seed"],k,m["margins"],m["status"],m["held"]["learned_phase_aligned"],flush=True)
if __name__=="__main__":main()
