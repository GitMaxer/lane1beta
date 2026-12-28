"""Independently replay actual native local projector updates and four EMA vectors."""
import argparse,json,math
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256


def reconstruct(meta):
    state={k:torch.tensor(v,dtype=torch.float32) if k in ("feature_fast","feature_slow","token_fast","token_slow") else v
           for k,v in meta["start_state"].items()}
    W=torch.tensor(meta["start_projector"],dtype=torch.float32)
    assert data_sha256(state)==meta["start_sha256"] and data_sha256(W)==meta["start_projector_sha256"]
    p=meta["policy"];mode=p["mode"]
    total=dict(events=0,native_requested=0.,structured_requested=0.,applied=0.,suppressed_events=0,positive_credit_preserved=0)
    def norm_relative(v):
        peak=float(v.max());return v/peak if peak>1e-12 else torch.zeros_like(v)
    for r in meta["rows"]:
        assert data_sha256(state)==r["prior_state_sha256"]
        x=torch.tensor(r["actual_read"],dtype=torch.float32);e=torch.tensor(r["actual_error"],dtype=torch.float32);gain=r["gain"]
        assert data_sha256(x)==r["read_sha256"] and data_sha256(e)==r["error_sha256"]
        assert state["token_ids"][r["target_col"]]==r["target"]
        pre=norm_relative(state["feature_slow"]);post=norm_relative(state["token_slow"])
        if mode=="column":pre=torch.ones_like(pre)
        gate=1./(1.+p["strength"]*(pre[:,None]*post[None,:]))
        gate=torch.where(e[None,:]<0,gate,torch.ones_like(gate))
        native=torch.outer(x,e)*gain;structured=native*gate
        cap=float(native.norm());request=float(structured.norm());scale=min(1.,request/cap) if cap else 0.
        assert math.isclose(cap,r["native_requested_norm"],rel_tol=0,abs_tol=1e-8)
        assert math.isclose(request,r["structured_requested_norm"],rel_tol=0,abs_tol=1e-8)
        assert float(gate.min())==r["gate_min"]
        before=W.clone()
        if mode=="observe":W.add_(torch.outer(x,e),alpha=gain)
        elif mode=="uniform":W.add_(native*scale)
        else:
            assert torch.equal(structured[:,e>=0],native[:,e>=0])
            total["positive_credit_preserved"]+=1
            W.add_(structured)
        assert data_sha256(W)==r["projector_after_sha256"]
        applied=float((W-before).norm())
        assert math.isclose(applied,r["actual_applied_norm"],abs_tol=2e-7,rel_tol=0) and applied<=cap+2e-6
        tick=r["physical_tick"];prev=state["last_tick"];dt=1 if prev is None else tick-prev
        assert dt==r["elapsed_ticks"] and dt>0
        exp_fast=math.exp(-dt/p["fast_tau"]);exp_slow=math.exp(-dt/p["slow_tau"])
        assert exp_fast==r["fast_decay"] and exp_slow==r["slow_decay"]
        one=torch.zeros_like(state["token_fast"]);one[r["target_col"]]=1.
        for prefix,obs in (("feature",norm_relative(x.square())),("token",one)):
            fast=state[prefix+"_fast"];slow=state[prefix+"_slow"]
            fast.mul_(exp_fast).add_(obs,alpha=1.-exp_fast).clamp_(0.,1.)
            slow.mul_(exp_slow).add_(fast,alpha=1.-exp_slow).clamp_(0.,1.)
        state["last_tick"]=tick;state["count"]+=1
        assert state["count"]==r["state_count"] and data_sha256(state)==r["post_state_sha256"]
        total["events"]+=1;total["native_requested"]+=cap;total["structured_requested"]+=request;total["applied"]+=applied
        total["suppressed_events"]+=int(mode!="observe" and request<cap)
    assert data_sha256(state)==meta["end_sha256"] and data_sha256(W)==meta["end_projector_sha256"]
    assert state["count"]==meta["end_count"]
    return total


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    old_events=0;summary={}
    for r in rows:
        assert r["old_native_exact_normalized_control"]
        old=reconstruct(r["old_training"]["meta"]);old_events+=old["events"]
        pilot=r["novel_pilot"]
        for mode,arm in r["arms"].items():
            train=arm["training"];meta=train["meta"]
            assert meta["start_sha256"]==r["old_training"]["meta"]["end_sha256"]
            assert meta["start_projector_sha256"]==r["old_training"]["meta"]["end_projector_sha256"]
            assert train["physical_ticks"]==pilot["physical_ticks"]
            assert [x["frame_tick_ids"] for x in train["physical_receipts"]]==[x["frame_tick_ids"] for x in pilot["physical_receipts"]]
            assert [(x["tick_before"],x["tick_after"]) for x in train["query_receipts"]]==[(x["tick_before"],x["tick_after"]) for x in pilot["query_receipts"]]
            updates=[x for x in train["credit_receipts"] if x["updated"]]
            assert [(x["pair_index"],x["position"],x["target"],x["raw_logits_sha256"]) for x in updates]==[
                (x["pair_index"],x["position"],x["target"],x["native_logits_sha256"]) for x in meta["rows"]]
            counts=reconstruct(meta)
            z=summary.setdefault(mode,dict(events=0,native_requested=0.,structured_requested=0.,applied=0.,
               suppressed_events=0,positive_credit_preserved=0,actual_training_ticks=0,evaluation_ticks=0,
               old_free_before=0,old_free_after=0,old_free_lost=0,old_free_gained=0,old_margin_delta=[],groups={},
               resident_trace_bytes=meta["resident_trace_bytes"]))
            for k,v in counts.items():z[k]+=v
            z["actual_training_ticks"]+=train["physical_ticks"];z["evaluation_ticks"]+=arm["evaluation"]["physical_ticks"]
            ret=arm["retention"]
            for k in ("free_before","free_after","free_lost","free_gained"):z["old_"+k]+=ret[k]
            z["old_margin_delta"].extend(x["delta"] for x in ret["position_rows"] if x["delta"] is not None)
            for name,g in arm["evaluation"]["results"]["native"].items():
                a=z["groups"].setdefault(name,dict(positions=0,eventful=0,correct=0,free_cases=0,free_correct=0,both_correct=0))
                a["positions"]+=g["conditional"]["positions"];a["eventful"]+=g["conditional"]["eventful_positions"]
                a["correct"]+=g["conditional"]["correct_positions"];a["free_cases"]+=len(g["free_case_receipts"])
                a["free_correct"]+=sum(x["completed_correct"] for x in g["free_case_receipts"]);a["both_correct"]+=g["free"]["both_correct"]
    for z in summary.values():
        values=z.pop("old_margin_delta");z["old_common_eventful_positions"]=len(values)
        z["old_mean_margin_delta"]=sum(values)/len(values) if values else None
    return dict(status="AUDITED_NATIVE_FACTOR_META_PROJECTOR",source_sha256=rows[0]["source_sha256"],
        fixtures=len(rows),actual_common_old_events=old_events,arms=summary,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();result=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
